"""Build and verify the baseline GGUFs for E01 with the pinned llama.cpp (configs/llama.env).

    uv run python -m tercel.eval.safim_baselines

Converts Qwen/Qwen2.5-Coder-0.5B (base) to GGUF bf16 and quantizes it to Q8_0 and Q4_K_M,
and converts Qwen/Qwen2.5-Coder-1.5B (base) to bf16 and quantizes it to Q4_K_M. No importance
matrix. Outputs go to data/gguf/.

The workstation has non-ECC RAM that flipped bits during the first attempt (see the
SafimBaselines worklog of 2026-12-20), so every step is verified:

* every HF LFS file is checked against its published sha256; a mismatch is quarantined in
  data/quarantine/ and downloaded again;
* every conversion and quantization runs until two consecutive runs give the same sha256
  (all shas are recorded; mismatching outputs are quarantined);
* the bf16 GGUF is compared tensor by tensor, bit for bit, with the HF safetensors
  (bf16 tensors exactly; tensors the converter stores as F32 must equal the bf16 upcast).

data/gguf/MANIFEST.json records HF revisions and hashes, the llama.cpp SHA, every command,
every attempt's sha256, and the final size and sha256 of each file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

from tercel.eval.client import REPO_ROOT

LLAMA = str(REPO_ROOT / "scripts" / "llama.sh")
OUT_DIR = REPO_ROOT / "data" / "gguf"
QUARANTINE = REPO_ROOT / "data" / "quarantine"
MAX_ATTEMPTS = 6

# (HF repo, short name, quant types made from the bf16 GGUF)
BASELINES = [
    ("Qwen/Qwen2.5-Coder-0.5B", "qwen2.5-coder-0.5b", ["Q8_0", "Q4_K_M"]),
    ("Qwen/Qwen2.5-Coder-1.5B", "qwen2.5-coder-1.5b", ["Q4_K_M"]),
]

# The four E01 baselines (run names = GGUF stems in data/gguf/).
BASELINE_MODELS = [
    "qwen2.5-coder-0.5b-bf16",
    "qwen2.5-coder-0.5b-q8_0",
    "qwen2.5-coder-0.5b-q4_k_m",
    "qwen2.5-coder-1.5b-q4_k_m",
]


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def llama_env() -> dict[str, str]:
    env = {}
    for line in (REPO_ROOT / "configs" / "llama.env").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k] = v.strip("'\"")
    return env


def quarantine(path: Path, reason: str, log: list[dict]) -> None:
    QUARANTINE.mkdir(parents=True, exist_ok=True)
    digest = sha256(path)
    dest = QUARANTINE / f"{path.name}.{digest[:12]}"
    shutil.move(str(path), dest)
    log.append({"time": now(), "event": "quarantine", "file": str(path), "to": str(dest.relative_to(REPO_ROOT)),
                "sha256": digest, "reason": reason})
    print(f"QUARANTINED {path} -> {dest}: {reason}", flush=True)


def verified_snapshot(api: HfApi, repo: str, revision: str, log: list[dict]) -> tuple[Path, dict]:
    """Download repo@revision and check every LFS file against its published sha256."""
    info = api.model_info(repo, revision=revision, files_metadata=True)
    hashes = {}
    snap = None
    for s in info.siblings:
        for attempt in range(MAX_ATTEMPTS):
            p = Path(hf_hub_download(repo, s.rfilename, revision=revision, force_download=attempt > 0))
            snap = p.parent
            if not s.lfs:
                break
            got = sha256(p)
            log.append({"time": now(), "event": "hf_verify", "repo": repo, "file": s.rfilename,
                        "expected": s.lfs.sha256, "got": got, "ok": got == s.lfs.sha256})
            if got == s.lfs.sha256:
                hashes[s.rfilename] = got
                break
            quarantine(p.resolve(), f"{repo}/{s.rfilename}@{revision}: sha256 {got} != LFS {s.lfs.sha256}", log)
            p.unlink(missing_ok=True)  # dangling symlink; force_download refetches the blob
        else:
            raise RuntimeError(f"{repo}/{s.rfilename}: no download matched its LFS sha256 in {MAX_ATTEMPTS} tries")
    return snap, hashes


def stable_output(cmd_for, out: Path, log: list[dict]) -> str:
    """Run cmd_for(tmp_path) until two consecutive outputs have the same sha256; keep that output."""
    tmp_dir = OUT_DIR / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    prev: tuple[Path, str] | None = None
    for attempt in range(MAX_ATTEMPTS):
        tmp = tmp_dir / f"{out.stem}.try{attempt}{out.suffix}"
        cmd = cmd_for(tmp)
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        entry = {"time": now(), "event": "build", "target": out.name, "attempt": attempt, "cmd": " ".join(cmd),
                 "seconds": round(time.time() - t0, 1), "returncode": proc.returncode}
        if proc.returncode != 0 or not tmp.exists():
            entry["stderr_tail"] = proc.stderr[-2000:]
            log.append(entry)
            print(f"build {out.name} attempt {attempt} failed (rc {proc.returncode})", flush=True)
            if tmp.exists():
                quarantine(tmp, f"{out.name} attempt {attempt}: exit code {proc.returncode}", log)
            prev = None
            continue
        digest = sha256(tmp)
        entry["sha256"] = digest
        log.append(entry)
        print(f"build {out.name} attempt {attempt}: {digest}", flush=True)
        if prev is not None and prev[1] == digest:
            tmp.replace(out)
            prev[0].unlink()
            return digest
        if prev is not None:
            quarantine(prev[0], f"{out.name}: attempt {attempt - 1} sha {prev[1]} != attempt {attempt} sha {digest}", log)
        prev = (tmp, digest)
    raise RuntimeError(f"{out.name}: no two consecutive builds agreed in {MAX_ATTEMPTS} attempts")


def compare_with_hf(gguf_path: Path, snap: Path) -> dict:
    """Bitwise check of a bf16 GGUF against the HF safetensors it came from."""
    import torch
    from gguf import GGUFReader, MODEL_ARCH, GGMLQuantizationType, get_tensor_name_map
    from safetensors import safe_open

    reader = GGUFReader(gguf_path)
    n_blocks = int(reader.fields["qwen2.block_count"].parts[-1][0])
    name_map = get_tensor_name_map(MODEL_ARCH.QWEN2, n_blocks)
    gg = {t.name: t for t in reader.tensors}
    checked, bad = 0, []
    for st in sorted(snap.glob("*.safetensors")):
        with safe_open(st, "pt") as f:
            for hf_name in f.keys():
                name = name_map.get_name(hf_name, try_suffixes=(".weight", ".bias"))
                if name is None or name not in gg:
                    bad.append({"tensor": hf_name, "problem": "no GGUF tensor"})
                    continue
                h = f.get_tensor(hf_name)
                t = gg[name]
                data = np.asarray(t.data)
                if t.tensor_type == GGMLQuantizationType.BF16:
                    a = data.view(np.uint16).reshape(-1)
                    b = h.contiguous().view(torch.int16).numpy().view(np.uint16).reshape(-1)
                elif t.tensor_type == GGMLQuantizationType.F32:
                    a = data.view(np.uint32).reshape(-1)
                    b = h.float().contiguous().view(torch.int32).numpy().view(np.uint32).reshape(-1)
                else:
                    bad.append({"tensor": hf_name, "problem": f"unexpected type {t.tensor_type}"})
                    continue
                checked += 1
                if a.shape != b.shape:
                    bad.append({"tensor": hf_name, "problem": f"shape {a.shape} != {b.shape}"})
                    continue
                diff = np.nonzero(a != b)[0]
                if diff.size:
                    bad.append({"tensor": hf_name, "gguf_tensor": name, "n_diff": int(diff.size),
                                "first": [{"index": int(i), "gguf": int(a[i]), "hf": int(b[i]), "xor": int(a[i] ^ b[i])}
                                          for i in diff[:8]]})
    return {"tensors_checked": checked, "tensors_gguf": len(gg), "mismatches": bad, "ok": not bad}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quantize-backend", default="cpu", choices=["cpu", "cuda"],
                    help="build whose llama-quantize to use (quantization runs on the CPU either way)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.setdefault("files", {})
    log: list[dict] = manifest.setdefault("log", [])
    manifest["llama_cpp_sha"] = llama_env()["LLAMA_UPSTREAM_SHA"]

    def save() -> None:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    api = HfApi()
    try:
        for repo, short, quants in BASELINES:
            revision = api.model_info(repo).sha
            snap, hf_hashes = verified_snapshot(api, repo, revision, log)
            save()
            bf16 = OUT_DIR / f"{short}-bf16.gguf"
            outputs = [(bf16, "bf16", lambda tmp: [LLAMA, "convert", str(snap), "--outtype", "bf16", "--outfile", str(tmp)])]
            for q in quants:
                outputs.append((OUT_DIR / f"{short}-{q.lower()}.gguf", q,
                                lambda tmp, q=q: [LLAMA, "--backend", args.quantize_backend, "llama-quantize", str(bf16), str(tmp), q]))
            for out, qtype, cmd_for in outputs:
                entry = manifest["files"].get(out.name)
                if out.exists() and entry and entry.get("verified") and sha256(out) == entry["sha256"]:
                    print(f"{out.name}: already verified", flush=True)
                    continue
                if out.exists():
                    quarantine(out, "unverified output from an earlier run", log)
                digest = stable_output(cmd_for, out, log)
                entry = {"hf_repo": repo, "hf_revision": revision, "hf_lfs_sha256": hf_hashes, "type": qtype,
                         "bytes": out.stat().st_size, "sha256": digest, "built": now(),
                         "verification": "two consecutive identical builds"}
                if qtype == "bf16":
                    check = compare_with_hf(out, snap)
                    entry["hf_bitwise_check"] = check
                    if not check["ok"]:
                        quarantine(out, f"bf16 GGUF differs from HF weights: {check['mismatches'][:3]}", log)
                        raise RuntimeError(f"{out.name} differs from the HF weights although two builds agreed")
                    entry["verification"] += "; every tensor bit-identical to the HF safetensors"
                entry["verified"] = True
                manifest["files"][out.name] = entry
                save()
    finally:
        save()
    print(json.dumps({k: {"sha256": v["sha256"], "bytes": v["bytes"]} for k, v in manifest["files"].items()}, indent=2))


if __name__ == "__main__":
    main()
