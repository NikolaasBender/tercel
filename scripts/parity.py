"""E04 parity: PyTorch fake-quant logits (ternary-v1 export) vs llama.cpp logits (GGUF), every position.

    uv run python scripts/parity.py --config configs/parity_e04.json --variant tq2_0-q8emb-cpu

Builds the variant's GGUF with the fork's converter if it is missing, runs the reference model and
``llama-logits-dump`` over every prompt in the config's prompt file, and writes to
``runs/parity/<variant>/``: ``summary.json`` (pooled metrics, per-language and middle-only breakdowns,
provenance), ``positions.npz`` (per-position arrays) and the llama.cpp log.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from tercel.parity import LlamaLogits, position_metrics, summarize
from tercel.student import load_ternary_v1

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def provenance(cfg: dict, variant: dict) -> dict:
    tree = ROOT / ("third_party/llama.cpp-tercel" if cfg["llama"]["tree"] == "tercel" else "third_party/llama.cpp")
    dirty = bool(git("status", "--porcelain"))
    return {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "tercel_commit": git("rev-parse", "--short", "HEAD") + (" dirty" if dirty else ""),
        "llama_tree": cfg["llama"]["tree"],
        "llama_commit": git("rev-parse", "--short", "HEAD", cwd=tree),
        "llama_tree_dirty": bool(git("status", "--porcelain", "--untracked-files=no", cwd=tree)),
        "host": platform.node(),
        "cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), ""),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "backend": variant["backend"],
        "gguf": variant["gguf"],
        "convert": variant["convert"],
        "ref_act_quant": variant.get("ref_act_quant", "per-token"),
    }


def direct_sha256(path: Path) -> str:
    """sha256 of the bytes on disk, read with O_DIRECT so the (unreliable, D012) page cache is bypassed."""
    out = subprocess.run(f"dd if='{path}' iflag=direct bs=4M status=none | sha256sum", shell=True, check=True,
                         capture_output=True, text=True).stdout
    return out.split()[0]


def ensure_gguf(cfg: dict, variant: dict, run_dir: Path) -> tuple[Path, str]:
    """Convert the export to the variant's GGUF unless a verified one exists; return (path, sha256).

    The workstation flips bits in RAM (D012), so a conversion is accepted only when two independent runs give
    byte-identical files (compared by O_DIRECT hashes); the hash is stored next to the GGUF as `<name>.sha256`
    and re-checked by every run.
    """
    gguf = ROOT / variant["gguf"]
    sha_file = gguf.with_name(gguf.name + ".sha256")
    if gguf.exists() and sha_file.exists():
        want = sha_file.read_text().split()[0]
        got = direct_sha256(gguf)
        if got != want:
            raise RuntimeError(f"{gguf}: on-disk sha256 {got} != recorded {want}; delete both files to reconvert")
        return gguf, want
    gguf.parent.mkdir(parents=True, exist_ok=True)
    hashes: list[str] = []
    for attempt in range(4):
        tmp = gguf.with_name(f"{gguf.name}.tmp{attempt}")
        with open(run_dir / f"convert.{attempt}.log", "w") as log:
            subprocess.run([str(ROOT / "scripts/llama.sh"), "--tree", cfg["llama"]["tree"], "convert", str(ROOT / variant.get("export", cfg["export"])),
                            *variant["convert"], "--outfile", str(tmp)], check=True, stdout=log, stderr=subprocess.STDOUT)
        hashes.append(direct_sha256(tmp))
        match = next((i for i, h in enumerate(hashes[:-1]) if h == hashes[-1]), None)
        if match is not None:
            tmp.rename(gguf)
            for i in range(attempt):
                gguf.with_name(f"{gguf.name}.tmp{i}").unlink(missing_ok=True)
            sha_file.write_text(f"{hashes[-1]}  {gguf.name}\n")
            return gguf, hashes[-1]
    raise RuntimeError(f"{gguf}: no two of {len(hashes)} conversions agree: {hashes}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/parity_e04.json")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N prompts only (smoke test; not for reported numbers)")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    variant = cfg["variants"][args.variant]
    run_dir = ROOT / "runs/parity" / (args.variant + (f"-limit{args.limit}" if args.limit else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    export = ROOT / variant.get("export", cfg["export"])
    if (export / "SHA256SUMS").exists():  # cached read = what the converter and the loader will see
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=export, check=True)
    gguf, gguf_sha = ensure_gguf(cfg, variant, run_dir)

    prompts = [json.loads(l) for l in (ROOT / cfg["prompts"]).read_text().splitlines()]
    if args.limit:
        prompts = prompts[: args.limit]

    ref_cfg = cfg["reference"]
    torch.backends.cuda.matmul.allow_tf32 = ref_cfg["allow_tf32"]
    torch.backends.cudnn.allow_tf32 = ref_cfg["allow_tf32"]
    torch.set_float32_matmul_precision("highest" if not ref_cfg["allow_tf32"] else "high")
    device = ref_cfg["device"]
    if device == "cuda" or variant["backend"] == "cuda":
        # D011 GPU rule: any CUDA process holds the GPU lock for its whole lifetime
        gpu_lock = open("/tmp/tercel-gpu.lock", "a")
        print("waiting for /tmp/tercel-gpu.lock ...", flush=True)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
    if device == "cpu":
        torch.set_num_threads(ref_cfg.get("threads", 16))
    if variant.get("reference") == "hf":  # stock model sanity checks: plain HF Qwen2 as the reference
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(export, dtype=getattr(torch, ref_cfg["dtype"])).to(device).eval()
    else:
        model = load_ternary_v1(export, device=device, dtype=getattr(torch, ref_cfg["dtype"]))
    # diagnostics only: "none" turns the reference's per-token int8 activation quantizer into the identity
    ref_act_quant = variant.get("ref_act_quant", "per-token")
    if ref_act_quant == "none":
        import tercel.student.bitlinear as bl
        bl.act_quant_int8 = lambda x, eps=bl.ACT_EPS: x
    elif ref_act_quant != "per-token":
        raise ValueError(f"unknown ref_act_quant {ref_act_quant!r}")

    lc = {**cfg["llama"], **variant.get("llama", {})}
    per: dict[str, list[np.ndarray]] = {k: [] for k in ("kl", "agree", "margin", "ref_entropy", "test_in_ref_top2", "is_middle", "prompt")}
    t0 = time.time()
    with LlamaLogits(gguf, tree=lc["tree"], backend=variant["backend"], ctx=lc["ctx"], batch=lc["batch"],
                     ubatch=lc["ubatch"], threads=lc["threads"], log_path=run_dir / "llama.log",
                     extra_args=["-ctk", lc["cache_type"], "-ctv", lc["cache_type"], "-fa", lc["flash_attn"],
                                 *[a for kv in lc.get("override_kv", []) for a in ("--override-kv", kv)]]) as llama:
        for i, p in enumerate(prompts):
            ids = p["token_ids"]
            test = torch.from_numpy(llama(ids)).to(device)
            with torch.no_grad():
                ref = model(torch.tensor([ids], device=device)).logits[0].float()
            if test.shape[1] != ref.shape[1]:
                raise RuntimeError(f"vocab mismatch: llama.cpp {test.shape[1]} vs torch {ref.shape[1]}")
            m = position_metrics(ref, test)
            for k, v in m.items():
                per[k].append(v.numpy())
            n = len(ids)
            # positions whose next token is a middle token (or the closing <|endoftext|>)
            is_mid = np.zeros(n, dtype=bool)
            is_mid[n - p["n_middle_tokens"] - 1 : n - 1] = True
            per["is_middle"].append(is_mid)
            per["prompt"].append(np.full(n, i, dtype=np.int32))
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(prompts)} prompts, {time.time() - t0:.0f}s, running top1 "
                      f"{np.concatenate(per['agree']).mean():.4f}, mean KL {np.concatenate(per['kl']).mean():.5f}", flush=True)
    arr = {k: np.concatenate(v) for k, v in per.items()}
    np.savez_compressed(run_dir / "positions.npz", **arr)
    gguf_sha_after = direct_sha256(gguf)

    th = cfg["thresholds"]
    keys = ("kl", "agree", "margin", "test_in_ref_top2", "ref_entropy")
    summary = {"variant": args.variant, "n_prompts": len(prompts), "provenance": {**provenance(cfg, variant), "llama": lc},
               "gguf_sha256": gguf_sha, "gguf_sha256_on_disk_after_run": gguf_sha_after,
               "wall_s": round(time.time() - t0, 1), "all": summarize(*(arr[k] for k in keys), thresholds=th),
               "middle_only": summarize(*(arr[k][arr["is_middle"]] for k in keys))}
    langs = [p["lang"] for p in prompts]
    summary["by_lang"] = {}
    for lang in sorted(set(langs)):
        sel = np.isin(arr["prompt"], [i for i, l in enumerate(langs) if l == lang])
        summary["by_lang"][lang] = {"n_positions": int(sel.sum()), "top1_agreement": float(arr["agree"][sel].mean()),
                                    "mean_kl": float(arr["kl"][sel].mean())}
    per_prompt_kl = [float(arr["kl"][arr["prompt"] == i].mean()) for i in range(len(prompts))]
    summary["per_prompt_mean_kl"] = {"min": min(per_prompt_kl), "median": float(np.median(per_prompt_kl)), "max": max(per_prompt_kl)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("variant", "wall_s", "all")}, indent=2))


if __name__ == "__main__":
    main()
