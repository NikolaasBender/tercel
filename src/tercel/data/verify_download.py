"""Check every downloaded The Stack parquet file against its Hugging Face LFS sha256.

    uv run python -m tercel.data.verify_download [--quarantine]

Writes `data/raw/the-stack-dedup/verified.json` (per file: size, expected and observed sha256,
status). A mismatching file is hashed a second time before it counts as corrupt, because on a
machine with flaky RAM the first hash can be the wrong one. With `--quarantine`, files that fail
twice with the same hash are moved to `data/quarantine/` (never deleted).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tercel.data.pack import sha256_file

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "data/raw/the-stack-dedup"
REV = "17cad72c886a2858e08d4c349a00d6466f54df63"
LANGS = ["python", "typescript", "cpp", "java", "javascript", "c-sharp", "c", "go", "rust", "shell"]


def _hash(p: str) -> str:
    return sha256_file(Path(p))


def main() -> None:
    from huggingface_hub import HfApi

    ap = argparse.ArgumentParser()
    ap.add_argument("--quarantine", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    info = HfApi().dataset_info("bigcode/the-stack-dedup", revision=REV, files_metadata=True)
    expected = {s.rfilename: (s.lfs.sha256, s.size) for s in info.siblings if s.lfs and s.rfilename.split("/")[1:2] and s.rfilename.split("/")[1] in LANGS}
    files = sorted(expected)
    present = [f for f in files if (ROOT / f).exists()]
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        first = dict(zip(present, ex.map(_hash, [str(ROOT / f) for f in present]), strict=True))
    out = {}
    for f in files:
        exp, size = expected[f]
        if f not in present:
            out[f] = {"status": "missing", "expected": exp, "size": size}
            continue
        got = first[f]
        rec = {"expected": exp, "size": size, "observed": got, "status": "ok" if got == exp else "mismatch"}
        if got != exp:
            again = _hash(str(ROOT / f))
            rec["observed_2"] = again
            if again == exp:
                rec["status"] = "ok_on_rehash"  # first read was corrupted in memory, file is fine
            elif again == got:
                rec["status"] = "corrupt"
                if a.quarantine:
                    q = REPO / "data/quarantine" / f
                    q.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(ROOT / f), q)
                    rec["quarantined_to"] = str(q.relative_to(REPO))
            else:
                rec["status"] = "unstable"  # three different hashes: memory, not the file
        out[f] = rec
    summary = {}
    for r in out.values():
        summary[r["status"]] = summary.get(r["status"], 0) + 1
    res = {"date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "revision": REV, "seconds": round(time.time() - t), "summary": summary, "files": out}
    (ROOT / "verified.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("date", "seconds", "summary")}, indent=1))


if __name__ == "__main__":
    main()
