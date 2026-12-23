#!/usr/bin/env python
"""E03: 3090 throughput benchmark for BitDistill distillation and bf16 teacher fine-tuning.

One TOML file describes a list of runs (`[[run]]` tables, each merged over `[defaults]`). Every run executes in
its own subprocess, so CUDA memory statistics start clean and an OOM only kills that run.

    flock /tmp/tercel-gpu.lock uv run python scripts/bench_throughput.py configs/bench_distill_sweep.toml
    uv run python scripts/bench_throughput.py configs/bench_distill_sweep.toml --only d2048_mb2   # one run

Results: <runs dir>/<config stem>/<run name>/{steps.jsonl,summary.json,smi.csv}; a combined
<runs dir>/<config stem>/summary.jsonl. The runs dir is runs/e03 unless --runs-dir is given.
A run stops early (status "stopped", final export still written) when a file named STOP appears in its run dir.

Run keys:
  mode            "distill" (surgery student + frozen bf16 teacher, L = CE + lam*LD + gamma*AD)
                  | "finetune" (stock model, fp32 master weights, bf16 autocast, CE only)
  seq_len, micro_batch, grad_accum
  grad_ckpt       bool; ckpt_every_n_layers (int, default 1)
  chunk           LM-head chunk length for the fused CE/KL
  lam, gamma, tau, ad_layer, ad_window       (distill only)
  lr, weight_decay, betas                    AdamW (fused)
  warmup_steps    optimizer steps excluded from timing
  duration_s      timed wall-clock budget after warmup
  flip_every      0 = off; else run the flip-rate tracker every k optimizer steps (distill only)
  compile         bool; torch.compile each decoder layer
  export          bool; after a successful distill run, write the student as ternary-v1 to <run dir>/student-ternary-v1
                  (codes from the fp32 latents, tokenizer files included) plus SHA256SUMS
  export_at_s     list of timed-seconds marks; at each, export to <run dir>/student-ternary-v1-t<mark>s and append a
                  line to <run dir>/exports.jsonl (step, tokens, elapsed, sha256). Distill only. Every export is
                  written twice and must hash identically.
  shards, n_shards  "" = the E03 token stream (default); else a shard split dir (e.g. "data/shards/distill") and how
                  many of its shards (sorted) to train on; seq_len must equal the shards' row length (4096)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen2.5-Coder-0.5B"
N_PARAMS_REF = 494e6  # plan's parameter count for FLOP estimates

DEFAULTS = dict(
    mode="distill",
    seq_len=2048,
    micro_batch=1,
    grad_accum=1,
    grad_ckpt=True,
    ckpt_every_n_layers=1,
    chunk=1024,
    lam=1.0,
    gamma=1e3,
    tau=5.0,
    ad_layer=-1,
    ad_window=1024,
    lr=1e-5,
    weight_decay=0.0,
    betas=[0.9, 0.95],
    warmup_steps=5,
    duration_s=150.0,
    flip_every=0,
    compile=False,
    seed=0,
    export=False,
    export_at_s=[],
    shards="",
    n_shards=0,
)


# --------------------------------------------------------------------------- data


def build_tokens(path: Path, target_tokens: int = 24_000_000) -> None:
    """Tokenize local Python source (the venv's site-packages) into one uint32 array, files joined by EOS."""
    import numpy as np
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    eos = tok.eos_token_id
    site = Path(sys.prefix) / "lib"
    files = sorted(p for p in site.rglob("*.py") if 512 < p.stat().st_size < 200_000)
    random.Random(0).shuffle(files)
    out: list[int] = []
    batch: list[str] = []
    used = 0

    def flush():
        for enc in tok(batch, add_special_tokens=False)["input_ids"]:
            out.extend(enc)
            out.append(eos)
        batch.clear()

    for f in files:
        try:
            batch.append(f.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, OSError):
            continue
        used += 1
        if len(batch) == 256:
            flush()
            if len(out) >= target_tokens:
                break
    if batch:
        flush()
    arr = np.asarray(out[:target_tokens], dtype=np.uint32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    meta = {"source": str(site), "files_used": used, "tokens": int(arr.size), "tokenizer": MODEL}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


class Batches:
    """Random contiguous windows of the E03 token stream; every next token is a target."""

    def __init__(self, tokens, seq_len: int, micro_batch: int, seed: int) -> None:
        import torch

        self.t = torch.from_numpy(tokens.astype("int64"))
        self.seq_len, self.mb = seq_len, micro_batch
        self.n = (self.t.numel() - 1) // seq_len
        self.rng = random.Random(seed)

    def next(self):
        import torch

        idx = [self.rng.randrange(self.n) for _ in range(self.mb)]
        x = torch.stack([self.t[i * self.seq_len : (i + 1) * self.seq_len] for i in idx])
        y = torch.full_like(x, -100)
        y[:, :-1] = x[:, 1:]
        return x, y


class ShardBatches:
    """Whole rows of packed FIM shards (docs/data.md, Shard format), in a seeded shuffled order without
    replacement over the first `n_shards` shards of `shard_dir` (each sha256-verified on load). Labels are the
    next token wherever it is REAL (flag bit 2), so padding is never a target. Packed examples are not separated:
    attention and positions run across DOC_START boundaries."""

    REAL = 2

    def __init__(self, shard_dir: Path, n_shards: int, seq_len: int, micro_batch: int, seed: int) -> None:
        from tercel.data.pack import Shard

        stems = sorted(p.name.removesuffix(".tokens.npy") for p in shard_dir.glob("*.tokens.npy"))[:n_shards]
        if len(stems) != n_shards:
            raise SystemExit(f"{shard_dir}: {len(stems)} shards, need {n_shards}")
        self.stems = [str((shard_dir / s).relative_to(ROOT)) for s in stems]
        self.shards = [Shard(shard_dir / s, verify=True) for s in stems]
        if self.shards[0].tokens.shape[1] != seq_len:
            raise SystemExit(f"shard rows are {self.shards[0].tokens.shape[1]} tokens, config seq_len {seq_len}")
        self.rows = [(i, r) for i, s in enumerate(self.shards) for r in range(s.tokens.shape[0])]
        self.rng = random.Random(seed)
        self.rng.shuffle(self.rows)
        self.mb, self.pos, self.epochs = micro_batch, 0, 0

    def next(self):
        import numpy as np
        import torch

        if self.pos + self.mb > len(self.rows):
            self.rng.shuffle(self.rows)
            self.pos, self.epochs = 0, self.epochs + 1
        take = self.rows[self.pos : self.pos + self.mb]
        self.pos += self.mb
        x = torch.from_numpy(np.stack([self.shards[i].tokens[r] for i, r in take]).astype("int64"))
        real = torch.from_numpy(np.stack([self.shards[i].flags[r] for i, r in take]) & self.REAL) != 0
        y = torch.full_like(x, -100)
        y[:, :-1] = torch.where(real[:, 1:], x[:, 1:], torch.full_like(x[:, 1:], -100))
        return x, y


# --------------------------------------------------------------------------- nvidia-smi poller


class SmiPoller(threading.Thread):
    def __init__(self, pid: int, out: Path, period: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.pid, self.out, self.period = pid, out, period
        self.stop_ev = threading.Event()
        self.peak_proc_mib = 0
        self.peak_total_mib = 0
        self.util: list[float] = []
        self.power: list[float] = []
        self.load1: list[float] = []
        self.intruders: dict[int, int] = {}
        self.timing = threading.Event()

    def run(self) -> None:
        with self.out.open("w") as f:
            f.write("t,proc_mib,total_mib,util_pct,power_w,sm_clock_mhz,temp_c,load1\n")
            while not self.stop_ev.is_set():
                try:
                    g = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu",
                         "--format=csv,noheader,nounits", "-i", "0"],
                        capture_output=True, text=True, timeout=10,
                    ).stdout.strip().split(", ")
                    apps = subprocess.run(
                        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=10,
                    ).stdout
                    proc = 0
                    for line in apps.strip().splitlines():
                        p, m = (x.strip() for x in line.split(","))
                        if int(p) == self.pid:
                            proc = int(m)
                        elif int(m) >= 100 and self.timing.is_set():
                            # another compute process (>= 100 MiB) during the timed window
                            self.intruders[int(p)] = max(self.intruders.get(int(p), 0), int(m))
                    total = int(g[0])
                    self.peak_proc_mib = max(self.peak_proc_mib, proc)
                    self.peak_total_mib = max(self.peak_total_mib, total)
                    if self.timing.is_set():
                        self.util.append(float(g[1]))
                        self.power.append(float(g[2]))
                    load1 = os.getloadavg()[0]
                    if self.timing.is_set():
                        self.load1.append(load1)
                    f.write(f"{time.time():.1f},{proc},{total},{g[1]},{g[2]},{g[3]},{g[4]},{load1:.1f}\n")
                    f.flush()
                except Exception as e:  # noqa: BLE001 - keep polling; log the failure
                    f.write(f"# poll error: {e!r}\n")
                self.stop_ev.wait(self.period)


def other_gpu_processes(own_pid: int) -> list[str]:
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout
    return [line.strip() for line in apps.strip().splitlines() if line.strip() and not line.startswith(f"{own_pid},")]


# --------------------------------------------------------------------------- one run


def environment() -> dict:
    import torch
    import transformers

    def sh(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()
        except OSError:
            return ""

    dirty = bool(sh("git", "status", "--porcelain"))
    return {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": sh("git", "rev-parse", "--short", "HEAD") + ("-dirty" if dirty else ""),
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0),
        "driver": sh("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "transformers": transformers.__version__,
        "python": platform.python_version(),
    }


def export_checked(student, exp_dir: Path, tokenizer_dir) -> str:
    """Export ternary-v1 twice from the same in-memory student; the two must hash identically (D012 practice).
    Writes <exp_dir>/SHA256SUMS and returns the sha256 of model.safetensors."""
    from tercel.student import export_ternary_v1

    check = exp_dir.with_name(exp_dir.name + ".check")
    sums = []
    for d in (exp_dir, check):
        export_ternary_v1(student, d, tokenizer_dir=tokenizer_dir)
        sums.append(subprocess.run(["sha256sum", *sorted(p.name for p in d.iterdir() if p.name != "SHA256SUMS")],
                                   cwd=d, capture_output=True, text=True, check=True).stdout)
    if sums[0] != sums[1]:
        raise RuntimeError(f"export not reproducible:\n{sums[0]}\n{sums[1]}")
    shutil.rmtree(check)
    (exp_dir / "SHA256SUMS").write_text(sums[0])
    return next(l.split()[0] for l in sums[0].splitlines() if l.endswith(" model.safetensors"))


def run_one(cfg: dict, out_dir: Path, tokens_path: Path) -> dict:
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    sys.path.insert(0, str(ROOT / "src"))
    from tercel.student import FlipRateTracker, enable_gradient_checkpointing, surgery
    from tercel.student.losses import BitDistillLoss, DistillConfig

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    base = snapshot_download(MODEL)
    env = environment()
    env["other_gpu_processes_at_start"] = other_gpu_processes(os.getpid())

    student = Qwen2ForCausalLM.from_pretrained(base, dtype=torch.float32, attn_implementation="sdpa")
    if cfg["mode"] == "distill":
        surgery(student)
    student.to(dev).train()
    if cfg["grad_ckpt"]:
        enable_gradient_checkpointing(student, every_n_layers=cfg["ckpt_every_n_layers"])
    teacher = None
    if cfg["mode"] == "distill":
        teacher = Qwen2ForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    if cfg["compile"]:
        for layer in student.model.layers:
            layer.compile()
        if teacher is not None:
            for layer in teacher.model.layers:
                layer.compile()

    dcfg = DistillConfig(lam=cfg["lam"] if teacher is not None else 0.0, gamma=cfg["gamma"] if teacher is not None else 0.0,
                         tau=cfg["tau"], ad_layer=cfg["ad_layer"], ad_window=cfg["ad_window"], chunk=cfg["chunk"])
    loss_fn = BitDistillLoss(student, teacher, dcfg)
    opt = torch.optim.AdamW(student.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                            betas=tuple(cfg["betas"]), fused=True)
    flips = FlipRateTracker(student) if cfg["mode"] == "distill" and cfg["flip_every"] else None

    if cfg["shards"]:
        data = ShardBatches(ROOT / cfg["shards"], cfg["n_shards"], cfg["seq_len"], cfg["micro_batch"], cfg["seed"])
    else:
        data = Batches(np.load(tokens_path), cfg["seq_len"], cfg["micro_batch"], cfg["seed"])
    rng = random.Random(cfg["seed"])
    tokens_per_step = cfg["seq_len"] * cfg["micro_batch"] * cfg["grad_accum"]

    smi = SmiPoller(os.getpid(), out_dir / "smi.csv")
    smi.start()
    steps_f = (out_dir / "steps.jsonl").open("w")
    step_times: list[float] = []
    step = 0
    t_timed0 = None
    status = "ok"
    last_stats: dict = {}
    marks = sorted(float(m) for m in cfg["export_at_s"]) if cfg["mode"] == "distill" else []
    try:
        torch.cuda.reset_peak_memory_stats()
        while True:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(cfg["grad_accum"]):
                x, y = data.next()
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                ws = rng.randrange(0, max(1, cfg["seq_len"] - cfg["ad_window"] + 1))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, stats = loss_fn(x, y, window_start=ws)
                (loss / cfg["grad_accum"]).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            fr = None
            if flips is not None and (step + 1) % cfg["flip_every"] == 0:
                fr = flips.update()["flip_rate"]
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            step += 1
            last_stats = {k: float(v) for k, v in stats.items()}
            rec = {"step": step, "dt": dt, "loss": float(loss.detach()), **last_stats, "timed": t_timed0 is not None}
            if fr is not None:
                rec["flip_rate"] = fr
            steps_f.write(json.dumps(rec) + "\n")
            if t_timed0 is not None:
                step_times.append(dt)
            if step == cfg["warmup_steps"]:
                t_timed0 = time.perf_counter()
                smi.timing.set()
            elapsed = time.perf_counter() - t_timed0 if t_timed0 is not None else 0.0
            if marks and t_timed0 is not None and elapsed >= marks[0]:
                mark = marks.pop(0)
                te = time.perf_counter()
                d = f"student-ternary-v1-t{mark:g}s"
                sha = export_checked(student, out_dir / d, base)
                with (out_dir / "exports.jsonl").open("a") as f:
                    f.write(json.dumps({"dir": d, "mark_s": mark, "elapsed_s": elapsed, "step": step,
                                        "tokens": step * tokens_per_step, "model_sha256": sha,
                                        "export_s": time.perf_counter() - te}) + "\n")
                steps_f.flush()
            if t_timed0 is not None and elapsed >= cfg["duration_s"]:
                break
            if (out_dir / "STOP").exists():
                status = "stopped"
                break
            if not torch.isfinite(loss):
                status = "nonfinite-loss"
                break
    except torch.OutOfMemoryError as e:
        status = "oom"
        (out_dir / "oom.txt").write_text(str(e))
    finally:
        steps_f.close()
        smi.stop_ev.set()
        smi.join(timeout=15)

    wall = (time.perf_counter() - t_timed0) if t_timed0 is not None else None
    summary = {"name": out_dir.name, "status": status, "config": cfg, "env": env,
               "max_memory_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "max_memory_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
               "smi_peak_process_gib": smi.peak_proc_mib / 1024,
               "smi_peak_total_gib": smi.peak_total_mib / 1024,
               "steps_total": step, "steps_timed": len(step_times), "last_loss_terms": last_stats}
    if cfg["shards"]:
        summary["data"] = {"shard_stems": data.stems, "rows_used": data.epochs * len(data.rows) + data.pos,
                           "rows_available": len(data.rows), "epochs_completed": data.epochs}
    if step_times:
        tps = tokens_per_step * len(step_times) / sum(step_times)
        flop_factor = 8 if cfg["mode"] == "distill" else 6
        summary.update({
            "tokens_per_step": tokens_per_step,
            "timed_wall_s": wall,
            "step_time_median_s": statistics.median(step_times),
            "step_time_mean_s": statistics.fmean(step_times),
            "step_time_p90_s": sorted(step_times)[int(0.9 * (len(step_times) - 1))],
            "tokens_per_s": tps,
            "tokens_per_day_M": tps * 86400 / 1e6,
            "plan_equiv_tflops": flop_factor * N_PARAMS_REF * tps / 1e12,
            "gpu_util_mean_pct": statistics.fmean(smi.util) if smi.util else None,
            "power_mean_w": statistics.fmean(smi.power) if smi.power else None,
            "host_load1_mean": statistics.fmean(smi.load1) if smi.load1 else None,
            "other_gpu_procs_during_timing_mib": {str(k): v for k, v in smi.intruders.items()},
        })
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")  # kept even if export fails
    if cfg["export"] and cfg["mode"] == "distill" and status in ("ok", "stopped"):
        export_checked(student, out_dir / "student-ternary-v1", base)
        summary["export_dir"] = str((out_dir / "student-ternary-v1").relative_to(ROOT))
        summary["export_double_checked"] = True
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# --------------------------------------------------------------------------- driver


def load_runs(path: Path) -> list[dict]:
    doc = tomllib.loads(path.read_text())
    defaults = {**DEFAULTS, **doc.get("defaults", {})}
    runs = []
    for r in doc["run"]:
        unknown = set(r) - set(DEFAULTS) - {"name"}
        if unknown:
            raise ValueError(f"unknown keys in run {r.get('name')}: {unknown}")
        runs.append({**defaults, **r})
    return runs


def select_best(summary_files: list[Path], mode: str, capacity_gib: float = 24.0, headroom_gib: float = 2.0) -> dict:
    """E03 protocol rule: highest tokens/s among clean runs of `mode` whose peak reserved memory leaves
    `headroom_gib` free on a `capacity_gib` card. Clean = status ok, no other GPU process >= 100 MiB while timing.
    A later summary line for the same run name replaces an earlier one."""
    latest: dict[tuple[str, str], dict] = {}
    for p in summary_files:
        for line in p.read_text().splitlines():
            s = json.loads(line)
            latest[(p.parent.name, s["name"])] = s
    ok = [s for s in latest.values()
          if s.get("status") == "ok" and s["config"]["mode"] == mode
          and not s.get("other_gpu_procs_during_timing_mib")
          and s["max_memory_reserved_gib"] <= capacity_gib - headroom_gib]
    if not ok:
        raise SystemExit("no eligible runs")
    return max(ok, key=lambda s: s["tokens_per_s"])


def write_single_run_toml(path: Path, cfg: dict, header: str) -> None:
    def val(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, list):
            return "[" + ", ".join(val(x) for x in v) + "]"
        return repr(v)

    lines = [f"# {h}" for h in header.splitlines()] + ["", "[[run]]"]
    lines += [f"{k} = {val(v)}" for k, v in cfg.items()]
    path.write_text("\n".join(lines) + "\n")


def print_report(summary_files: list[Path]) -> None:
    """Markdown table of every run in the given summary.jsonl files (later lines for a name win)."""
    cols = ["config", "run", "status", "seq×mb", "tok/s", "M tok/day", "step med (s)", "alloc GiB", "reserved GiB",
            "smi proc GiB", "GPU util %", "W", "host load1", "other GPU procs (MiB)"]
    print("| " + " | ".join(cols) + " |")
    print("|" + " --- |" * len(cols))
    for p in summary_files:
        latest: dict[str, dict] = {}
        for line in p.read_text().splitlines():
            s = json.loads(line)
            latest[s["name"]] = s
        for s in latest.values():
            c = s["config"]

            def f(k, fmt="{:.2f}"):
                v = s.get(k)
                return "–" if v is None else fmt.format(v)

            intr = s.get("other_gpu_procs_during_timing_mib")
            print("| " + " | ".join([
                p.parent.name, s["name"], s["status"], f"{c['seq_len']}×{c['micro_batch']}",
                f("tokens_per_s", "{:,.0f}"), f("tokens_per_day_M", "{:,.0f}"), f("step_time_median_s", "{:.3f}"),
                f("max_memory_allocated_gib"), f("max_memory_reserved_gib"), f("smi_peak_process_gib"),
                f("gpu_util_mean_pct", "{:.0f}"), f("power_mean_w", "{:.0f}"), f("host_load1_mean", "{:.0f}"),
                "not recorded" if intr is None else (json.dumps(intr) if intr else "none"),
            ]) + " |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, nargs="?")
    ap.add_argument("--only", nargs="*", help="run names to execute")
    ap.add_argument("--tokens", type=Path, default=ROOT / "runs/e03/tokens.npy")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs/e03", help="output root (default runs/e03)")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--select-best", type=Path, metavar="OUT_TOML",
                    help="write a one-run config from the best clean run in --from (E03 selection rule)")
    ap.add_argument("--from", dest="from_", type=Path, nargs="*", default=[], help="summary.jsonl files")
    ap.add_argument("--mode", default="distill")
    ap.add_argument("--name", help="run name for --select-best")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=TOML_VALUE", help="overrides for --select-best")
    ap.add_argument("--report", action="store_true", help="print a markdown table of the --from summaries")
    a = ap.parse_args()

    if a.report:
        print_report(a.from_)
        return
    if a.select_best:
        best = select_best(a.from_, a.mode)
        cfg = dict(best["config"])
        src = f"{best['name']} ({best['tokens_per_s']:.0f} tok/s, reserved {best['max_memory_reserved_gib']:.2f} GiB)"
        for kv in a.set:
            k, v = kv.split("=", 1)
            if k not in DEFAULTS:
                raise SystemExit(f"unknown key {k}")
            cfg[k] = tomllib.loads(f"x = {v}")["x"]
        cfg["name"] = a.name or f"{best['name']}_long"
        cfg = {"name": cfg.pop("name"), **cfg}
        header = (f"Generated by scripts/bench_throughput.py --select-best from {[str(p.resolve().relative_to(ROOT)) for p in a.from_]}\n"
                  f"Best clean {a.mode} run: {src}; overrides: {a.set}")
        write_single_run_toml(a.select_best, cfg, header)
        print(a.select_best.read_text())
        return

    stem = a.config.stem
    base_out = a.runs_dir.resolve() / stem
    runs = load_runs(a.config)
    if a.child:
        cfg = next(r for r in runs if r["name"] == a.child)
        s = run_one(cfg, base_out / cfg["name"], a.tokens)
        print(json.dumps({k: s.get(k) for k in ("name", "status", "tokens_per_s", "max_memory_allocated_gib",
                                                 "smi_peak_process_gib", "step_time_median_s")}), flush=True)
        return

    if not a.tokens.exists():
        print(f"building {a.tokens}", flush=True)
        build_tokens(a.tokens)
    base_out.mkdir(parents=True, exist_ok=True)
    for cfg in runs:
        if a.only and cfg["name"] not in a.only:
            continue
        print(f"=== {cfg['name']}", flush=True)
        rc = subprocess.run([sys.executable, __file__, str(a.config), "--tokens", str(a.tokens), "--runs-dir",
                             str(a.runs_dir), "--child", cfg["name"]]).returncode
        sp = base_out / cfg["name"] / "summary.json"
        if sp.exists():
            s = json.loads(sp.read_text())
        else:
            s = {"name": cfg["name"], "status": f"crashed rc={rc}", "config": cfg}
        with (base_out / "summary.jsonl").open("a") as f:
            f.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
