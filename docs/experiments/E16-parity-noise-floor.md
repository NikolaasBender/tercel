# E16: Parity noise floor vs student training

- **Status:** running (protocol fixed 2026-12-23 ~01:10 EST, before any E16 training)
- **Phase:** 0 ([plan](../plan.md))
- **Paper:** [C14](../../paper/claims.md#c14) (an untrained or briefly trained student is numerically chaotic under per-token int8 activations); feeds Gate 0 / [E04](E04-parity.md) via [D026](../decisions.md#d026-build-acceptance-thread-count-invariance-and-how-gate-0-parity-is-judged)

## Question

How long must the ternary student be distilled before two PyTorch evaluations that differ only in floating-point rounding (fp32 vs fp64) agree to Gate 0's thresholds (top-1 ≥ 0.99, mean KL < 0.01)? Which export, if any, can decide the parity half of Gate 0? If none within 4 h, Gate 0's parity criterion needs a different student, or a different metric for an uncertain student (a D026 decision).

## Protocol (fix before running)

- **Hypothesis / expected result:**
  - The 608-step E03 student (lr 1e-5, 30 min) stays close to its surgery state. At lr 1e-5, Adam moves each latent by about 1e-5 per step, and that flips only about 0.2–0.3 % of codes per 100 steps (E03; C12 study).
  - Its fp32-vs-fp64 noise floor is top-1 0.884 and KL 0.0148 on 50 prompts, with a reference entropy of 5.5 nats (E04).
  - At lr 1e-4 (inside the plan's E07 range of 5e-5 / 1e-4 / 3e-4), CE and the reference entropy should fall well below the E03 values within an hour. The prediction is that the noise floor improves monotonically with training and passes the thresholds within 1–3 h.
  - The prediction is falsified if it plateaus below 0.99 or gets worse, for example because activation-quantizer boundary cases stay frequent however confident the model is.
- **Model(s) and checkpoint(s):**
  - Student: `tercel.student.surgery` on `Qwen/Qwen2.5-Coder-0.5B` snapshot `8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301`, fp32 latents.
  - Teacher: the same snapshot in bf16, frozen (stand-in for `teacher-0.5b-sft`).
  - Everything else is the same as E03's `d2048_mb8_30min`: L = CE + 1·LD + 1e3·AD (τ = 5, AD at the last layer, 1024-token window), AdamW fused, betas 0.9/0.95, weight decay 0, bf16 autocast, checkpointing on every layer, seq 2048 × micro-batch 8 (16,384 tokens/step).
  - **lr 1e-4, constant, no schedule:** the benchmark has no scheduler, and the 30-minute run used a constant lr too.
- **Data:** `runs/e03/tokens.npy` (24,000,000 tokens of Python from the venv's site-packages, sha256 `d37f443f67dd90cb488131e9d02666f025a0ce88e4159c05ac20f6b6f1df95cb`, checked before the run). Windows are random and contiguous, seed 0. 4 h at ~5.4k tok/s is about 78M tokens, i.e. about 3.2 passes over this stream. This is not FIM data; the student only has to become confident, not good.
- **Parity prompts:** the first 20 prompts of `configs/parity_prompts.jsonl` (E04's prompt set).
- **Config:**
  - [`configs/bench_e16_lr1e-4.toml`](../../configs/bench_e16_lr1e-4.toml), seed 0, `duration_s` 14,400 (4 h).
  - `export_at_s` = 60, 900, 1,800, 3,600, 7,200 and 10,800 s of timed training, plus a final export at the end or at an early stop. The 60 s export is an early check that the new export path works, and also a point on the curve.
  - Every export is written twice from the same in-memory student, and both copies must hash identically.
  - Command: `HF_HUB_OFFLINE=1 flock /tmp/tercel-gpu.lock systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 uv run python scripts/bench_throughput.py configs/bench_e16_lr1e-4.toml --runs-dir runs/e16`. Memory policy per D029.
  - [`configs/bench_e16_lr3e-4.toml`](../../configs/bench_e16_lr3e-4.toml) is identical except for lr 3e-4. It runs only if the lr 1e-4 run meets the stop rule within 2 h, using the remaining 4 h budget.
- **Measurement (per export):**
  - Command: `systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 uv run python scripts/parity_noise_floor.py --export <dir> --limit 20 --threads 8 --tag e16-<run>-t<mark> --modes per-token` (both modes for the final export). It runs on CPU, concurrently with training, one eval at a time with the newest export first (`runs/e16/evalwatch.py`). It writes `runs/parity/noise-floor-<tag>-fp32-vs-fp64-limit20/summary.json` and one line per export in `runs/e16/noise-floor.jsonl`.
  - Recorded from the `per-token` mode: top-1 agreement, mean KL, top-1 at reference margin ≥ 0.1, and mean reference entropy. The `none` mode (no activation quantization) is the exactness control; it runs only on the final export, because one mode takes ~38 min on CPU at the current host load.
  - Pre-run amendment (01:35): `--modes` and the per-token-only periodic evals were added after a timing check on the E03 export, before any E16 training.
  - From training: CE (mean of the last 50 steps before the export), flip rate (per 100 steps), step and tokens at the export.
- **Metric and the threshold that decides:**
  - An export is a **Gate 0 candidate** if its per-token noise floor has top-1 ≥ 0.99 and mean KL < 0.01 on the 20 prompts.
  - Stop rule: stop training (STOP file) when an export reaches both thresholds, or after 4 h of training, whichever comes first.
  - Best candidate: the earliest export that passes. If none passes, the one with the highest top-1, with KL breaking ties; it is reported as not passing.
  - The 20-prompt subset is a screening measurement. The candidate's full noise floor and E04 parity are Inference2's / Kernel's to run.
- **Budget:** ≤ 4 h of exclusive GPU training (≈ 78M tokens), starting after E01's queue reports "all GPU jobs done". Noise-floor runs on CPU, at about 8 threads each.

## Environment

Fill in when the run starts.

| Field | Value |
| --- | --- |
| Date started | |
| Git commit | |
| Machine | 3090 workstation (48 GB RAM, D022/D023) |
| GPU, driver, CUDA | RTX 3090 24 GB, driver 570.195.03, torch CUDA 12.6 |
| torch / transformers | 2.14.1+cu126 / 5.27.1 |
| llama.cpp commit | n/a |
| Command | see Protocol |
| Run dir | `runs/e16/bench_e16_lr1e-4/e16_lr1e-4/` |

## Results

Pending.

## Deviations from protocol

None yet.

## Takeaways

Pending.
