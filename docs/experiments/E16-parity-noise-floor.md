# E16: Parity noise floor vs student training

- **Status:** done 2026-12-23. Training was stopped at 2 h, on Main's instruction, once Gate 0 moved to a relative-KL criterion. **No export passes the absolute thresholds:** top-1 peaks at 0.977, while KL stays 3–20× below 0.01. The protocol was fixed at ~01:10 EST and amended at 03:0x for FIM data, before any E16 training.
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
  - Everything else is the same as E03's `d2048_mb8_30min` (L = CE + 1·LD + 1e3·AD, τ = 5, AD at the last layer over a 1024-token window; AdamW fused, betas 0.9/0.95, weight decay 0; bf16 autocast; checkpointing on every layer; 16,384 tokens/step), except:
    - **seq 4096 × micro-batch 4**, to match the shards' row length. E03 measured this shape at 13.99 GiB reserved and 5,082 tok/s.
    - **lr 1e-4, constant, no schedule.** The benchmark has no scheduler, and the 30-minute run also used a constant lr.
- **Data: real FIM shards** (switched from `tokens.npy` at 03:0x, before any E16 training, on Main's suggestion).
  - The first 16 shards (b000–b015, sorted) of `data/shards/distill`: manifest sha256 `34a9c0ee6d87f8abd0bd9239328682a784a99947e2d7214278a4661e208c2e5c`, format in [data.md](../data.md#shard-format).
  - That is 31,063 rows of 4,096 tokens, about 127M token slots. Every shard is sha256-verified on load (`Shard(verify=True)`).
  - Whole rows are used in a seeded (0) shuffled order, without replacement. 4 h at ~5.1k tok/s is about 73M tokens, about 0.6 of the rows, so no row repeats.
  - Labels: the next token wherever it is REAL (flag bit 2). This is the "all tokens" objective, so padding is never a target, and it is not limited to the LOSS (middle) tokens.
  - **Limitations:**
    - Packed examples are not separated: attention and positions run across DOC_START boundaries (2–3 examples per row).
    - Throughput counts padding slots (1.6 % for this split).
    - The teacher is the stock model, not a FIM-fine-tuned one.
  - Code: `ShardBatches` in `scripts/bench_throughput.py` (config keys `shards`, `n_shards`). It was checked on CPU against the shard arrays (rows and labels exact for 4 rows), and the old token-stream path was re-checked as well.
- **Parity prompts:** the first 20 prompts of `configs/parity_prompts.jsonl` (E04's prompt set).
- **Config:**
  - [`configs/bench_e16_fim_lr1e-4.toml`](../../configs/bench_e16_fim_lr1e-4.toml), seed 0, `duration_s` 14,400 (4 h).
  - `export_at_s` = 60, 900, 1,800, 3,600, 7,200 and 10,800 s of timed training, plus a final export at the end or at an early stop. The 60 s export is an early check that the new export path works, and also a point on the curve.
  - Every export is written twice from the same in-memory student, and both copies must hash identically.
  - Command: `runs/e16/launch.sh configs/bench_e16_fim_lr1e-4.toml`. It waits for "all GPU jobs done", then runs `HF_HUB_OFFLINE=1 flock /tmp/tercel-gpu.lock systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 uv run python scripts/bench_throughput.py <config> --runs-dir runs/e16`, with nvidia-smi and load snapshots before and after. Memory policy per D029.
  - [`configs/bench_e16_fim_lr3e-4.toml`](../../configs/bench_e16_fim_lr3e-4.toml) is identical except for lr 3e-4. It runs only if the lr 1e-4 run meets the stop rule within 2 h, using the remaining 4 h budget.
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
- **Budget:** ≤ 4 h of exclusive GPU training (≈ 73M token slots), starting after E01's queue reports "all GPU jobs done". Noise-floor runs on CPU, at about 8 threads each.

## Environment

| Field | Value |
| --- | --- |
| Date | 2026-12-23 EST: training 03:44:30–05:45:16 (lock taken when E01 reported "all GPU jobs done"), noise-floor evals 03:5x–06:14 |
| Git commit | `b0c41d6-dirty` (from `summary.json`; this experiment's `bench_throughput.py` / `parity_noise_floor.py` / `export.py` changes are uncommitted) |
| Machine | 3090 workstation (Ryzen 9 3950X, 48 GB RAM, D022/D023) |
| GPU, driver, CUDA | RTX 3090 24 GB, driver 570.195.03, torch CUDA runtime 12.6 |
| torch / transformers / Python | 2.14.1+cu126 / 5.27.1 / 3.12.13 |
| llama.cpp commit | n/a (PyTorch only) |
| Command | `runs/e16/launch.sh configs/bench_e16_fim_lr1e-4.toml`; evals by `runs/e16/evalwatch.py`; figure by `uv run python runs/e16/plot_curve.py` |
| Run dir | `runs/e16/bench_e16_fim_lr1e-4/e16_fim_lr1e-4/`; eval results `runs/e16/noise-floor.jsonl` and `runs/parity/noise-floor-e16-*-fp32-vs-fp64-limit20/` |
| GPU / host during training | Snapshot at start: only gnome-shell (123 MiB). No other compute process while timing. Host load1: mean 6.8; 1.7 at start, 11.7 at the end |

## Results

### Training

- **Run:** 2,591 steps (2,586 timed, 7,217 s); 42.45M token slots (10,364 of the 31,063 rows, no row repeated); status `stopped`.
- **Throughput and memory:** 5,889 tok/s; step median 2.779 s, p90 2.784 s. Peak allocated 13.20 GiB, reserved 14.64 GiB, nvidia-smi process peak 14.95 GiB. GPU utilization 99.5 %, 348 W.
- **Loss:**

| step | CE | LD | AD | flip rate (codes changed per 100 steps) |
| --- | --- | --- | --- | --- |
| 1 | 16.64 | 0.452 | 0.0243 | – |
| 500 | 4.89 | 0.143 | 0.0154 | 2.19 % |
| 1,000 | 4.35 | 0.142 | 0.0138 | 2.35 % |
| 1,500 | 4.23 | 0.138 | 0.0127 | 2.44 % |
| 2,000 | 3.43 | 0.144 | 0.0111 | 2.54 % |
| 2,500 | 3.18 | 0.142 | 0.0108 | 2.54 % |

For comparison, E03's 30-minute run (lr 1e-5) flipped 0.22–0.34 % of codes per 100 steps, about 10× fewer. Its CE over the last 50 steps was 4.69, measured on a different stream (`tokens.npy`).

**Exports:** each was written twice with identical hashes, in 3.7–4.2 s; `sha256sum -c SHA256SUMS` was OK again before each eval.

| export | step | tokens | model.safetensors sha256 |
| --- | --- | --- | --- |
| `student-ternary-v1-t60s` | 27 | 0.44M | `84d94a0275ed29912e33dddff02f10f0181fde78890342d1b51ccfa2833e1113` |
| `student-ternary-v1-t900s` | 328 | 5.37M | `6103e8e27bdb8f5d7a4b0b664f09dd7549f5d1734fc1f3ae51cdf68d7f1fecc7` |
| `student-ternary-v1-t1800s` | 650 | 10.65M | `a0524a8f570640caf6bb7af7fc5edfefd9b0b49cd133c578ef61032b84e855a7` |
| `student-ternary-v1-t3600s` | 1,296 | 21.23M | `c5c2cca0eeb91f0f3af695169a773a52848d83e495e6b4882d9305b80283b40a` |
| `student-ternary-v1-t7200s` | 2,587 | 42.39M | `7a28f8607446ef7120cc2b88e6d0d75826e4f78cb3f0fd3d9564bed3047f2aaf` |
| `student-ternary-v1` (final, at the stop) | 2,591 | 42.45M | `6b0e54f1077dfb4633dc3171edd08219cad705c322fe42dd368c481ec81aa4e3` |

### Noise floor vs training

PyTorch fp32 vs fp64 on the same export, per-token int8 activation quantization, the first 20 parity prompts (17,014 positions), CPU, 8 threads. Each eval took 5.4–7.6 min, and 13.8 min for the final export with both modes. Step 0 is the untrained surgery student (`checkpoints/dummy-student-v1`). The E03 row is the 30-minute student of [E03](E03-throughput.md), measured the same way.

| student | tokens | top-1 | mean KL | max KL | top-1 at ref margin ≥ 0.1 | share of positions with margin < 0.1 | disagreements | ref entropy (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step 0 (untrained) | 0 | 0.4358 | 0.5329 | 2.32 | 0.4607 | 11.6 % | – | 6.29 |
| t60s | 0.44M | 0.9729 | 0.00047 | 0.0014 | 1.0000 | 19.9 % | 461 | 7.70 |
| **t900s** | 5.37M | **0.9769** | 0.00070 | 0.0052 | 0.9993 | 11.9 % | 393 | 5.67 |
| t1800s | 10.65M | 0.9756 | 0.00097 | 0.0071 | 0.9991 | 10.9 % | 415 | 5.27 |
| t3600s | 21.23M | 0.9706 | 0.00150 | 0.0101 | 0.9959 | 9.2 % | 500 | 4.67 |
| t7200s | 42.39M | 0.9639 | 0.00296 | 0.0459 | 0.9880 | 7.8 % | 615 | 4.05 |
| final (stop) | 42.45M | 0.9620 | 0.00287 | 0.0502 | 0.9893 | 8.0 % | – | 4.16 |
| E03 30-min (lr 1e-5, tokens.npy) | 9.96M | 0.8827 | 0.01479 | 0.144 | 0.9356 | 13.4 % | – | 5.52 |

Exactness control: with activation quantization off, the final export gives top-1 1.0 and KL 2.2e-11 (the E03 export: 1.0 and 5.5e-11). The fp32 and fp64 graphs agree exactly; the whole floor comes from per-token int8 rounding.

![E16 noise floor vs training tokens](../../figures/E16-noise-floor.png)

Readings:
- **Training removes the chaos almost at once.** At step 0, PyTorch disagrees with itself on 56 % of top-1 predictions (KL 0.53). After 27 steps at lr 1e-4, top-1 is at 0.973 and KL at 0.0005. The E03 student (608 steps at lr 1e-5) is still at 0.883 / 0.0148: at a 10× lower lr, the student barely leaves its surgery state.
- **Top-1 then plateaus and declines slowly:** 0.973 → 0.977 → 0.976 → 0.971 → 0.964 from 0.4M to 42M tokens. It never reaches 0.99. Almost every disagreement is a near-tie: top-1 at reference margin ≥ 0.1 is 0.988–1.000 throughout.
- **KL stays below the threshold but grows steadily** as the model sharpens: 0.0005, 0.0007, 0.0010, 0.0015, 0.0030. That is roughly proportional to training tokens from 5M on, while entropy falls from 5.7 to 4.0 nats. At t3600s it is 6.7× below 0.01; at t7200s 3.4× below. Max KL passes 0.01 at t3600s. Extrapolated linearly [INFERENCE], mean KL would reach 0.01 at about 140M tokens of this run.
- The decline is consistent with a sharper model amplifying the same activation-rounding flips: disagreements rise from 393 to 615 while the share of near-ties falls. It was not traced further (per-layer flip counts were not measured).

### Gate 0 candidate

- **No export meets the protocol's absolute criterion** (top-1 ≥ 0.99 and KL < 0.01).
- **Protocol fallback (highest top-1, KL as tie-break):** `runs/e16/bench_e16_fim_lr1e-4/e16_fim_lr1e-4/student-ternary-v1-t900s`, sha256 `6103e8e2…`: top-1 0.977, KL 0.0007.
- **Main's choice:** Main is running Gate 0 under the relative-KL criterion on `student-ternary-v1-t3600s` (`c5c2cca0…`; floor 0.9706 / 0.0015 / margin ≥ 0.1 0.9959). Its 20-prompt floor is above.

## Deviations from protocol

- **Stopped at 2 h, not at the stop rule or 4 h.** Main stopped the experiment because Nick moved Gate 0 to a relative-KL criterion and Phase 2 needed the GPU. The STOP file was written right after the t7200s export, and the run ended 4 steps later with the final export. The 10,800 s export and the lr 3e-4 run were not made.
- **Data switched to FIM shards** (protocol amendment at 03:0x, before any E16 training). Seq 4096 × micro-batch 4 instead of 2048 × 8.
- **`none`-mode control on the final export only** (protocol amendment at 01:35, before training). The one-mode eval took 38 min at host load ~40, before training started; during training, with the host nearly idle, it took 5–8 min.
- **Step-0 anchor added** (`checkpoints/dummy-student-v1`, run while the evaluator was idle). It was not in the protocol.
- The evaluator ran the newest export first, so results were not produced in export order. This does not affect the numbers.

## Takeaways

- **An absolute top-1 ≥ 0.99 gate cannot be met by any student in this training range**, not even by PyTorch against itself. With per-token int8 activations, fp32 vs fp64 agrees on top-1 0.96–0.98 of positions, the misses are near-ties, and the floor slowly worsens as the student sharpens. The Gate 0 thresholds of D026 therefore measure the student, not the runtime. That supports Nick's move to a relative criterion. KL is the better-behaved quantity: it stays well below 0.01 for the first ~40M tokens.
- **C14 needs refining.** The untrained student is chaotic (0.44 / 0.53), but 27 steps at lr 1e-4 remove that. What remains is a small floor that grows with training, roughly proportional to training tokens.
- **Recommended noise-floor reference for future parity gates:**
  1. Measure the floor on the **exact export** being gated: PyTorch fp32 vs fp64, per-token mode, the same prompts and positions as the parity run. Never reuse a floor from another checkpoint, because it moves about 2× per doubling of tokens.
  2. Judge llama.cpp vs PyTorch fp32 **against that floor**: mean KL(fp64 ‖ llama.cpp) ≤ k × the floor's mean KL, with k fixed in advance (e.g. 2). Also report top-1 at reference margin ≥ 0.1 next to the floor's value.
  3. Raw top-1 is reported, not gated.
  4. Use ≥ 50 prompts for the gate itself; 20 is a screen.
  5. Use the fp64 reference, not fp32, as the anchor, and keep `--modes none` as the exactness control (it must stay at top-1 1.0 and KL ~1e-11).
- For later students (Phase 4), measure the floor again on each released checkpoint. On this trend a well-trained student will have a floor KL above today's 0.003.
- **Throughput note:** this run's 4096 × 4 distillation sustained 5,889 tok/s at host load ~7. E03's post-fix sweep measured 5,082 tok/s at load ~31, and pre-fix 5,572 at load 35. This supports E03's inference that its post-fix slowdown came from the host, not the GPU ([E03](E03-throughput.md)).
