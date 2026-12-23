# E03: 3090 throughput and memory for BitDistill distillation and teacher fine-tuning

- **Status:** done, re-run on the repaired workstation 2026-12-22 (48 GB RAM, D022/D023): sweeps, the 30-minute run (with the trained-student export for E04) and the bf16-cast study (C12, reported in [student.md](../student.md#the-bf16-cast-study-claim-c12)). The 2026-12-20 numbers (faulty RAM, D012) are kept below as **pre-fix (superseded)**.
- **Phase:** 0 ([plan](../plan.md), "Throughput benchmark on the 3090" and "3090 budget")
- **Paper:** [C07](../../paper/claims.md#c07) (BitDistill fits in 24 GB at 2–4k context, 12–17 GB); the training-cost paragraph of the method section.

## Question

How many tokens per second (and per day) does the 3090 sustain for (a) BitDistill distillation of the ternary 0.5B student from a frozen bf16 0.5B teacher and (b) a bf16 full fine-tune of the 0.5B teacher, and how much VRAM do they need? The answer sets the token budgets of Phases 2, 4 and 5 (e.g. whether a 1B-token distillation run takes 2.5 days or more) and tests C07.

## Protocol (fix before running)

Written 2026-12-20 ~23:05, *after* a 20 s smoke run (two configs, used only to check the script) and while the distillation sweep had just started; see Deviations.

- **Hypothesis / expected result:** the plan's estimates: distillation ~430M tokens/day (≈ 4,980 tok/s) and fine-tuning ~580M tokens/day (≈ 6,710 tok/s), both assuming ~20 TFLOPS effective; distillation peak VRAM 12–17 GB with fused chunked losses and a 1k relation window.
- **Model(s) and checkpoint(s):** `Qwen/Qwen2.5-Coder-0.5B` snapshot `8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301`. Distillation student = `tercel.student.surgery` on that checkpoint loaded in fp32 (untrained, "dummy" student); teacher = the same checkpoint in bf16, frozen, as a stand-in for `teacher-0.5b-sft` (identical architecture and cost). Fine-tune = the stock checkpoint, fp32 master weights.
- **Training step:** AdamW (`fused=True`, lr 1e-5, betas 0.9/0.95, wd 0), bf16 autocast, SDPA attention, non-reentrant activation checkpointing of every decoder layer (unless a run says otherwise), one optimizer step per micro-batch (`grad_accum = 1`). Distillation loss `L = CE + 1·LD + 1e3·AD`, τ = 5, CE and LD through the fused chunked LM-head loss (1024-position chunks, full logits never materialized), AD = Q/K/V relation KL at the last layer (23) over a 1024-token window with a random start per step (formulation in [student.md](../student.md#attention-relation-distillation-ad)). Fine-tune loss = CE only, same fused chunked loss.
- **Data:** 24,000,000 tokens of Python source from the workstation venv's `site-packages` (5,632 files, 512 B–200 kB, shuffled with seed 0, EOS-joined, Qwen2.5-Coder tokenizer), `runs/e03/tokens.npy`; sequences are random contiguous windows. Content does not affect throughput beyond the sequence length.
- **Config:** [`configs/bench_distill_sweep.toml`](../../configs/bench_distill_sweep.toml) (seq 2048 × micro-batch 1/2/4/8; seq 4096 × 1/2/4), [`configs/bench_finetune_sweep.toml`](../../configs/bench_finetune_sweep.toml), then one 30-minute distillation run and one 4-minute fine-tune run at the best configs (files added before they run). Seed 0.
- **Metrics:** tokens/s = (micro-batch × seq len × grad_accum) × timed steps / Σ timed step times, after 5 warm-up steps; step time median/mean/p90 (`torch.cuda.synchronize` around each step); peak VRAM as `torch.cuda.max_memory_allocated`, `max_memory_reserved`, and the nvidia-smi per-process peak (1 s polling); GPU utilization and power during the timed window. Tokens/day = tokens/s × 86,400. "Plan-equivalent TFLOPS" = 8 × 494M × tokens/s (distill) or 6 × 494M × tokens/s (fine-tune), the plan's FLOP model, which ignores attention FLOPs and checkpoint recomputation. Best config = highest tokens/s whose peak reserved memory leaves ≥ 2 GB headroom on 24 GB.
- **Decides:** C07 is supported if the best distillation config at seq ≥ 2048 fits with peak reserved ≤ 17 GB; the Phase 4 token budget is set from the measured tokens/day.
- **Budget:** about 2 h of exclusive GPU time (`flock /tmp/tercel-gpu.lock`): sweeps ~45 min, 30-minute run, fine-tune ~10 min.

## Environment (post-fix reference, 2026-12-22)

| Field | Value |
| --- | --- |
| Date | 2026-12-22 EST: distill sweep 14:34–14:55, fine-tune sweep 14:55–15:03, d2048_mb1 re-run 15:04–15:07, 30-minute run 15:07:19–15:37:53, bf16-cast study 15:39–15:42 |
| Git commit | `156318f-dirty` (`scripts/bench_throughput.py` export double-check and `src/tercel/student/export.py` header fix were edited during the 30-minute run; they only touch the export after training) |
| Machine | 3090 workstation (Ryzen 9 3950X, 32 threads, **48 GB** non-ECC RAM after removing the faulty DIMM: 2×8 GB + 1×32 GB at 2133 MT/s, D022/D023) |
| GPU, driver, CUDA | RTX 3090 24 GB, driver 570.195.03, torch CUDA runtime 12.6, cuDNN 9.10.02 (91002); same as pre-fix |
| torch / transformers / Python | 2.14.1+cu126 / 5.27.1 / 3.12.13; same as pre-fix |
| Token data | `runs/e03/tokens.npy`, rebuilt twice with the same code (`build_tokens`, `RAYON_NUM_THREADS=16`): sha256 `d37f443f67dd90cb488131e9d02666f025a0ce88e4159c05ac20f6b6f1df95cb` both times, **identical to the pre-fix file**; `runs/e03/tokens.SHA256SUMS` |
| GPU at start/end of every config | nvidia-smi process list in `runs/e03/gpu-snapshots.log`: only gnome-shell (194 MiB) and Xwayland (6 MiB), graphics-only, no compute process. (The brief expected Chrome's ~43 MiB; after the reboot the desktop compositor holds the display allocation instead.) `other_gpu_procs_during_timing_mib` = {} for every run. |
| Command | `HF_HUB_OFFLINE=1 flock /tmp/tercel-gpu.lock uv run python scripts/bench_throughput.py configs/<config>.toml`, wrapped by `runs/e03/chain.sh` / `runs/e03/snap.sh` |
| Run dir | `runs/e03/<config stem>/<run>/{summary.json,steps.jsonl,smi.csv}`; pre-fix runs moved to `runs/e03-prefix/` |

## Results

All runs: seed 0, AdamW lr 1e-5, 5 warm-up steps, then ~150 s timed (75 s for fine-tune, 1,800 s for the long run), one optimizer step per micro-batch. Tables come from `uv run python scripts/bench_throughput.py --report --from <summary.jsonl ...>`. "Plan-equiv. TFLOPS" = 8 × 494M × tok/s (distill) or 6 × 494M × tok/s (fine-tune).

### Distillation sweep

`configs/bench_distill_sweep.toml`, every config clean (no other compute process on the GPU while timing, no OOM, no crash). The rerun config was needed only for `d2048_mb1`: its sweep child imported `tercel` from pre-fix `.pyc` files, before Main purged them at ~14:37. It was re-run with fresh bytecode via `configs/bench_distill_rerun.toml --only d2048_mb1`, and that re-run is the reference value. The sweep value (4,070 tok/s at host load 12.8) is shown in brackets.

| seq × micro-batch | tok/s | M tok/day | step median (s) | step p90 (s) | max allocated (GiB) | max reserved (GiB) | nvidia-smi process peak (GiB) | GPU util % | power (W) | host load1 | plan-equiv. TFLOPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 × 1 | 3,800 [4,070] | 328 | 0.507 | 0.571 | 11.49 | 13.16 | 13.47 | 92 | 322 | 23 [13] | 15.0 |
| 2048 × 2 | 4,556 | 394 | 0.854 | 1.006 | 11.69 | 13.08 | 13.40 | 94 | 332 | 21 | 18.0 |
| 2048 × 4 | 5,183 | 448 | 1.571 | 1.590 | 12.08 | 13.35 | 13.66 | 99 | 342 | 22 | 20.5 |
| **2048 × 8** | **5,366** | **464** | 3.054 | 3.076 | 12.87 | 13.99 | 14.30 | 99 | 341 | 35 | **21.2** |
| 4096 × 1 | 4,528 | 391 | 0.904 | 0.922 | 11.69 | 13.08 | 13.40 | 96 | 339 | 30 | 17.9 |
| 4096 × 2 | 4,870 | 421 | 1.668 | 1.689 | 12.08 | 13.35 | 13.66 | 98 | 339 | 32 | 19.2 |
| 4096 × 4 | 5,082 | 439 | 3.194 | 3.214 | 12.87 | 13.99 | 14.30 | 99 | 339 | 31 | 20.1 |

Best config by the protocol rule: **2048 × 8, 5,366 tok/s ≈ 464M tokens/day, 13.99 GiB peak reserved**, the same choice as before the fix. `configs/bench_distill_30min.toml` was regenerated from these summaries with `--select-best`; only its header changed.

### 30-minute distillation run (2048 × 8, flip-rate tracking every 100 steps, export)

`configs/bench_distill_30min.toml`, run dir `runs/e03/bench_distill_30min/d2048_mb8_30min/`. The numbers come from `summary.reconstructed.json`, recomputed from `steps.jsonl` and `smi.csv` (see Deviations: the export check raised before `summary.json` was written, so the torch allocator peaks were not saved).

| Metric | Value |
| --- | --- |
| Steps (timed) | 608 (603), 1,799.7 s timed |
| **Sustained tok/s** | **5,490** (474M tok/day, 21.7 plan-equiv. TFLOPS) |
| tok/s by tenth of the run | 5,329 · 5,296 · 5,286 · 5,385 · 5,512 · 5,621 · 5,615 · 5,621 · 5,639 · 5,626 |
| Step median / p90 | 2.926 s / 3.089 s |
| nvidia-smi process peak | 15.23 GiB (sweep 2048 × 8: 14.30 GiB; the extra ~0.9 GiB is the flip-rate tracker's previous-codes buffer and the GPU-side export path [INFERENCE]) |
| GPU util / power / SM clock / max temp | 99.5 % / 343 W / 1,887 MHz / 68 °C |
| Host load1 (mean, min–max) | 16.0 (11.4–23.6); snapshots: start 12.97, end 24.73 |
| GPU process list, start and end | gnome-shell 194 MiB + Xwayland 6 MiB only |
| Loss | step 1: CE 16.33, LD 0.465, AD 0.0256; step 608: CE 5.40, LD 0.144, AD 0.0158; CE mean over the last 50 steps 4.69 |
| Flip rate (share of codes changed per 100 steps) | 0.338 % (step 100), 0.272 %, 0.246 %, 0.237 %, 0.227 %, 0.224 % (step 600) |

Throughput rose by 6 % about 40 % of the way into the run (5,29x → 5,62x tok/s), while the 1-minute load average stayed between 14.6 and 17.8 in every tenth. The step is therefore not explained by the load average. Likely causes are a change in what the other jobs were doing (memory-bandwidth or launch interference that load1 does not capture) [INFERENCE]; it was not isolated.

**Student export (ternary-v1, for E04):** `checkpoints/e03-student-ternary-v1/` (a copy of `<run dir>/student-ternary-v1/`, `sha256sum -c SHA256SUMS` OK). `model.safetensors` sha256 `ebc34d86a804d48e6537b94ec759d4c7c7727b092cac201df9d611052ecb2996`, `config.json` `94fd3bb8…`. Verification:
1. Two exports from the same in-memory student. Every tensor was equal, but the files differed in safetensors' `__metadata__` key order, which safetensors writes in hash-map order. `export.py` now sorts these keys (`canonicalize_safetensors_header`). After canonicalization both files hash to `ebc34d86…`.
2. Reload round trip: `load_ternary_v1` followed by `export_ternary_v1` with the fixed code reproduces `ebc34d86…` and `config.json` byte for byte.

### Fine-tuning (teacher stand-in: bf16 full fine-tune, CE only)

`configs/bench_finetune_sweep.toml`, 75 s timed per run, all clean.

| seq × micro-batch | checkpointing | tok/s | M tok/day | step median (s) | step p90 (s) | max allocated (GiB) | max reserved (GiB) | nvidia-smi process peak (GiB) | GPU util % | host load1 | plan-equiv. TFLOPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 × 2 | every layer | 8,435 | 729 | 0.467 | 0.482 | 9.09 | 10.01 | 10.32 | 94 | 28 | 25.0 |
| 2048 × 4 | every layer | 8,877 | 767 | 0.871 | 0.887 | 9.46 | 10.26 | 10.58 | 93 | 29 | 26.3 |
| 2048 × 8 | every layer | 9,839 | 850 | 1.652 | 1.667 | 10.21 | 11.50 | 11.81 | 100 | 25 | 29.2 |
| 4096 × 2 | every layer | 8,845 | 764 | 0.921 | 0.938 | 9.46 | 10.27 | 10.58 | 99 | 23 | 26.2 |
| **2048 × 2** | **off** | **10,246** | **885** | 0.399 | 0.407 | 14.20 | 15.18 | 15.49 | 98 | 27 | **30.4** |

Best by the protocol rule: **2048 × 2 without checkpointing, 10,246 tok/s ≈ 885M tokens/day, 15.2 GiB reserved**. With checkpointing, the best is 2048 × 8 (9,839 tok/s, 11.5 GiB).

### Against the plan's budget

| Plan item | Plan (estimate) | Measured post-fix | Ratio |
| --- | --- | --- | --- |
| Distillation throughput | ~430M tok/day (~4,980 tok/s) | 464M/day (5,366 tok/s, 150 s sweep); **474M/day (5,490 tok/s) sustained over 30 min** | 1.08×; 1.10× |
| Teacher fine-tune throughput | ~580M tok/day (~6,710 tok/s) | 885M/day (10,246 tok/s, 2048 × 2, no checkpointing) | 1.53× |
| Effective compute (plan's FLOP model) | ~20 TFLOPS | 21.2–21.7 (distill), 30.4 (fine-tune) | 1.06–1.09×, 1.52× |
| Distillation peak VRAM | 12–17 GB | 13.8 GB allocated (12.87 GiB), 15.0 GB reserved (13.99 GiB), 15.4 GB nvidia-smi (14.30 GiB); 30-min run with flip tracking 16.4 GB nvidia-smi (15.23 GiB) | inside the range |

Distillation runs at 0.52× the fine-tune speed (5,366 / 10,246), against the plan's 0.75 (8/6 FLOP ratio), the same as pre-fix. At the sustained 30-minute rate, a 0.5B-token distillation run takes ≈ 1.05 days and 1B tokens ≈ 2.1 days (plan: 1–2.5 days). A 500M-token teacher fine-tune takes ≈ 0.57 day (plan: about 1 day).

**C07 check:** supported on repaired hardware. The best distillation configs at seq 2048 and 4096 (2048 × 8, 4096 × 4) peak at 13.99 GiB reserved (15.0 GB), below the 17 GB bound and inside 12–17 GB. The 30-minute run with flip tracking peaks at 15.23 GiB process memory (16.4 GB), still ≤ 17 GB. Peak memory matches pre-fix to three decimals in every config.

### Host RAM (48 GB)

Each benchmark process loads the 0.5B student (fp32) and teacher (bf16) on the host before moving them to the GPU, plus the 96 MB token array: a few GB per process [INFERENCE: not measured]. No run failed, was OOM-killed or slowed visibly from host memory pressure. While other agents' jobs ran, `free -g` read 35 of 45 GiB used (10 GiB available) at 15:4x. Host RAM was not a limit for E03. The pre-fix machine had 76 GB.

### Post-fix vs pre-fix

| Config | pre-fix tok/s | post-fix tok/s | Δ |
| --- | --- | --- | --- |
| distill 2048 × 1 | 3,326 | 3,800 | +14.3 % |
| distill 2048 × 2 | 4,650 | 4,556 | −2.0 % |
| distill 2048 × 4 | 5,421 | 5,183 | −4.4 % |
| distill 2048 × 8 | 5,759 | 5,366 (30-min: 5,490) | −6.8 % (−4.7 %) |
| distill 4096 × 1 | 4,596 | 4,528 | −1.5 % |
| distill 4096 × 2 | 5,233 | 4,870 | −6.9 % |
| distill 4096 × 4 | 5,572 | 5,082 | −8.8 % |
| fine-tune 2048 × 2 | 9,318 | 8,435 | −9.5 % |
| fine-tune 2048 × 4 | 10,114 | 8,877 | −12.2 % |
| fine-tune 2048 × 8 | 10,783 | 9,839 | −8.8 % |
| fine-tune 4096 × 2 | 9,594 | 8,845 | −7.8 % |
| fine-tune 2048 × 2 no ckpt | 11,024 | 10,246 | −7.1 % |

- **Memory is identical:** allocated and reserved peaks match to 3 decimals in every config, as expected for deterministic allocation.
- **Throughput is 2–12 % lower** in all but 2048 × 1. GPU-side conditions match: for 2048 × 8, the mean SM clock was 1,893 vs 1,884 MHz, temperature 63 vs 64 °C, utilization 99 % in both, and host load was similar (35 vs 23; fine-tune 23–29 vs 18–26). Power was lower, 341 vs 347 W (fine-tune 2048 × 8: 338 vs 345 W). Same clock with less power means more idle SM time between kernels, so the gap is most likely host-side [INFERENCE]. Candidates: host memory is now 3 mixed DIMMs at 2133 MT/s in an asymmetric dual-channel layout (pre-fix: 4 DIMMs), and/or different co-running jobs (pre-fix: CUDA builds and a llama-server; post-fix: a 6-core CPU llama-server, 5 `tercel.data.build scan` workers and a llama.cpp CUDA build, within the ≤ 8-cores-per-agent rule). Not isolated: that needs a run on an idle host.
  - *Added 2026-12-23 from [E16](E16-parity-noise-floor.md):* the same 4096 × 4 distillation step, on FIM shards, ran on a nearly idle host (load1 mean 6.8; 3 DIMMs at 2133 MT/s unchanged). It sustained **5,889 tok/s over 2 h**, at 99.5 % utilization and 348 W. That is +16 % over this sweep's 5,082 (load 31) and +6 % over pre-fix 5,572 (load 35). So the post-fix gap comes from co-running host load, not the DIMM layout. The 30-minute run's mid-run +6 % step is consistent with this. Budget distillation at ~5.9k tok/s (≈ 510M tokens/day) on a quiet host.
- 2048 × 1 is launch-bound, and its pre-fix value was measured at host load 46. Post-fix, it measured 3,800 at load 23 and 4,070 at load 13. This config tracks host load, not hardware.
- The pre-fix best-config choices (2048 × 8 distill, 2048 × 2 no-ckpt fine-tune) and all qualitative conclusions still hold. The plan margins shrink: distill from 1.16× to 1.08–1.10×, fine-tune from 1.64× to 1.53×.

## Deviations from protocol

- **Host CPU not idle.** The brief capped every other agent at 8 cores until "E03 timed runs done", but their combined load kept load1 at 13–35 during timing (snapshots 13–34). The protocol only requires an idle GPU, and host load is reported per run. The ≤ 8-core cap was lifted only after the 30-minute run had ended (signal sent at ~15:39; run ended 15:37:53).
- **Stale bytecode in one run.** The sweep's `d2048_mb1` child imported pre-fix `.pyc`. It was re-run with fresh bytecode, and the re-run is reported. All other runs started after the purge, so their `__pycache__` was rebuilt from source at 14:37:05.
- **30-minute run: `summary.json` lost.** The new double-export check raised `export not reproducible` after training. The two files differed only in safetensors metadata key order (tensors equal; see the export paragraph), and the summary was written after the export, so it was never saved. Throughput, step times, nvidia-smi peaks, loss and flip rates are reconstructed exactly from `steps.jsonl` and `smi.csv` (`summary.reconstructed.json`). The torch `max_memory_allocated/reserved` of this run are lost; nvidia-smi peaks are reported instead. The script now writes `summary.json` before exporting.
- **Code changed during the 30-minute run** (export path only: the export double-check in `scripts/bench_throughput.py`, and `canonicalize_safetensors_header` in `src/tercel/student/export.py`, applied after the run to both export copies). Training code was untouched.
- The desktop baseline on the GPU is now gnome-shell + Xwayland (200 MiB) instead of Chrome (~43 MiB).

## Takeaways

- **C07 is supported on repaired hardware:** full BitDistill at 2k and 4k context peaks at 14.0 GiB reserved (15.0 GB), and at 16.4 GB nvidia-smi with flip tracking over 30 minutes.
- **The plan's throughput estimates hold with smaller margins:** distillation sustains 474M tokens/day (plan 430M, +10 %), fine-tuning 885M/day (plan 580M, +53 %). Phase 4's 0.5–1B-token distillation fits in 1.05–2.1 days; Phase 2's teacher fine-tune in under a day. Budget the phases from the post-fix numbers.
- **Throughput depends on the host.** Even at 99 % GPU utilization, post-fix runs are 2–12 % slower than pre-fix at matched GPU clocks, and the 30-minute run moved by 6 % mid-run with no change in load average. For long runs, plan on ±10 % and keep CPU-heavy jobs off the host when timing matters.
- **The trained-student export is deterministic** once the safetensors metadata order is fixed, and it survives a reload round trip byte for byte.

## Pre-fix (superseded, 2026-12-20, faulty RAM D012)

Kept for the record; compared above. Not a reference for any decision. Run dirs: `runs/e03-prefix/`.

### Pre-fix environment
| Field | Value |
| --- | --- |
| Date started | 2026-12-20: smoke 22:57, sweep 23:03–23:14, re-run 23:14:52–23:32:24, fine-tune sweep from 23:32 (EST) |
| Git commit | `f099604-dirty` (this batch's uncommitted `src/tercel/student/`, `scripts/bench_throughput.py`, `configs/bench_*.toml`) |
| Machine | 3090 workstation (Ryzen 9 3950X, 76 GB non-ECC RAM, **faulty: single-bit flips confirmed by a RAM test, D012**) |
| GPU, driver, CUDA | RTX 3090 24 GB (23.57 GiB usable), driver 570.195.03, torch CUDA runtime 12.6, cuDNN 9.10.02 (91002) |
| torch / transformers | 2.14.1+cu126 / 5.27.1 |
| llama.cpp commit | n/a |
| Command | `HF_HUB_OFFLINE=1 flock /tmp/tercel-gpu.lock uv run python scripts/bench_throughput.py configs/<config>.toml` |
| Run dir | `runs/e03/<config stem>/<run>/{summary.json,steps.jsonl,smi.csv}` |



All runs: seed 0, AdamW lr 1e-5, 5 warm-up steps then ~150 s timed (75 s for fine-tune), one optimizer step per micro-batch. Tables are produced by `uv run python scripts/bench_throughput.py --report --from <summary.jsonl ...>`.

#### Distillation, clean runs (no other compute process on the GPU while timing)

From `configs/bench_distill_rerun.toml` (all but `d4096_mb4`) and `configs/bench_distill_sweep.toml` (`d4096_mb4`, the only sweep run with nothing else on the GPU). nvidia-smi at the start of the re-run, inside the lock: only Chrome's GPU process (~43 MiB).

| seq × micro-batch | tok/s | M tok/day | step median (s) | step p90 (s) | max allocated (GiB) | max reserved (GiB) | nvidia-smi process peak (GiB) | GPU util % | power (W) | host load1 | plan-equiv. TFLOPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 × 1 | 3,326 | 287 | 0.583 | 0.744 | 11.49 | 13.16 | 13.47 | 75 | 293 | 46 | 13.1 |
| 2048 × 2 | 4,650 | 402 | 0.824 | 1.014 | 11.69 | 13.08 | 13.40 | 91 | 333 | 35 | 18.4 |
| 2048 × 4 | 5,421 | 468 | 1.489 | 1.533 | 12.08 | 13.35 | 13.66 | 99 | 345 | 30 | 21.4 |
| **2048 × 8** | **5,759** | **498** | 2.833 | 2.874 | 12.87 | 13.99 | 14.30 | 99 | 347 | 23 | **22.8** |
| 4096 × 1 | 4,596 | 397 | 0.851 | 0.936 | 11.69 | 13.08 | 13.40 | 94 | 337 | 37 | 18.2 |
| 4096 × 2 | 5,233 | 452 | 1.552 | 1.586 | 12.08 | 13.35 | 13.66 | 98 | 345 | 31 | 20.7 |
| 4096 × 4 | 5,572 | 481 | 2.922 | 2.980 | 12.87 | 13.99 | 14.30 | 99 | 347 | 35 | 22.0 |

"Plan-equiv. TFLOPS" = 8 × 494M × tok/s, the plan's FLOP model; it leaves out attention FLOPs and the forward recomputed by activation checkpointing, so the hardware does more work than this.

Best config by the protocol rule (highest tok/s with ≥ 2 GB headroom): **seq 2048 × micro-batch 8, 5,759 tok/s ≈ 498M tokens/day, 14.0 GiB peak reserved**. At 4096 the best was ×4 (5,572 tok/s, 14.0 GiB). Larger micro-batches were not tried (memory allowed them; see Takeaways).

Loss terms are sane: on the untrained student CE fell from 15.99 (step 1) to 4.6–6.7 within 100–250 steps at lr 1e-5, LD ≈ 0.15–0.22, AD (Algorithm 1, T = 1) ≈ 0.019–0.026 (`steps.jsonl`). These are not results; they only show the objective trains.

#### Distillation, contaminated sweep runs (for the record)

`configs/bench_distill_sweep.toml`, 23:03–23:14. Other agents' unlocked GPU processes (a CUDA llama-server, a parity script) held memory beside the benchmark, and host load was 35–64. Foreign GPU memory below = nvidia-smi total − this process − the ~1.5 GB desktop baseline seen in the smoke runs.

| run | tok/s | max reserved (GiB) | foreign GPU memory (GiB, mean / max) | outcome |
| --- | --- | --- | --- | --- |
| 2048 × 1 | 3,196 | 13.16 | 0.6 / 1.3 | ok, 4% below the clean re-run |
| 2048 × 2 | 4,874 | 13.08 | 1.1 / 4.8 | ok, 5% above the clean re-run |
| 2048 × 4 | 5,355 | 13.35 | 2.6 / 6.8 | ok, 1% below |
| 2048 × 8 | – | 13.40 | 8.1 / 8.1 | **OOM**: other processes held 8.1 GB |
| 4096 × 1 | 4,012 | 13.08 | 4.6 / 9.2 | ok, 13% below |
| 4096 × 2 | – | – | – | **crashed**: `CUBLAS_STATUS_NOT_SUPPORTED` in `cublasLtMatmulAlgoGetHeuristic` (teacher q_proj); clean re-run fine |

Smoke runs (20 s timed, `runs/e03/e03_smoke/`, host load not recorded): distillation 2048 × 1 with the flip-rate tracker every 5 steps, 3,916 tok/s, 13.51 GiB reserved; fine-tune 2048 × 1, 7,128 tok/s, 9.99 GiB reserved. The smoke distillation run was 18% faster than the clean 150 s re-run of the same config (3,326); at micro-batch 1 the step is partly launch-bound (75% GPU utilization) and the host load average differed (smoke: other agents had not yet started their CPU-heavy jobs; re-run: 46). The larger micro-batches are at 98–99% GPU utilization and should be much less sensitive to host load.

#### Fine-tuning (teacher stand-in: bf16 full fine-tune, CE only)

`configs/bench_finetune_sweep.toml`, 23:32–23:46, stock Qwen2.5-Coder-0.5B, fp32 master weights + fused AdamW, bf16 autocast, CE through the fused chunked LM-head loss, 75 s timed per run. No other compute process ≥ 100 MiB on the GPU while timing in any run.

| seq × micro-batch | checkpointing | tok/s | M tok/day | step median (s) | step p90 (s) | max allocated (GiB) | max reserved (GiB) | nvidia-smi process peak (GiB) | GPU util % | host load1 | plan-equiv. TFLOPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 × 2 | every layer | 9,318 | 805 | 0.435 | 0.444 | 9.09 | 10.01 | 10.32 | 99 | 20 | 27.6 |
| 2048 × 4 | every layer | 10,114 | 874 | 0.805 | 0.819 | 9.46 | 10.26 | 10.58 | 100 | 26 | 30.0 |
| 2048 × 8 | every layer | 10,783 | 932 | 1.510 | 1.524 | 10.21 | 11.50 | 11.81 | 98 | 18 | 32.0 |
| 4096 × 2 | every layer | 9,594 | 829 | 0.847 | 0.859 | 9.46 | 10.27 | 10.58 | 99 | 22 | 28.4 |
| **2048 × 2** | **off** | **11,024** | **952** | 0.370 | 0.377 | 14.20 | 15.18 | 15.49 | 98 | 23 | **32.7** |

"Plan-equiv. TFLOPS" = 6 × 494M × tok/s. Best by the protocol rule: **2048 × 2 without checkpointing, 11,024 tok/s ≈ 952M tokens/day, 15.2 GiB reserved**; with checkpointing the best is 2048 × 8 (10,783 tok/s, 11.5 GiB). Fine-tune CE on the site-packages code was 0.84–1.30 at the end of each run.

#### Against the plan's budget

| Plan item | Plan (estimate) | Measured (best clean config) | Ratio |
| --- | --- | --- | --- |
| Distillation throughput | ~430M tok/day (~4,980 tok/s) | 498M tok/day (5,759 tok/s, 2048 × 8) | 1.16× |
| Teacher fine-tune throughput | ~580M tok/day (~6,710 tok/s) | 952M tok/day (11,024 tok/s, 2048 × 2, no checkpointing) | 1.64× |
| Effective compute (plan's FLOP model) | ~20 TFLOPS | 22.8 (distill), 32.7 (fine-tune) | 1.14×, 1.64× |
| Distillation peak VRAM | 12–17 GB | 13.8 GB allocated (12.87 GiB), 15.0 GB reserved (13.99 GiB), 15.4 GB nvidia-smi (14.30 GiB) | inside the range |
| Student weights + grads + AdamW | ~8 GB | not measured separately; 16 B × 494M = 7.9 GB by construction | – |
| Teacher 0.5B bf16 | ~1 GB | not measured separately; 2 B × 494M = 0.99 GB | – |
| Logits with fused chunked losses | < 1 GB | not isolated; peak allocated grows only 1.4 GiB from 2048 × 1 to 2048 × 8 | – |
| Activations with checkpointing | ~2–6 GB | not isolated (included in the totals) | – |

The plan budgets distillation at 8/6 of the fine-tune cost (ratio 0.75). Measured, distillation runs at 0.52× the fine-tune speed (5,759 / 11,024 tok/s; 0.53× comparing both with checkpointing at 2048 × 8). The extra cost comes from the quantizers (weight ternarization and per-token activation quantization in every BitLinear call, including the recompute), the teacher forward, the AD term, and the second (teacher) LM-head matmul in the fused loss; it was not broken down further.

At the measured rates (estimates for planning, from 150 s and 75 s windows): a 0.5B-token distillation run takes ≈ 1.0 day and 1B tokens ≈ 2.0 days (plan: 1–2.5 days); a 500M-token teacher fine-tune takes ≈ 0.5 day (plan: about 1 day). The warm-up (ternary student, CE only, no teacher) was not measured.


#### Pre-fix deviations

- The protocol was written after a 20-second smoke run of two configs (`/tmp/e03_smoke.toml`, results in `runs/e03/e03_smoke/`) and after the distillation sweep had been launched. Nothing in the protocol was changed in response to sweep results.
- **GPU not exclusive during the sweep.** Despite the lock, other agents' processes ran on the GPU during every sweep run before `d4096_mb4` (table above). Those configs were re-run (`configs/bench_distill_rerun.toml`) under the lock with nothing else on the GPU; the re-run numbers are the results. The script now records other compute processes during timing (`other_gpu_procs_during_timing_mib`) and the host load average.
- **Host CPU not idle.** Other agents' CPU jobs (llama.cpp CUDA builds, a CPU llama-server, data downloads) kept the host load average at 23–46 on 32 threads during the clean runs. The protocol only required an idle GPU. The host load is reported per run.
- **No 30-minute run, no fine-tune confirmation run.** Cancelled when the RAM fault was confirmed (D012: "stop generating results on the workstation"). The longest timed windows are 150 s (distillation) and 75 s (fine-tune). Step times were steady after the 5 warm-up steps (step-time p90 within 3% of the median for every distillation config with ≥ 8k tokens per micro-batch).
- The fine-tune sweep was chained after the distillation sweep with a separate `flock`; the re-run took the lock first when the sweep released it, so the fine-tune sweep ran after the re-run (23:32–23:46). No nvidia-smi process list was saved around it, but the per-run check found no other compute process on the GPU while timing.
- The AD formulation default changed from Eq. 12 to Algorithm 1 before the sweep started (smoke runs used Eq. 12); this does not change the cost.

#### Pre-fix takeaways (as written 2026-12-20)

- **C07 is supported (pre-fix hardware, D012):** full BitDistill (CE + LD + AD with a 1k window, fused chunked losses, checkpointing) on the 0.5B student with a 0.5B teacher peaks at 14.0 GiB reserved at 2048 × 8 and 4096 × 4, inside the plan's 12–17 GB and leaving ~9.5 GiB free on the card.
- **The plan's throughput estimates were conservative.** Distillation reaches 498M tokens/day (+16%), fine-tuning 952M/day (+64%). Phase 4's 0.5–1B-token run fits in 1–2 days; Phase 2's 300–500M-token teacher fine-tune in under a day.
- **Micro-batch matters more than sequence length.** At micro-batch 1 the step is partly launch- and host-bound (75% GPU utilization at 2048 × 1); from 8k tokens per micro-batch up, utilization is 98–99% and throughput flattens (5,421 → 5,759 tok/s going from 2048 × 4 to × 8). 4096-token sequences cost ~3% at equal tokens per step (5,572 vs 5,759 at 16k tokens), from the quadratic attention part.
- **Memory is mostly fixed cost.** Peak allocated grows only from 11.5 to 12.9 GiB between 2k and 16k tokens per micro-batch, so there is room to turn checkpointing off for distillation, to use the 1.5B-teacher ablation (+~2 GB of bf16 weights), or both (not measured). For fine-tuning, turning checkpointing off gave +18% at equal micro-batch (2048 × 2: 11,024 vs 9,318 tok/s) and +2% over the best checkpointed config (2048 × 8, 10,783 tok/s), for 15.2 vs 11.5 GiB reserved.
- **Untested speedups:** `torch.compile` of the decoder layers (fusing the quantizers' elementwise ops), partial checkpointing (`ckpt_every_n_layers`), and LM-head chunk size. The script supports all three.
- **Regenerate after the RAM fix:** every number here. Commands: the three sweep configs, then `configs/bench_distill_30min.toml` (the 30-minute run, which also exports the trained student for E04), each under the GPU lock with nothing else on the GPU. Record the host load average and the nvidia-smi process list at the start and end of the 30-minute run.
