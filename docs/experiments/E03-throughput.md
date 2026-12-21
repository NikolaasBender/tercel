# E03: 3090 throughput and memory for BitDistill distillation and teacher fine-tuning

- **Status:** done (sweeps only; the 30-minute run was cancelled by the hardware stop, [D012](../decisions.md)). **All numbers were measured on the workstation before its faulty RAM was fixed: pre-fix, untrusted as artifacts, informative as timings.**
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

## Environment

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

## Results

All runs: seed 0, AdamW lr 1e-5, 5 warm-up steps then ~150 s timed (75 s for fine-tune), one optimizer step per micro-batch. Tables are produced by `uv run python scripts/bench_throughput.py --report --from <summary.jsonl ...>`.

### Distillation, clean runs (no other compute process on the GPU while timing)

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

### Distillation, contaminated sweep runs (for the record)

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

### Fine-tuning (teacher stand-in: bf16 full fine-tune, CE only)

`configs/bench_finetune_sweep.toml`, 23:32–23:46, stock Qwen2.5-Coder-0.5B, fp32 master weights + fused AdamW, bf16 autocast, CE through the fused chunked LM-head loss, 75 s timed per run. No other compute process ≥ 100 MiB on the GPU while timing in any run.

| seq × micro-batch | checkpointing | tok/s | M tok/day | step median (s) | step p90 (s) | max allocated (GiB) | max reserved (GiB) | nvidia-smi process peak (GiB) | GPU util % | host load1 | plan-equiv. TFLOPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 × 2 | every layer | 9,318 | 805 | 0.435 | 0.444 | 9.09 | 10.01 | 10.32 | 99 | 20 | 27.6 |
| 2048 × 4 | every layer | 10,114 | 874 | 0.805 | 0.819 | 9.46 | 10.26 | 10.58 | 100 | 26 | 30.0 |
| 2048 × 8 | every layer | 10,783 | 932 | 1.510 | 1.524 | 10.21 | 11.50 | 11.81 | 98 | 18 | 32.0 |
| 4096 × 2 | every layer | 9,594 | 829 | 0.847 | 0.859 | 9.46 | 10.27 | 10.58 | 99 | 22 | 28.4 |
| **2048 × 2** | **off** | **11,024** | **952** | 0.370 | 0.377 | 14.20 | 15.18 | 15.49 | 98 | 23 | **32.7** |

"Plan-equiv. TFLOPS" = 6 × 494M × tok/s. Best by the protocol rule: **2048 × 2 without checkpointing, 11,024 tok/s ≈ 952M tokens/day, 15.2 GiB reserved**; with checkpointing the best is 2048 × 8 (10,783 tok/s, 11.5 GiB). Fine-tune CE on the site-packages code was 0.84–1.30 at the end of each run.

### Against the plan's budget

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

## Deviations from protocol

- The protocol was written after a 20-second smoke run of two configs (`/tmp/e03_smoke.toml`, results in `runs/e03/e03_smoke/`) and after the distillation sweep had been launched. Nothing in the protocol was changed in response to sweep results.
- **GPU not exclusive during the sweep.** Despite the lock, other agents' processes ran on the GPU during every sweep run before `d4096_mb4` (table above). Those configs were re-run (`configs/bench_distill_rerun.toml`) under the lock with nothing else on the GPU; the re-run numbers are the results. The script now records other compute processes during timing (`other_gpu_procs_during_timing_mib`) and the host load average.
- **Host CPU not idle.** Other agents' CPU jobs (llama.cpp CUDA builds, a CPU llama-server, data downloads) kept the host load average at 23–46 on 32 threads during the clean runs. The protocol only required an idle GPU. The host load is reported per run.
- **No 30-minute run, no fine-tune confirmation run.** Cancelled when the RAM fault was confirmed (D012: "stop generating results on the workstation"). The longest timed windows are 150 s (distillation) and 75 s (fine-tune). Step times were steady after the 5 warm-up steps (step-time p90 within 3% of the median for every distillation config with ≥ 8k tokens per micro-batch).
- The fine-tune sweep was chained after the distillation sweep with a separate `flock`; the re-run took the lock first when the sweep released it, so the fine-tune sweep ran after the re-run (23:32–23:46). No nvidia-smi process list was saved around it, but the per-run check found no other compute process on the GPU while timing.
- The AD formulation default changed from Eq. 12 to Algorithm 1 before the sweep started (smoke runs used Eq. 12); this does not change the cost.

## Takeaways

- **C07 is supported (pre-fix hardware, D012):** full BitDistill (CE + LD + AD with a 1k window, fused chunked losses, checkpointing) on the 0.5B student with a 0.5B teacher peaks at 14.0 GiB reserved at 2048 × 8 and 4096 × 4, inside the plan's 12–17 GB and leaving ~9.5 GiB free on the card.
- **The plan's throughput estimates were conservative.** Distillation reaches 498M tokens/day (+16%), fine-tuning 952M/day (+64%). Phase 4's 0.5–1B-token run fits in 1–2 days; Phase 2's 300–500M-token teacher fine-tune in under a day.
- **Micro-batch matters more than sequence length.** At micro-batch 1 the step is partly launch- and host-bound (75% GPU utilization at 2048 × 1); from 8k tokens per micro-batch up, utilization is 98–99% and throughput flattens (5,421 → 5,759 tok/s going from 2048 × 4 to × 8). 4096-token sequences cost ~3% at equal tokens per step (5,572 vs 5,759 at 16k tokens), from the quadratic attention part.
- **Memory is mostly fixed cost.** Peak allocated grows only from 11.5 to 12.9 GiB between 2k and 16k tokens per micro-batch, so there is room to turn checkpointing off for distillation, to use the 1.5B-teacher ablation (+~2 GB of bf16 weights), or both (not measured). For fine-tuning, turning checkpointing off gave +18% at equal micro-batch (2048 × 2: 11,024 vs 9,318 tok/s) and +2% over the best checkpointed config (2048 × 8, 10,783 tok/s), for 15.2 vs 11.5 GiB reserved.
- **Untested speedups:** `torch.compile` of the decoder layers (fusing the quantizers' elementwise ops), partial checkpointing (`ckpt_every_n_layers`), and LM-head chunk size. The script supports all three.
- **Regenerate after the RAM fix:** every number here. Commands: the three sweep configs, then `configs/bench_distill_30min.toml` (the 30-minute run, which also exports the trained student for E04), each under the GPU lock with nothing else on the GPU. Record the host load average and the nvidia-smi process list at the start and end of the 30-minute run.
