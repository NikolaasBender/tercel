# E05: Teacher learning-rate sweep (5e-6, 1e-5, 2e-5, 5e-5 on 50M tokens each)

- **Status:** done (2026-12-23 10:21 EST). **Chosen learning rate: 5e-6** (best on fast SAFIM; within the subset's resolution of 1e-5, and both pre-registered tie-breaks also favour 5e-6). E06 launched with it.
- **Phase:** 2 ([plan](../plan.md#phase-2-teacher-about-1-day))
- **Paper:** teacher recipe; feeds [C08](../../paper/claims.md#c08) through [E06](E06-teacher-finetune.md)

## Question

Which of the plan's three learning rates gives the best bf16 AST-FIM teacher after a short run, judged by the SAFIM fast subset? The winner is the learning rate of the full fine-tune (E06).

## Protocol (fixed 2026-12-23 before the first run, after a 15-step throughput probe)

- **Hypothesis / expected result:** all three runs lower FIM validation loss against stock. On fast SAFIM (infill) at least one learning rate is above stock bf16 on the same items, and 5e-5 is the most likely to overfit the training format or drift on L2R loss. These are expectations, not measurements; the paper publishes no learning rate.
- **Model:** `Qwen/Qwen2.5-Coder-0.5B` @ `8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301`, full fine-tune of all parameters (tied embedding).
- **Data:** `data/shards/teacher` (128 shards, manifest `34a9c0ee6d87f8abd0bd9239328682a784a99947e2d7214278a4661e208c2e5c`; 124,745 rows × 4,096 tokens; [data.md](../data.md)). Each shard is sha256-verified on load. All three runs see the same rows in the same order: the first 12,208 rows of the seed-0 permutation of all rows (1,526 steps × 8 rows = 50,003,968 row tokens, padding included). E06's first 50M tokens are the same rows.
- **Objective** ([`tercel.train.data`](../../src/tercel/train/data.py)): mean cross-entropy over the LOSS-flagged targets of an optimizer step (FIM: middle and end token; L2R: every token except an example's first). Attention and positions are reset at every DOC_START (transformers' packed-sequence mask from restarted `position_ids`), so each example sees only its own prompt, as on llama-server. The LM head runs only at target positions.
- **Training** ([`tercel.train.finetune`](../../src/tercel/train/finetune.py)): fp32 master weights, bf16 autocast, fused AdamW (β 0.9/0.95, ε 1e-8, weight decay 0), global grad-norm clip 1.0. LR: linear warmup over 100 steps, then cosine to 0.1 × peak at 50M tokens. Micro-batch 1 × 4,096 (the 4,096 tokens per micro-batch of E03's fastest fine-tune config, 2048 × 2), 8 micro-batches per step (32,768 tokens, about 2.4k targets), no activation checkpointing, `flex_attention`. Seed 0.
- **Configs:** [`configs/train_e05_lr1e-5.toml`](../../configs/train_e05_lr1e-5.toml), [`_lr2e-5`](../../configs/train_e05_lr2e-5.toml), [`_lr5e-5`](../../configs/train_e05_lr5e-5.toml); only `lr`, `name` and `out_dir` differ. Driver [`src/tercel/train/e05.sh`](../../src/tercel/train/e05.sh).
- **Exports:** at 50M tokens, bf16 HF safetensors (tied head omitted, as in the base checkpoint) written twice and required to hash identically (D025); bf16 GGUF with the pinned upstream converter (`6a72ead8`, `configs/llama.env`), converted twice (identical sha256) and checked bitwise against the HF tensors ([`tercel.train.gguf`](../../src/tercel/train/gguf.py)).
- **Metrics:**
  1. **Primary:** SAFIM fast subset (`configs/fast_eval_safim.json`, 1,060 ids), `infill` mode, average of block, control and api, as a paired difference against stock 0.5B bf16 on the same items (`runs/safim/qwen2.5-coder-0.5b-bf16/`), with paired SE (D031). E01 harness and flags: CUDA `6a72ead8`, 4 one-slot servers, `-c 16384 --cache-ram 0` (D027, D029), greedy.
  2. Validation CE on all 2,471 rows of `data/shards/val`, all targets and split into FIM and L2R targets; measured at step 0 (stock) and at 50M.
  3. Own-repo-v2 (all 800 items = the fast subset), EM strict in `editor` mode (also `argmax`), paired against stock bf16.
- **Decision rule:** the best learning rate by fast SAFIM average. If the top two are within about 2 points (the fast subset's resolution, D031), the tie-breaks are, in order, FIM validation CE and own-repo EM (editor), and the page says so.
- **Budget:** about 3 × 1 h of training (15.2k tok/s measured in the probe) plus about 15 min of conversion and evals per run, GPU-exclusive.

**Throughput probe (setup, not a result).** 2026-12-23 05:5x EST, 15 steps each on the teacher shards, stock model, lr 2e-5, host shared with a CPU llama-server (Evals2's E15 runs): `sdpa`, micro-batch 1 × 4,096, 10,820 tok/s, 17.9 GiB reserved; `flex_attention`, same, **15,173 tok/s, 17.1 GiB**; `sdpa` with micro-batch 2 × 4,096: out of memory. The packed-sequence reset was checked on the real model for both implementations: the hidden states of the second example of a validation row match the example run alone to bf16 noise (mean |Δ| 0.057 for both), against 0.49 without the reset.

## Environment

| Field | Value |
| --- | --- |
| Date started | 2026-12-23: lr 1e-5 05:52, 2e-5 07:01, 5e-5 08:08, 5e-6 09:15; last eval 10:21 EST |
| Git commit | `b3641ae` plus uncommitted `src/tercel/train/`, `configs/train_*`, `tests/test_train.py` |
| Machine | 3090 workstation (48 GB RAM after D023), host shared with other agents' CPU jobs |
| GPU, driver, CUDA | RTX 3090 24 GB, 570.195.03, torch CUDA 12.6 |
| torch / transformers | 2.14.1+cu126 / 5.27.1 |
| llama.cpp commit | `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (converter and CUDA server) |
| Command | `nohup bash src/tercel/train/e05.sh >> runs/teacher/e05/driver.log 2>&1 &` |
| Run dir | `runs/teacher/e05-lr{5e-6,1e-5,2e-5,5e-5}/` (train.jsonl, val.jsonl, exports/, gguf/, state/), `runs/teacher/e05/` (progress, compare), `runs/safim/teacher-e05-lr*/`, `runs/ownrepo/teacher-e05-lr*-full/` |

## Results

All four arms 2026-12-23, 1,526 steps / 50,003,968 tokens each, `status: done`. Training took 54–59 min per arm at a median 15.6–16.1k tok/s (17.8 GB GPU, host load ~17); validation 203–233 s; fast SAFIM + own-repo 6–7 min. Tables: `uv run python -m tercel.train.report runs/teacher/e05-lr{5e-6,1e-5,2e-5,5e-5} --compare runs/teacher/e05/compare-teacher-e05-lr*.json`.

**Validation CE** (all 2,471 val rows; 683,633 targets: 203,488 FIM, 480,145 L2R; stock → 50M tokens) and training:

| lr | val CE all | val CE FIM | val CE L2R (forgetting signal) | train CE, last 50 steps | grad norm (median, last 50) | tok/s (median) |
| --- | --- | --- | --- | --- | --- | --- |
| 5e-6 | 0.9431 → **0.8904** | 0.9239 → **0.7777** | 0.9512 → **0.9382** | 0.9051 | 8.67 | 16,093 |
| 1e-5 | 0.9431 → 0.9068 | 0.9239 → 0.7919 | 0.9512 → 0.9555 | 0.9203 | 8.66 | 15,622 |
| 2e-5 | 0.9431 → 0.9466 | 0.9239 → 0.8276 | 0.9512 → 0.9970 | 0.9606 | 7.82 | 16,077 |
| 5e-5 | 0.9431 → 1.0847 | 0.9239 → 0.9592 | 0.9512 → 1.1379 | 1.0933 | 7.67 | 16,107 |

**Fast SAFIM (`infill`, 1,060 ids) and own-repo-v2, paired against stock 0.5B bf16 on the same items** (Δ in points, 95% CI = Δ ± 1.96 paired SE, no finite-population correction; `runs/teacher/e05/compare-teacher-e05-lr*.md`):

| lr | block (300) | control (300) | api (310) | **avg(b,c,a)** | block_v2 (150) | own-repo EM strict, editor (800) |
| --- | --- | --- | --- | --- | --- | --- |
| stock bf16 | 26.67 | 40.00 | 51.94 | **39.53** | 40.67 | 27.50 |
| 5e-6 | 29.67 (+3.00) | 42.33 (+2.33) | 56.77 (+4.84) | **42.92, +3.39 [+1.41, +5.37]** | 40.00 (−0.67) | 31.25, +3.75 [+1.52, +5.98] |
| 1e-5 | 28.33 (+1.67) | 42.33 (+2.33) | 54.84 (+2.90) | **41.84, +2.30 [+0.25, +4.36]** | 36.00 (−4.67) | 30.88, +3.38 [+1.00, +5.75] |
| 2e-5 | 26.67 (+0.00) | 41.67 (+1.67) | 52.26 (+0.32) | **40.20, +0.66 [−1.72, +3.05]** | 34.67 (−6.00 [−11.6, −0.4]) | 29.62, +2.12 [−0.36, +4.61] |
| 5e-5 | 25.00 (−1.67) | 39.67 (−0.33) | 42.58 (−9.35) | **35.75, −3.78 [−6.55, −1.02]** | 27.33 (−13.33 [−20.2, −6.5]) | 23.88, −3.62 [−6.35, −0.90] |

Own-repo `argmax` EM: 33.88 / 32.75 / 31.50 / 26.12 for 5e-6 / 1e-5 / 2e-5 / 5e-5 (stock 27.62). Suppression (`editor`): 4.50 / 4.62 / 5.12 / 6.00% (stock 3.38%; 5e-5 +2.62 [+0.78, +4.47]). Suppression rises with every fine-tune (+1.1 to +2.6 points), the one own-repo metric where all arms are worse than stock.

**Top two, head to head** (5e-6 − 1e-5, same items; `runs/teacher/e05/compare-5e-6-vs-1e-5.json`): SAFIM avg **+1.09 [−0.13, +2.31]** (block +1.33, control 0.00, api +1.94, block_v2 +4.00), own-repo EM editor +0.38 [−0.99, +1.74]. Under 2 points, so the tie-breaks apply: FIM val CE 0.7777 vs 0.7919 (5e-6 lower), then own-repo EM 31.25 vs 30.88 (5e-6 higher). **5e-6 wins on the primary metric and on both tie-breaks.**

**Artifacts** (each export written twice, identical; each GGUF converted twice, identical, 290/290 tensors bitwise equal to the HF export):

| lr | export `model.safetensors` sha256 | bf16 GGUF sha256 |
| --- | --- | --- |
| 5e-6 | `f445cf4484170006ae827b6aff6ffab5079a771d75a9b0aa25d0fd285fa8bc91` | `f4cd47bb8f7a1aba0d92e42ec840bb0e7ec529c6bfffae3729fe46498044dc8b` |
| 1e-5 | `f2c8cddd7369e56a3b9de0a75c83b24775ed3098c2694b72ceadf7c1ff8e6aed` | `da1fb38d6a3da5071cfee6325249cff57ed97c2a0000f984d828679389fea86f` |
| 2e-5 | `fe74c9d3f9e916e1a0dc66dcaa94db1df1f17af5e51d9824050872ed70048cd4` | `eb0186729b44b95dff47eaeac41ab9bc798444ba9c4828dda1951e8117e3bd29` |
| 5e-5 | `655a0277340e1187e78abc9397f409625e43dcc25ad44dd3bfd13c62daa23c88` | `982fb3964d06bc59b2578e6a7a18f2c537f8a1f79f9aef690c1f0960a603feda` |

## Deviations from protocol

- **Fourth arm, lr 5e-6 (added 2026-12-23 ~08:15 EST, before it ran; Main's decision).** Reason: optimum at the sweep edge. After two arms, 1e-5 was best (fast SAFIM +2.30 against stock) and 2e-5 was worse on fast SAFIM and on both validation CEs, with L2R CE rising (0.951 → 0.997). Protocol identical to the other arms: [`configs/train_e05_lr5e-6.toml`](../../configs/train_e05_lr5e-6.toml) differs from the 1e-5 file only in `lr`, `name` and `out_dir`; same data order, schedule, exports and evals; run by the same driver (`LRS=5e-6`) after the 5e-5 arm. The decision rule is unchanged and covers all four arms: best fast SAFIM average; if 5e-6 and 1e-5 (or any top two) are within the fast subset's resolution (CIs overlapping, about 2 points), the tie-breaks decide in order, FIM validation CE then own-repo EM (editor). L2R validation CE is reported for every arm as the forgetting signal.

## Takeaways

- **Lower is better across the whole range.** Every metric is monotone in the learning rate: 5e-6 > 1e-5 > 2e-5 > 5e-5 on fast SAFIM, FIM val CE, L2R val CE and own-repo EM. At 5e-5 the model gets worse than stock everywhere (api −9.4, block_v2 −13.3).
- **Forgetting shows first in L2R CE.** Only 5e-6 lowers L2R val CE (0.951 → 0.938); 1e-5 is flat (+0.004), 2e-5 and 5e-5 raise it (+0.046, +0.187). block_v2 tracks it (−0.7, −4.7, −6.0, −13.3 points). L2R CE is the cheapest early warning for E06.
- **The pre-registered hypothesis held only partly:** all arms lower FIM val CE except 5e-5, which raises it; at least one arm beats stock on fast SAFIM (5e-6 and 1e-5 with CIs above 0); 5e-5 drifts most.
- **The optimum may still be below 5e-6.** The best arm is again at the edge of the (extended) sweep. 5e-6 − 1e-5 is +1.09 points, within the fast subset's resolution, so the trend is suggestive, not settled. E06 runs at 5e-6, as the decision rule says. Because a 500M-token run takes 10× more steps, the slower rate there is not obviously too low; E06's 100M-token fast evals and L2R CE will show whether it still moves.
- **Throughput:** 15.6–16.1k tok/s median with `flex_attention` and the per-example attention reset, 1.5× E03's fine-tune rate (10,246 tok/s with SDPA and no reset): 1.36–1.39B tokens/day, against D025's 885M.
- Train CE barely moves within any arm (about 70% of targets are L2R tokens, which the fine-tune doesn't improve); judge runs by validation CE split by target type, not by the pooled train CE.
