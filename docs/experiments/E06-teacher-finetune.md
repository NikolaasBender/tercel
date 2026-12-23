# E06: Teacher full fine-tune (500M tokens) against stock 0.5B

- **Status:** running (launched 2026-12-23 10:21 EST at lr 5e-6, E05's pick)
- **Phase:** 2 ([plan](../plan.md#phase-2-teacher-about-1-day))
- **Paper:** [C08](../../paper/claims.md#c08) ("an AST-FIM bf16 fine-tune makes a better teacher than stock Qwen2.5-Coder-0.5B on SAFIM")

## Question

Does a 500M-token bf16 fine-tune of Qwen2.5-Coder-0.5B on the AST-FIM teacher split beat the stock model on SAFIM? If yes, `teacher-0.5b-sft` is the Phase 4 teacher; if not, the stock model is (plan Phase 2).

## Protocol (fixed 2026-12-23, before the run; the learning rate comes from E05's pre-registered rule)

- **Hypothesis (C08):** the fine-tuned teacher scores higher than stock 0.5B bf16 on the SAFIM `infill` average of block, control and api (full set, paired on the same items).
- **Model:** `Qwen/Qwen2.5-Coder-0.5B` @ `8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301`, all parameters trained.
- **Data:** `data/shards/teacher` (manifest `34a9c0ee…`), the seed-0 row permutation of E05, 15,259 steps × 8 rows = 122,072 of 124,745 rows (500,006,912 row tokens; no row repeats). Validation: all 2,471 rows of `data/shards/val`.
- **Training:** identical to E05 (objective, attention reset, optimizer, warmup 100 steps, cosine to 0.1 × peak, clip 1.0, micro-batch 1 × 4,096 × 8, `flex_attention`, seed 0) except `total_tokens = 500M` and the peak learning rate chosen by E05: **5e-6** (E05, 10:21 EST). Config [`configs/train_e06.toml`](../../configs/train_e06.toml) (= `train_e05_lr5e-6.toml` with total_tokens, name and out_dir changed); driver [`src/tercel/train/e06.sh`](../../src/tercel/train/e06.sh). Training runs in 100M-token segments; between them the GPU lock is released for the fast eval, and the trainer resumes exactly (bit-identical in the unit test of a segmented run).
- **Checkpoints:** every 50M tokens: validation CE (all / FIM / L2R targets), resumable state, bf16 HF export written twice with identical hashes (D025).
- **During training:** at 100, 200, 300, 400 and 500M tokens, bf16 GGUF (pinned upstream converter `6a72ead8`, two identical conversions, bitwise equal to the HF tensors) and the SAFIM fast subset (1,060 ids, `infill`), paired against stock bf16 on the same items. These are monitoring numbers; they decide nothing.
- **At 500M (decides):** bf16 GGUF on the E01 harness and flags (CUDA `6a72ead8`, 4 one-slot servers, `-c 16384 --cache-ram 0`, greedy; D027, D029):
  - SAFIM, all items of block, control, api and block_v2, `infill` and `standard`;
  - Real-FIM-Eval, the E01 baseline sample (1,000 add + 1,000 edit), mean char-level perplexity;
  - own-repo-v2 (800 items), EM strict, `editor` and `argmax`;
  - abstain-v2 (800 items), unwanted-suggestion rate, `editor` and `argmax`.
  All paired against stock 0.5B bf16 on the same items (`tercel.train.compare`; 95% CI = Δ ± 1.96 paired SE).
- **Decision rule (keep or reject):** **keep** `teacher-0.5b-sft` if the paired Δ of the SAFIM `infill` three-split average against stock bf16 is > 0 with its 95% CI above 0. If Δ > 0 but the CI includes 0, keep only if `standard`-mode Δ is also > 0 and own-repo EM (editor) is not lower with a CI excluding 0; otherwise **reject** and use stock 0.5B as the Phase 4 teacher. C08 is supported by a keep with the CI above 0, refuted by Δ ≤ 0, and inconclusive otherwise.
- **Artifact:** `checkpoints/teacher-0.5b-sft/`: the 500M HF export (bf16 safetensors, config, tokenizer), the bf16 GGUF, the training config, `SHA256SUMS` (checked with `sha256sum -c`). Saved whatever the decision, so a rejection stays reproducible.
- **Budget:** about 9.5 h of training at E05's measured rate (15.2k tok/s in the probe; to be confirmed from E05), plus about 5 × 15 min of fast evals and about 3–4 h of final evals. GPU-exclusive.

## Environment

Fill in when the run starts.

| Field | Value |
| --- | --- |
| Date started | 2026-12-23 10:21:36 EST |
| Git commit | `780778d` plus uncommitted `src/tercel/train/`, `configs/train_*`, `tests/test_train.py` (other agents commit to the tree meanwhile; each run records `git rev-parse` in `runs/teacher/e06/segments.jsonl`) |
| Machine | 3090 workstation (48 GB RAM after D023) |
| GPU, driver, CUDA | RTX 3090 24 GB, 570.195.03, torch CUDA 12.6 |
| torch / transformers | 2.14.1+cu126 / 5.27.1 |
| llama.cpp commit | `6a72ead8115d17ffe8d37bd32d49cd1135548f96` |
| Command | `setsid nohup bash src/tercel/train/e06.sh >> runs/teacher/e06-evals/driver.log 2>&1 < /dev/null &` |
| Run dir | `runs/teacher/e06/`, `runs/teacher/e06-evals/`, `runs/{safim,ownrepo,abstain,realfim}/teacher-e06-*` |

## Results

Pending.

## Deviations from protocol

None yet.

## Takeaways

Pending.
