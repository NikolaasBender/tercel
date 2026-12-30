# E06: Teacher full fine-tune (500M tokens) against stock 0.5B

- **Status:** done: not kept (D039, D040). E06 at 500M forgets relative to E05 at 50M (C19); the teacher is E05's 5e-6 run. See the [index](experiments-index.md) and the results below.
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

### Deviation: teacher selection widened (D039)

Written 2026-12-23 ~14:20 EST, while E06 was training its 300M segment and **before any final eval had run** (only the 100M and 200M fast-subset monitoring numbers existed).

- **Why:** E06's validation CE got worse after 50M tokens: FIM 0.7940 (50M) → 0.7980 (100M) → 0.8010 (150M) → 0.8038 (200M), and L2R 0.9535 → 0.9642 → 0.9720 → 0.9765, against stock 0.9239 / 0.9512. Fast SAFIM was +0.75 [−1.46, +2.96] at 100M and +1.33 [−1.03, +3.70] at 200M. E05's 50M-token arm at the same peak rate (5e-6, a full cosine schedule within 50M) beats every E06 checkpoint so far: val CE 0.7777 / 0.9382 and fast SAFIM +3.39 [+1.41, +5.37].
- **Change ([D039](../decisions.md)):** E06 still runs to 500M as planned, with all its final evals. The teacher is then chosen from **three candidates**: stock 0.5B bf16, `e05-lr5e-6` (final, 50M tokens; export sha `f445cf44…`, GGUF `f4cd47bb…`) and E06 final (500M). This replaces the single keep/reject rule above.
  1. **Same evals for every candidate:** full SAFIM (block, control, api, block_v2) in `infill` and `standard`, Real-FIM baseline sample, own-repo-v2 and abstain-v2. Each runs as a bf16 GGUF on the E01 harness and flags, paired on the same items. Stock's numbers come from E01. `e05-lr5e-6` runs after E06's final evals, by [`src/tercel/train/e05_full.sh`](../../src/tercel/train/e05_full.sh).
  2. **Primary:** SAFIM `infill` avg(b,c,a). The best candidate wins if it beats the runner-up by ≥ 2 points, or by a paired 95% CI that excludes 0.
  3. **Otherwise:** among the candidates that beat stock (by the same rule), pick by own-repo EM strict (`editor`), then by Real-FIM add mean char-level perplexity (lower is better). If none beats stock, keep stock (C08 refuted).
  4. **Stock check:** a fine-tuned candidate is kept only if it beats stock on the primary metric by the same rule (≥ 2 points, or a paired CI excluding 0).
  5. **Implementation:** [`tercel.train.select`](../../src/tercel/train/select.py) applies this rule mechanically and writes `runs/teacher/selection/selection.{json,md}`.
  6. **Artifacts:** the winner is saved as `checkpoints/teacher-0.5b-sft` (HF + GGUF + `SHA256SUMS`, `sha256sum -c`). If E06's driver already saved E06 there and E06 doesn't win, its copy moves to `runs/teacher/e06-final/` and is re-verified.

## Takeaways

Results were recorded in [D039](../decisions.md), [D040](../decisions.md), [C19](../../paper/claims.md#c19) and the [results log](../results-log.md) (2026-12-23, "E06 / teacher selection"), not on this page. Full SAFIM infill avg(b,c,a): stock 40.69, E05-5e-6 42.64, E06@500M 41.30 (+0.62 [−0.69, +1.93] vs stock; −1.33 [−2.51, −0.16] vs E05). Own-repo EM: 27.50 / 31.25 / 32.62.
