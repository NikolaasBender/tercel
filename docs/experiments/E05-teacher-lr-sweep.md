# E05: Teacher learning-rate sweep (1e-5, 2e-5, 5e-5 on 50M tokens each)

- **Status:** running (started 2026-12-23)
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
| Date started | 2026-12-23 |
| Git commit | `b3641ae` plus uncommitted `src/tercel/train/`, `configs/train_*`, `tests/test_train.py` |
| Machine | 3090 workstation (48 GB RAM after D023), host shared with other agents' CPU jobs |
| GPU, driver, CUDA | RTX 3090 24 GB, 570.195.03, torch CUDA 12.6 |
| torch / transformers | 2.14.1+cu126 / 5.27.1 |
| llama.cpp commit | `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (converter and CUDA server) |
| Command | `nohup bash src/tercel/train/e05.sh >> runs/teacher/e05/driver.log 2>&1 &` |
| Run dir | `runs/teacher/e05-lr{1e-5,2e-5,5e-5}/` (train.jsonl, val.jsonl, exports/, gguf/), `runs/teacher/e05/` (progress, compare), `runs/safim/teacher-e05-lr*/`, `runs/ownrepo/teacher-e05-lr*-full/` |

## Results

Pending.

## Deviations from protocol

None yet.

## Takeaways

Pending.
