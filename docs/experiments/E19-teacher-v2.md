# E19: teacher-v2 (E05 recipe on the rebalanced v2 teacher shards)

- **Status:** done: rejected (D047). CLOSED-EOL useful is unchanged at 4.2%; llama.cpp's infill sampler rule (`3·p_eog·n > p_txt`) explains why. The teacher stays v1.
- **Phase:** 2 (re-run for Phase 4's data rebalance; [D043](../decisions.md), [D044](../decisions.md))
- **Paper:** teacher recipe; C20 scope (end-of-line silence) via [E18](E18-abstain-artifact-check.md)

## Question

Does training the teacher on the rebalanced v2 data (non-abstain rows at abstain-shaped cursors, plus trailing-whitespace variants; D043) recover useful suggestions at just-finished line ends while keeping silence on finished code and SAFIM quality? The answer decides which teacher E10 distills from.

## Protocol (fixed 2026-12-24 ~18:12 EST, before the v2 shards exist)

- **Hypothesis:** v2 keeps fast SAFIM within noise of v1. On E18's CLOSED-EOL session states its useful rate rises well above v1's 4.2% (towards stock's 41.7%), and its DONE silence stays ≥ 90% (v1 100%).
- **Model and recipe:** identical to E05's 5e-6 arm (teacher-v1 = `teacher-e05-lr5e-6` = `checkpoints/teacher-0.5b-sft`). Stock `Qwen/Qwen2.5-Coder-0.5B` @ `8123ea2e…`, lr 5e-6, warmup 100 steps, cosine to 0.1×, 50M tokens (1,526 steps × 8 rows × 4,096), fp32 master, bf16 autocast, `flex_attention`, per-example attention reset, seed 0. Config [`configs/train_teacher_v2.toml`](../../configs/train_teacher_v2.toml) differs from `train_e05_lr5e-6.toml` only in `train_split = "data/shards/teacher-v2"`, `name` and `out_dir`. Same validation split (`data/shards/val`, v1).
- **Data:** `data/shards/teacher-v2` (Data2; manifest `data/shards/manifest-v2.json`, sha recorded at start). The trainer sha256-verifies every shard on load. Row order is the seed-0 permutation of the v2 split's rows, so it is not the same rows as v1.
- **Driver:** [`src/tercel/train/teacher_v2.sh`](../../src/tercel/train/teacher_v2.sh): train (GPU lock, 14G scope) → export written twice → bf16 GGUF converted twice and checked bitwise → GPU evals → E18 CPU evals → verdict.
- **Evals, all paired against teacher-v1 on the same items:**
  - SAFIM fast subset (1,060 ids, `infill`), own-repo-v2 (`editor` and `argmax`) and abstain-v2, on the E01 harness and flags (4 one-slot CUDA servers, `-c 16384 --cache-ram 0`);
  - E18 core set on CPU servers pinned to cores 8–15 (`tercel.eval.e18 run --name teacher_v2 --sets C,a5_boundary,a5_enter,sessions`): contrast set C, the Real-FIM boundary sets a5/a5_enter, and the 1,200 session states with groups CLOSED-EOL and DONE. The cursor-only Hard split is reported through E18's analysis once Distill's multi-model pairing lands; it is not part of the keep rule.
- **Keep rule (D044),** applied by [`tercel.train.teacher_v2_verdict`](../../src/tercel/train/teacher_v2_verdict.py); v2 is kept only if all three hold:
  1. **SAFIM not worse by the D039 rule.** v1 must not beat v2 on fast SAFIM infill avg(b,c,a), that is, NOT (Δ(v2 − v1) ≤ −2 points, or a paired 95% CI entirely below 0).
  2. **CLOSED-EOL useful improves.** Δ(v2 − v1) > 0 with a session-bootstrap 95% CI that excludes 0 (E18's bootstrap, 10,000 resamples of sessions).
  3. **DONE silence holds.** v2's silence on DONE states is ≥ 90%.

  The verdict goes to `runs/teacher/v2/verdict.md` either way. If kept, the model is saved as `checkpoints/teacher-0.5b-sft-v2` (HF + GGUF + `SHA256SUMS`, `sha256sum -c`) and E10 distills from it. If rejected, E10 distills from teacher-v1 on the v2 shards (D044).
- **Self-check of the verdict code:** its session table reproduces E18's teacher − stock numbers exactly: CLOSED-EOL useful 4.17 vs 41.67, −37.5 [−54.17, −20.0]; DONE silence 100 vs 55.56.
- **Budget:** about 1 h of training (E05 rate), about 15 min of GPU evals, and about 2.5 h of CPU for the E18 core set (E18 timing: sessions 57 min, a5_enter 18 min).

## Environment

Filled in when the run starts.

## Results

Pending.

## Deviations from protocol

None yet.

## Takeaways

Results were recorded in [D047](../decisions.md) and the 2026-12-26 journal, not on this page: see the status line above.
