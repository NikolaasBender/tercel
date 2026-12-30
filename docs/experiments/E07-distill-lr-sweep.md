# E07: Distillation learning-rate sweep at the last layer (1e-4, 3e-4, 1e-3 on 50M tokens each)

- **Status:** done: lr **1e-4** (D042). FIM val CE at 50M: 5e-5 4.549, 1e-4 4.544, 3e-4 4.807, 1e-3 5.424. Every arm is about 0 on fast SAFIM. Protocol fixed 2026-12-23 (Distill) before any training.
- **Phase:** 4 ([plan](../plan.md#phase-4-distillation-week-23))
- **Paper:** distillation recipe (the plan's "publish the sweep configs and logs"); feeds Gate 1 through the full run, and [C14](../../paper/claims.md#c14) through the per-arm parity screen

## Question

Which peak learning rate gives the best ternary student after 50M tokens of BitDistill distillation (CE + LD + AD at the last layer) from the E06 teacher, judged by the SAFIM fast subset? The winner is the learning rate of the layer sweep (E08) and of the full 0.5–1B-token run.

## Protocol (fixed 2026-12-23, before any E07 run)

- **Hypothesis / expected result** (expectations, not measurements; BitDistill publishes no learning rate):
  - E16 (stock teacher, constant LR, all-token objective): at 1e-5 the student barely leaves its surgery state, while 1e-4 cured the surgery chaos within 27 steps and flipped 2.2–2.5 % of codes per 100 steps ([E16](E16-parity-noise-floor.md), [D035](../decisions.md#d035-parity-procedure-for-later-checks-the-floor-comes-from-the-same-export-and-only-the-relative-bound-gates)). With warmup and cosine decay the mean LR of an arm is about 0.55 × its peak, so the plan's 5e-5 arm would sit in the regime E16 found too slow.
  - Expected: all arms bring the student's validation CE far below its step-0 value (≈ 16 nats on the dry-run rows); 1e-4 or 3e-4 is best on fast SAFIM; 1e-3 is the most likely to degrade (higher L2R CE, lower SAFIM) or diverge; the flip rate rises with LR and falls with the cosine decay.
  - Gate 1 (student within ~2 SAFIM points of the teacher) is **not** judged here: it is judged after the full run.
- **Models:**
  - Teacher: `checkpoints/teacher-0.5b-sft` (E06's final export, bf16, frozen; its `SHA256SUMS` must verify, and the trainer records the sha256 of its `model.safetensors` and refuses to resume if it changes).
  - Student: the same checkpoint loaded in fp32, then `tercel.student.surgery` ([student.md](../student.md)): BitLinear on q/k/v/o/gate/up/down (per-tensor absmean ternary weights, per-token absmax int8 activations, straight-through estimator), SubLN (weight 1) before `o_proj` and `down_proj` in all 24 layers; tied embedding/LM head, norms and q/k/v biases in full precision.
  - If E06's teacher is not kept, the arms run from stock `Qwen/Qwen2.5-Coder-0.5B` @ `8123ea2e` instead: the configs' `teacher` line changes (committed), the paired reference becomes stock bf16, and the page records it as a deviation.
- **Data:** `data/shards/distill` (128 shards, 248,462 rows × 4,096 tokens; manifest `data/shards/manifest.json` sha256 `34a9c0ee6d87f8abd0bd9239328682a784a99947e2d7214278a4661e208c2e5c`; [data.md](../data.md)), every shard sha256-verified on load. All arms see the same rows in the same order: the first 12,208 rows of the seed-0 permutation (3,052 steps × 4 rows = 50,003,968 row tokens, padding included).
- **Objective** ([`tercel.train.distill`](../../src/tercel/train/distill.py); formulas in [student.md](../student.md#distillation-loss)): L = CE + λ·LD + γ·AD with the plan's λ = 1, γ = 1e3, τ = 5.
  - CE and LD (KL(teacher‖student) at τ, no τ² factor) on the LOSS-flagged targets, as in the teacher trainer ([D037](../decisions.md#d037-teacher-lr-5e-6-e05-track-l2r-ce-as-the-forgetting-signal-fine-tune-budget-136b-tokensday)): FIM middle + end token, every token of L2R examples except the first; pooled over the step's micro-batches. Both LM heads run only on those positions (fused chunked CE+KL, chunk 1,024).
  - AD: Q/K/V relation KL (BitDistill Algorithm 1: L2-normalized rows, T = 1, natural heads 14/2/2) at the **last layer (23)**, over a 1,024-token window centred on a FIM middle target drawn by a generator seeded with (0, step, micro-batch) and clipped to the row; mean over micro-batches.
  - Per-example attention reset for both models (positions restart at every DOC_START, `attention_mask=None`, `use_cache=False`, `flex_attention`).
  - The all-tokens objective (E09) and the layer sweep (E08) are separate experiments.
- **Training:** fp32 latents, bf16 autocast, frozen bf16 teacher, fused AdamW (β 0.9/0.95, ε 1e-8, weight decay 0), global grad-norm clip 1.0. LR: linear warmup over 100 steps, then cosine to 0.1 × peak at 50M tokens. Micro-batch 1 × 4,096, 4 micro-batches per step (16,384 tokens per step, as E03's `d2048_mb8` and E16), activation checkpointing on every layer (E16's setting). Seed 0.
- **Arms** (proposed decision, see Deviations): peak lr **1e-4, 3e-4, 1e-3**, in that order.
  - **Edge rule:** if the best arm is an edge of the grid (1e-4 or 1e-3) and the decision below picks it, one more arm half a decade further out (5e-5 or 3e-3; configs already committed) runs under this identical protocol before E08, and the decision is re-taken over all arms.
- **Configs:** [`configs/train_e07_lr1e-4.toml`](../../configs/train_e07_lr1e-4.toml), [`_lr3e-4`](../../configs/train_e07_lr3e-4.toml), [`_lr1e-3`](../../configs/train_e07_lr1e-3.toml) (edge arms [`_lr5e-5`](../../configs/train_e07_lr5e-5.toml), [`_lr3e-3`](../../configs/train_e07_lr3e-3.toml)); only `lr`, `name` and `out_dir` differ. Driver [`src/tercel/train/e07.sh`](../../src/tercel/train/e07.sh).
- **Exports** at 25M and 50M tokens: ternary-v1 (codes from the fp32 latents, no bf16 cast), written twice from the same in-memory student and required to hash identically (D025); then the deployment GGUF with the fork converter (`scripts/llama.sh --tree tercel convert … --outtype tq2_0`: TQ2_0 for `ffn_down`, Q2_0 elsewhere, F32 per-tensor scales, Q8_0 tied embedding, D013), converted twice (identical sha256) and checked tensor by tensor against the export ([`tercel.train.distill_gguf`](../../src/tercel/train/distill_gguf.py): codes exact, F32 tensors bitwise, Q8_0 embedding byte-identical to gguf-py's quantization of the export).
- **Logged:** per step CE, LD, AD, total loss, grad norm (before clipping), LR, tok/s; flip rate (share of the 357,826,560 ternary codes changed) every 100 steps; validation CE at 0, 25M and 50M tokens.
- **Metrics** (all on the 50M export):
  1. **Primary:** SAFIM fast subset (`configs/fast_eval_safim.json`, 1,060 ids), `infill` mode, average of block, control and api, as a paired difference against the teacher (`teacher-e06-500M`, same items) with paired SE (D031). The student GGUF is served by the fork's CPU build (`scripts/llama.sh --tree tercel --backend cpu llama-server`), one server, one slot, `-c 16384 --cache-ram 0`, E01 flags, greedy (D015, D027, D029). Arms are ranked by their average on the same items; the top two are also paired directly (`tercel.train.compare --a <arm> --b <arm>`).
  2. Validation CE of the student on all 2,471 rows of `data/shards/val`, all targets and split into FIM and L2R (D037).
  3. Own-repo-v2, all 800 items, EM strict in `editor` mode (argmax is skipped to halve CPU time, as in E15), paired against the teacher; suppression reported.
  4. **Parity screen** (D035): the 50M export's PyTorch fp32-vs-fp64 floor (`scripts/parity_noise_floor.py --modes per-token`) and llama.cpp vs PyTorch fp32 on the same GGUF (`scripts/parity.py --config configs/parity_e07.json`), first 20 parity prompts; reported as mean-KL ratio to the floor (≤ 3× passes the screen).
  5. Secondary: everything above paired against stock bf16 as well, and the D031 student bars for context (fast-subset estimates only).
- **Decision rule:** the best learning rate by fast SAFIM average. If the top two are within about 2 points (the fast subset's resolution, D031), the tie-breaks are, in order, FIM validation CE (lower) and own-repo EM (editor), and the page says so. An arm whose loss goes non-finite has failed (the trainer stops it; the next arm starts). The parity screen does not change the choice: a ratio above 3× is reported and sent to the fork (D034), since parity gates only E12/Phase 6.
- **Budget (estimates):** E03/E16 measured 5,366–5,889 tok/s for distillation at 16,384 tokens per step (D025, D035), so one 50M-token arm takes about 2.4–2.6 h of training, plus three validations (~10 min each, estimate) and two export + GGUF checkpoints (~2 min each, estimate): **about 2.8 h of exclusive GPU per arm, 8.4 h for three**. CPU evals of an arm run while the next arm trains, one arm at a time; from the timing probe below, about 3–3.5 h per arm on the per-row build (SAFIM ~1 h, own-repo ~2 h, parity screen ~15 min), so the evals, not the GPU, set the end: about 3.5 h after the last arm's training ends.

**CPU eval timing probe (setup, not a result; 2026-12-23 ~11:00 EST, host load 22–25 with E06 training and E15's CPU own-repo run).** The E16 `t3600` student GGUF (`checkpoints/gguf/e16-t3600-student-tq2_0.gguf`) on the fork's `build-cpu` (`b13565-10a613c56`, per-row int8 path, default threads): 40 fast-subset SAFIM items (10 per split) in 136 s including server start (~3.1 s per item; e.g. 0.84 s of prompt processing for a 367-token prompt); 30 own-repo-v2 items, `editor`, 16 threads, in 255 s (~8 s per item, prompts ~4.1k tokens, almost all prompt processing). This student often produced nothing: own-repo 30/30 empty (end of text as the first token), SAFIM 20/40 empty completions; so a trained student's generation time is under-represented. With the int8 GEMM build (patch 0007, D036; bit-identical outputs on the student in E17) prompt processing is 2.8–3.9× faster on the laptop, which would roughly halve the per-arm eval time [INFERENCE].

**Dry run (setup, not a result; 2026-12-23 11:22–11:44 EST, CPU only, git `e24625c` + uncommitted Distill changes).** [`configs/train_e07_dryrun_cpu.toml`](../../configs/train_e07_dryrun_cpu.toml): the real 0.5B student (surgery on stock `8123ea2e`) and stock bf16 teacher, `sdpa` (FlexAttention has no CPU backward in torch 2.14), 2 optimizer steps of 2 × 256-token rows repacked from the first distill/val shards, memory-capped scope (16G; peak RSS ~12 GB). Every piece ran end to end: val at step 0 (CE 15.98: FIM 15.52, L2R 16.40, 2 val examples), step 1 (CE 16.01, LD 0.429, AD 0.030, grad norm 712, flip rate 0.41 %), step 2 (CE 20.05, LD 0.718, AD 0.043, grad norm 1,165, flip rate 0.26 %), val, state (5.9 GB), ternary-v1 export written twice with identical hashes (`914fe8bb…`), GGUF converted twice with identical hashes (`6c72c750…`, 249.6 MB) and 506/506 tensors matching the export, in 64 s for the whole checkpoint. The fork's `build-cpu` loads and runs the GGUF (`llama-completion`); the export reloaded with `load_ternary_v1` gives logits bitwise equal to the saved fp32 state's student. CPU bf16 matmuls made each step take 11–12 min; this says nothing about GPU speed. Grad norms of ~10³ mean the clip at 1.0 acts on every step, as it did for the teacher (median 7.7–8.7, E05).

## Environment

Fill in when the run starts.

| Field | Value |
| --- | --- |
| Date started | |
| Git commit | |
| Machine | 3090 workstation (48 GB RAM after D023) |
| GPU, driver, CUDA | |
| torch / transformers | |
| llama.cpp commit | fork `third_party/llama.cpp-tercel` (converter and `build-cpu`; recorded per GGUF and in each eval's `meta.json`) |
| Command | `mkdir -p runs/e07 && nohup bash src/tercel/train/e07.sh >> runs/e07/driver.log 2>&1 &` |
| Run dir | `runs/e07/lr{1e-4,3e-4,1e-3}/` (train.jsonl, val.jsonl, exports/, gguf/, state/), `runs/e07/evals/` (progress, compare, report), `runs/safim/student-e07-lr*/`, `runs/ownrepo/student-e07-lr*-full/`, `runs/parity/*e07-lr*` |

## Results

Not run yet. Tables: `uv run python -m tercel.train.distill_report runs/e07/lr*/ --parity e07 --compare runs/e07/evals/compare-*.json --curve`.

## Deviations from protocol

- **Arms differ from the plan's grid (decided before any run, proposed to Main).** The plan lists 5e-5 / 1e-4 / 3e-4. E16 showed 1e-4 works and that a 10× lower rate barely moves the student (D035: "lr ≥ 1e-4"); with warmup and cosine decay, 5e-5 would average below 3e-5. So the grid moves up by one step to 1e-4 / 3e-4 / 1e-3, keeping 1e-4 as the E16-validated anchor and adding the side most likely to hold the optimum. 5e-5 stays available through the edge rule.
- **Evaluation backend:** students are evaluated on the fork's CPU build, the teacher (E06) on the upstream CUDA build; the pairing compares models, not backends.

## Takeaways

Results were recorded in [D042](../decisions.md) and the [results log](../results-log.md) (2026-12-24, E07), not on this page: see the status line above. Diagnostic arms at 50M: no-AD 5.13, CE-only 5.22.
