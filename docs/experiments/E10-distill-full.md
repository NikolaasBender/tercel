# E10: Full distillation, 1B tokens, WSD with cooldown branches at 250M and 500M

- **Status:** **stopped by the pre-registered rule at 600M** (2026-12-26 09:03 EST; [D048](../decisions.md)). Gate 1 fails for this recipe at the 1B budget. Recipe defects found afterwards: [D049](../decisions.md), [E20](E20-recipe-repair.md). Protocol fixed 2026-12-24 (Distill) before any E10 training.
- **Phase:** 4 ([plan](../plan.md#phase-4-distillation-week-23)); [D044](../decisions.md#d044-e10--1b-tokens-with-wsd-and-cooldown-branches-rebalance-the-abstain-data-first-teacher-included)
- **Paper:** Gate 1 and the token-scaling curve of ternary distillation; C10 (AD layer, via E08), C20 (abstention, E18 core set on the student)

## Question

How close does the ternary student get to its teacher on SAFIM after 0.3B, 0.6B and 1B tokens of BitDistill distillation, each point fairly decayed? Does it pass Gate 1 (within about 2 SAFIM points of the teacher) by 1B, and if not, is the curve worth extending?

## Protocol (fixed 2026-12-24, before any E10 run)

- **Hypothesis / expected result** (expectations, not measurements):
  - E07's 1e-4 arm reached FIM val CE 5.19 at 25M (mid-cosine) and 4.544 at 50M (decayed); the teacher-v1 is at 0.778, stock at 0.924, the surgery student at 16.8. A power law on the gap to the teacher through those two points (α = 0.23) predicts FIM val CE ≈ 3.28 at 300M, 2.91 at 600M and 2.68 at 1B [INFERENCE: two points, one of them not decayed, different teacher and data]. On that trend Gate 1 fails at 1B. D042's diagnostics say the token budget is the bottleneck, so the trend is the thing to measure.
  - Expected: each decayed branch point is clearly below the stable-phase checkpoint at the same token count (Hägele et al. 2024); fast SAFIM leaves 0 only somewhere in 0.3–1B; L2R CE falls with FIM CE (distillation, not forgetting: the student starts far below the teacher).
- **Models:**
  - Teacher: `checkpoints/teacher-0.5b-sft-v2` if `runs/teacher/v2/verdict.json` says `"keep": true` (D044), else `checkpoints/teacher-0.5b-sft` (v1). The driver reads the verdict, writes the choice to `<root>/teacher_choice.json` on the first launch and refuses to switch later. Its `SHA256SUMS` must verify; the trainer records the teacher's weight sha256 and refuses to resume or branch if it changes.
  - Student: surgery on the same teacher checkpoint (D038; BitLinear q/k/v/o/gate/up/down, SubLN, per-token int8 activations).
- **Data:** `data/shards/distill-v2` (D043/D044 rebalance), accepted only with Data2's `READY` marker (A/B-identical rebuild, validation passed; manifest `data/shards/manifest-v2.json`, sha256 recorded in `READY` and copied to `<root>/data.json`). One seed-0 order of all rows; 1B tokens = 244,144 rows of 4,096 tokens (61,036 steps × 4). If the split holds fewer rows, the order continues into a reshuffled second epoch and the page reports how many rows repeat. Validation stays `data/shards/val` (v1, 2,471 rows), so every number is comparable with E05–E08.
- **Objective and recipe:** D038 at lr 1e-4 (D042): CE + LD on LOSS targets, AD (γ = 1e3) at **layer 23** (`ad_layer = -1`) over a 1,024-token window centred on a FIM middle, per-example attention reset, `use_cache=False`; 16,384 tokens per step (1 × 4,096 × 4), fused AdamW β 0.9/0.95, weight decay 0, clip 1.0, activation checkpointing on every layer, `flex_attention`, seed 0. If an E08 arm beats layer 23 by ≥ 0.1 FIM val CE (D044), `ad_layer` changes in all six configs before launch (a committed edit, recorded here as a deviation).
- **Schedule: WSD** (Hägele et al. 2024, [forgetting-and-ternary.md](../literature/forgetting-and-ternary.md)): linear warmup over 100 steps (as D038), constant lr 1e-4, then a **(1 − sqrt)** decay to **0**.
  - Shape: Hägele et al. found (1 − sqrt) better than linear at the same cooldown length, and 20 % cooldowns near the plateau of the benefit; decay to 0 follows them and the decay-to-zero result in the same review. Cosine remains the trainer's default, so E05/E07/E08 reproduce exactly (`tests/test_distill.py`: identical LR at every step and identical state fingerprints).
  - **Main run** (`configs/train_e10_main.toml`): 1B tokens; decay over the last 200M (steps 48,829–61,035, i.e. from 800.0M tokens). Checkpoints (val, state, export, GGUF) every 100M and at the marks.
  - **Cooldown branches:** at 250M and 500M the main run ends a segment, checkpoints, and copies its state to `runs/e10/main/marks/step15259-250M` and `step30518-500M` (with `SHA256SUMS`). Branch b250 (`configs/train_e10_b250.toml`) starts from the first mark and decays over the next 50M tokens (to 300M); b500 from the second over the next 100M (to 600M); both on the rows that follow in the main run's data order, with a ternary-v1 export and GGUF at their end. A branch must equal the main config except in name, out_dir, total/decay tokens, checkpoint interval and `init_state`; must have the same LR at every step before its mark; and must start its decay exactly at the mark (all enforced by the trainer). The data points are therefore **300M, 600M and 1B tokens, each decayed over its last 1/6, 1/6 and 1/5**.
  - **Proof of the mechanism** (CPU, tiny model, `tests/test_distill.py`): a branch started from a mark is bit-identical to its config run from scratch, and the main run continued after the branch is bit-identical to the main run without marks or branches (weights, every logged loss / grad norm / LR / flip rate, export hash).
  - **Order on the GPU: main pauses, branch runs, main resumes** (rather than queuing branches after the main run). Total GPU time is the same either way; this order delivers the 300M point after about 13 h instead of after 2 days, which is what lets the stop rule below save GPU time. The 1B point comes about 6.5 h later than it would with branches queued last.
- **Configs:** [`train_e10_main`](../../configs/train_e10_main.toml), [`_b250`](../../configs/train_e10_b250.toml), [`_b500`](../../configs/train_e10_b500.toml) (teacher-v2, `runs/e10/`); teacher-v1 variants [`train_e10_tv1_main`](../../configs/train_e10_tv1_main.toml), [`_b250`](../../configs/train_e10_tv1_b250.toml), [`_b500`](../../configs/train_e10_tv1_b500.toml) (`runs/e10-tv1/`), identical except teacher, names and paths. Driver [`src/tercel/train/e10.sh`](../../src/tercel/train/e10.sh). Parity variants [`configs/parity_e10.json`](../../configs/parity_e10.json).
- **Exports:** ternary-v1 written twice with identical hashes; GGUF (TQ2_0+Q2_0, Q8_0 embedding) converted twice and tensor-checked against the export (D038).
- **Evals at 300M, 600M and 1B** (all on the student GGUF on the fork's `build-cpu`, patch 0007, 1 slot, `-c 16384 --cache-ram 0`; in the background while the GPU trains on; one point at a time). "Teacher" below is the E10 teacher's GPU-harness run (`teacher-v2` or `teacher-e05-lr5e-6`).
  1. Fast SAFIM (1,060 ids, `infill`), avg(b,c,a) paired against the teacher and stock (D031).
  2. FIM and L2R val CE on all 2,471 val rows (D037), from the trainer.
  3. Own-repo-v2, all 800 items, `editor`, paired against the teacher (EM strict, suppression).
  4. E18 core set (D043): `tercel.eval.e18 run --tree tercel --sets C,a5_boundary,a5_enter`, then `e18 analyse --pairs student:<teacher e18 run>`: C unwanted with the cursor-only Hard / Easy split, a5 and a5_enter suppression and EM.
  5. Parity screen, first 20 prompts, mean-KL ratio to the same export's fp32-vs-fp64 floor (D035; ≤ 3× passes the screen).
  6. **At 1B also:** full SAFIM (all 4 splits) in `infill` and `standard`, Real-FIM baseline, abstain-v2 (`editor`) and the **50-prompt parity gate** (D035: ≤ 3× the same-export floor), paired against the teacher (infill; the v2 teacher has no full `standard` run, so `standard` is paired against stock and teacher-v1) and stock.
  7. **Early Gate 1:** a branch whose fast SAFIM is within 2 points of the teacher also gets full SAFIM `infill`.
- **Gate 1 (plan, Phase 4):** **pass** if the student's full-SAFIM `infill` avg(b,c,a) is at least the teacher's minus **2.0 points** (point estimate, paired on all items; the 95% CI is reported alongside). Judged at 1B, or earlier on a branch that got the early full run. Pass → Phase 6. Fail → the curve and the stop-rule outputs go to Nick with the options: extend from the 500M mark (a stable-phase state, so a longer run can branch from it with a later decay), or Phase 5.
- **Stop rule ("hopeless curve", pre-registered; `tercel.train.distill_report.e10_stop`, applied by the driver as soon as a point's evals finish).** gap = student FIM val CE − teacher FIM val CE (teacher: the final line of `runs/teacher/v2/val.jsonl`, or `runs/teacher/e05-lr5e-6/val.jsonl` for v1); S = fast SAFIM avg(b,c,a) of the student, in points.
  - **R1 at 300M:** stop if S₃₀₀ < 2.0 **and** gap₃₀₀ > 3.0 nats. That is worse than the pessimistic E07 trend above (gap 2.50 at 300M); reaching gap 0.5 by 1B would then need α ≥ 1.49, about 6× the slope E07 showed.
  - **R2 at 600M:** fit gap(D) = a·D^−α through the 300M and 600M points (α ≤ 0 if the gap did not shrink) and stop if the predicted gap at 1B exceeds **0.5 nats** **and** S₆₀₀ < 10.0. A gap of 0.5 nats is about 3.4× stock's gap to teacher-v1 (0.146, which costs 3.4 fast-SAFIM points), so a student there cannot be within 2 points [INFERENCE: the CE-to-SAFIM relation of a ternary student is unmeasured; that is why SAFIM must also be low].
  - **Stopping** = a STOP file for the main run (it checkpoints and exits) and no further segments; nothing is lost, since the 500M mark (if reached) is a stable-phase state that a longer run can start from. Both rules need SAFIM and CE to agree, so one noisy metric cannot stop the run.
- **Budget (estimates from E07's measured 6,739 tok/s at the same shape, 7.2 min per full validation, 1.6 min per export + GGUF):**

  | Segment | tokens | GPU time |
  | --- | --- | --- |
  | main 0 → 250M (val at start, checkpoints at 100M, 200M, 250M) | 250M | 10.9 h |
  | branch b250, 250M → 300M (decayed) | 50M | 2.2 h |
  | main 250M → 500M | 250M | 10.7 h |
  | branch b500, 500M → 600M (decayed) | 100M | 4.3 h |
  | main 500M → 1B (decay from 800M) | 500M | 21.3 h |
  | **total** | **1.15B** | **49.4 h ≈ 2.06 days** |

  CPU evals per point about 4 h (fast SAFIM ~1 h, own-repo ~1.6 h, E18 core ~1 h, parity ~0.3 h; E07 measured the first two and the parity screen), running while the GPU trains. After 1B: about 30 h more CPU (full SAFIM infill ~10–13 h with two one-slot servers, standard ~13 h, Real-FIM, abstain-v2, 50-prompt parity) [estimate]; Gate 1's input (full infill) about 14–17 h after the 1B checkpoint. State copies: 2 marks × 5.9 GB.

## Environment

Ran as the teacher-v1 variant (`runs/e10-tv1`), because teacher-v2 was rejected ([D047](../decisions.md)).

| Field | Value |
| --- | --- |
| Date started | 2026-12-25 03:39:54 EST |
| Git commit | `7d8c522` (HEAD at launch), plus the uncommitted verdict JSON fix committed in `0442c538` |
| Machine | 3090 workstation (48 GB RAM after D023) |
| GPU, driver, CUDA | RTX 3090, driver 570.195.03, CUDA 12.6 |
| torch / transformers | 2.14.1+cu126 / 5.27.1 |
| llama.cpp commit | fork `third_party/llama.cpp-tercel` (converter and `build-cpu`; recorded per GGUF and in each eval's `meta.json`) |
| Teacher, data | `<root>/teacher_choice.json`, `<root>/data.json` |
| Command | `mkdir -p runs/e10 && nohup bash src/tercel/train/e10.sh >> runs/e10/driver.log 2>&1 &` |
| Run dir | `runs/e10/` or `runs/e10-tv1/`: `main/` (marks/, exports/, gguf/, state/), `b250/`, `b500/`, `evals/` (progress, compare, stop-rule verdicts, report); `runs/safim/student-e10*-*`, `runs/ownrepo/student-e10*-*-full`, `runs/e18/runs/student-e10*-*`, `runs/parity/*e10*` |

## Results

Run: `runs/e10-tv1`, teacher-v1 on `distill-v2`. The 300M and 600M points are the b250 / b500 WSD branches.

**Learning curve and screens:**

| Point | FIM val CE | L2R val CE | Gap to teacher (0.778) | Fast SAFIM avg(b,c,a) | Own-repo EM / suppression | Parity screen (20 prompts) |
| --- | --- | --- | --- | --- | --- | --- |
| 100M (stable) | 3.584 | 3.572 | | | | |
| 250M (stable) | 3.062 | 3.106 | | | | |
| 300M (b250, decayed) | 2.644 | 2.727 | 1.87 | 2.73 | 1.50 / 38.4% | KL 0.00312 = 2.53× floor |
| 500M (stable) | 2.832 | 2.909 | | | | |
| 600M (b500, decayed) | 2.491 | 2.608 | 1.71 | 4.40 | 2.88 / 30.25% | KL 0.00266 = 3.38× floor (over 3×) |
| 549M (stable, after D048 resume) | 2.806 | 2.892 | | | | |

**References:** teacher-v1 fast SAFIM 42.92 and own-repo 31.25 / 4.5%, run on upstream CUDA. The student ran on fork CPU, so these pairs mix backends (D050 audit); the CPU references are being re-run.

**Stop rule:**
- 300M: R1 continue.
- 600M: R2 **stop**, predicted 1B gap 1.61 > 0.5 and SAFIM 4.40 < 10 (`runs/e10-tv1/evals/stop-{300M,600M}.json`).

**E18 probes at 300M:** C unwanted 0.0 / 0.3, a5_boundary silence 100 / 99, a5_enter silence 9.5 / 4.0 vs teacher.

**Failure modes** (E21): repetition loops (131/300 block outputs at the 128-token cap at 600M) and sampler silence on a flat output distribution.

## Deviations from protocol

- Teacher-v1 variant on the v2 shards (the D044 fallback, D047).
- After the stop, the main run was resumed toward 1B as a curve measurement (D048). It was preempted at 549M for E20 (D049), so there is no 1B point.
- No full-SAFIM Gate 1 run: the early-Gate condition (within 2 fast-SAFIM points) never held, and the 1B point was not reached.

## Takeaways

- The token-scaling curve flattens: local exponent 0.22 → 0.14, and a fitted floor of about 1.55 nats stable / about 1.2 decayed (ternary-convergence.md M4).
- On this recipe, more tokens alone don't reach the teacher. Two-point fits predict a 1.21-nat gap at 10B.
- Two defects explain much of the inefficiency, and E20 tests the fixes: LD was nearly inert at τ = 5 without τ², and only 7.2% of positions were supervised.
