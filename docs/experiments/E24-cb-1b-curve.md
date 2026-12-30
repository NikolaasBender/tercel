# E24: Token-scaling curve for recipe CB to 1B tokens (3090)

- **Status:** **stopped at 450M tokens, stable phase only** (D056: project wound down). Main started 2026-12-30 04:53 from the 250M mark. Stopped with `runs/e24/STOP` at the end of its first segment, so no decayed point was produced. The 450M state and mark allow a lossless resume (`src/tercel/train/e24.sh`).
- **Phase:** 4; [D053](../decisions.md), [D054](../decisions.md)
- **Paper:** token-scaling section; sizes any cloud request (docs/grants).

## Question

How do task quality (fast SAFIM; SAFIM-TF top1) and FIM val CE improve with tokens on the repaired recipe CB, from the 300M confirmation to 1B? Is the 500M → 1B gain large enough to justify a 10B run?

## Protocol (fixed before running)

- **Start:** the E20 confirmation's stable state at 250M, `runs/e20/confirm/marks/step15260-250M`. Recipe and loss are identical to `configs/train_e20_confirm.toml` (CB: forward KL τ = 1, calibrated SubLN, context LD separately normalised, AD layer 23, lr 1e-4).
- **Runs:**
  - **main** (`configs/train_e24_main.toml`): stable to step 57,988 (950M), then (1 − √t) decay over 3,052 steps to step 61,040 = **1,000,079,360 tokens**. One epoch of distill-v2 (244,160 of 248,529 rows, no repeats). It writes a hashed mark at step 27,468 (450.0M).
  - **b450** (`configs/train_e24_b450.toml`): from the 450M mark, decays over 3,052 steps to step 30,520 (500.0M).
  - The confirmation's decayed 300M point (b250) is the curve's first point: fast SAFIM 12.25, FIM val CE 1.622.
- **Order:** main to 450M, then b450, then main 450M → 1B. The trainer resumes bit-exactly (Distill's test), so this only moves the 500M point earlier.
- **Continuation check:** the trainer verifies that the LR matches the source run at every step before the mark. A test shows a continuation is bit-identical to the longer config run from scratch.
- **Metrics at each decayed point (300M, 500M, 1B):**
  - fast SAFIM infill avg(b,c,a), llama.cpp fork CPU, paired against the previous point and the teacher-v1 CPU run (42.82);
  - SAFIM-TF top1 (E22 screen), FIM val CE, val top1.
  - At 1B, also full SAFIM against the stock Q4_K_M CPU bar 39.53.
- **Decision rule for the 10B request** (D054; resized grant asks):
  - If fast SAFIM at 1B beats 500M by an interval above 0, fit the three points and size the request on that fit.
  - If the 500M → 1B gain is not distinguishable from 0, no 10B run is requested on this recipe; the next work is objective/recipe (E23 winner or later).
- **Predictions** [INFERENCE, before results]: fast SAFIM rises at every decayed point; 1B stays well under 39.53.
- **Expected wall time** [INFERENCE]: about 45 h (48,832 steps at 3.13 s/step plus 16 checkpoints). Decayed 500M about 21 h after start, 1B about 45 h.

## Results

Stable phase only (lr 1e-4), main run, trainer validation (`runs/e24/main.train.log`). Decayed 300M points are listed for reference.

| Tokens | FIM val CE | L2R val CE | FIM val top1 |
| --- | --- | --- | --- |
| 250M (start; confirmation's stable state) | 1.923 | 2.019 | — |
| 300M | 1.876 | 1.971 | 0.653 |
| 350M | 1.839 | 1.949 | 0.658 |
| 400M | 1.805 | 1.919 | 0.660 |
| 450M (last; mark for b450) | 1.774 | 1.903 | 0.666 |
| *300M decayed (E20 confirmation / E23 ctrl)* | *1.622 / 1.623* | *1.754 / 1.753* | *— / 0.690* |

- Stable FIM val CE fell 0.047, 0.037, 0.034 and 0.031 nats per 50M tokens over 250M → 450M: still falling, more slowly each step. Fast SAFIM wasn't run on stable exports: D053 found that stable screens underpredict decayed models.
- **Decision rule:** not evaluable. No decayed 500M or 1B point exists.
- Exports at 300M, 350M, 400M and 450M are in `runs/e24/main/exports/`, and the hashed 450M mark is in `runs/e24/main/marks/step27468-450M`. The main run stopped cleanly (status ok at step 27,468, 2026-12-30 17:20). The driver honoured STOP before b450, and its pending CPU screens of the stable exports were killed, so they weren't run.
