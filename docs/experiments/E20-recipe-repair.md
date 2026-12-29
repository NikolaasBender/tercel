# E20: Distillation recipe repair (temperature, loss positions, SubLN init)

- **Status:** running (arm T1 launched 2026-12-26)
- **Phase:** 4 ([plan](../plan.md)); deviation recorded in [D049](../decisions.md)
- **Paper:** the distillation-recipe section; claims C10/C11 neighbourhood. Sources: [distill-efficiency.md](../literature/distill-efficiency.md), [ternary-convergence.md](../literature/ternary-convergence.md)

## Question

Why did E10 fail? Its decayed FIM val CE was 2.491 at 600M against the teacher's 0.78, with fast SAFIM 4.40, and the stop rule fired (D048). The candidate causes are recipe defects:
- logit distillation that is nearly inert;
- 7% supervised positions;
- a function-breaking SubLN init.

Which fixes buy at least 2× token efficiency before any scale-up is sized?

## Evidence that motivated it (measured by the literature agents on our runs; see the two reports)

- **LD gradient:** at τ = 5 with no τ² factor, LD's gradient on the student logits is about 1/1,300 of CE's (0.00045 vs 0.595, 12 val rows, 600M checkpoint). At τ = 1 it is about 0.6 of CE's.
- **Supervised positions:** a mean of 1,182 of 16,384 tokens per step carry a loss (7.2%).
- **SubLN init:**
  - Inserting SubLN with scale 1 alone raises the FP student's FIM CE to 18.9 (4 val rows). A per-layer calibrated scale gives 3.2.
  - Ternarising alone gives 16.6.
- **Weight drift:** relative L1 drift from the initial latent weights is 0.67 / 0.98 / 1.00 at 250M / 500M / 600M; 40% of ternary codes changed. That growth is about √t, so it looks noise-dominated (16k-token steps at lr 1e-4).
- **Loops:** loops to the 128-token cap on fast-SAFIM block did not shrink from 300M to 600M (127 → 131 of 300).

## Protocol (fixed before running)

- **Control:** E07 lr 1e-4 (`configs/train_e07_lr1e-4.toml`, `runs/e07/lr1e-4`).
  - FIM val CE **4.544** at 50M tokens on `data/shards/distill` (v1).
  - Teacher v1, AD at the last layer, τ = 5, cosine schedule.
- **Arms** (50M tokens each, seed 0, everything else identical to the control):

| Arm | Config | Change vs control | Pre-registered prediction (FIM val CE at 50M) |
| --- | --- | --- | --- |
| T1 | `configs/train_e20_tau1.toml` | τ = 1 | ≤ 4.44 |
| LR | `configs/train_e20_ldreal.toml` | τ = 1; LD = LD_mid + 1·LD_ctx, each normalised over its own positions (context = REAL, not LOSS; sentinels included); CE on the middle only | ≥ 0.2 better than T1 |
| LC | `configs/train_e20_ctx02.toml` | τ = 1; CE and LD on context at weight 0.2, separately normalised (D041 E09 arm C) | between LR and T1 on FIM; better L2R |
| SI | `configs/train_e20_subln.toml` | τ = 1, calibrated SubLN init (FP student 18.9 → 3.0 FIM CE before quantization, 4 val rows) | lower CE at step 0 (< 16.8) and ≤ T1 at 50M |

Amended 2026-12-26 before LR and LC ran. Distill's first LR config used one mean over all REAL positions. That cuts each middle position's LD weight to about 1/14 (93% of REAL positions are context), which confounds "more signal" with "less middle signal". Separate normalisation, as in the literature's T4 and D041 arm B, tests the intended question.

Amended 2026-12-26 about 18:40, after LR's result and SI's 25M point, before CB ran: a 50M **combination arm CB** (`configs/train_e20_combo.toml`, LR + SI) runs before LC. It measures the interaction before committing 300M of GPU to a combination. The prediction: CB ≤ min(LR, SI) at 50M. The confirmation's recipe is chosen from {LR, SI, CB} by 50M FIM val CE.

Amended 2026-12-26 about 23:00, after CB's 50M result and before the confirmation ran:
- **LC is dropped.** It sits on the old SubLN init, so it would answer a question about a recipe we no longer use. Context CE on top of CB is a later, optional arm.
- **Confirmation recipe:** CB (`configs/train_e20_confirm.toml`): 300M from scratch on `distill-v2`, the same WSD path as E10's b250 point. It validates and exports every 50M.
- **Adoption rule unchanged:** ≤ 2.49 FIM val CE at 300M. It is now expected to pass easily (CB is at 1.998 at 50M).
- **Added because SI showed val CE and SAFIM decoupled:** sizing a **scale-up** additionally needs fast SAFIM avg(b,c,a) ≥ 10 at 300M (E10's 600M stop threshold). Otherwise the next step is a diagnosis of why CE gains don't reach the task, not more tokens.
  - Prediction: SAFIM at 300M stays below 10, with FIM val CE about 1.6–1.8. [INFERENCE] The 300M result is hard to call.

- **Decision rules:**
  - T1 wins if it beats the control by ≥ 0.1 FIM val CE (the E08 switch bar). LR, LC and SI all carry τ = 1, so they are judged against **T1** with the same 0.1 bar.
  - The best combination of winning arms then runs a **300M confirmation** with WSD decay, compared with E10's b250 branch at 300M (FIM val CE 2.644, fast SAFIM 2.73).
  - The new recipe is adopted if the 300M confirmation reaches ≤ 2.49, E10's 600M value: at least 2× token efficiency.
  - No scale-up or cloud spend is sized until that confirmation, and then in supervised positions, not processed tokens.
- **Secondary metrics:** fast SAFIM, the loop rate (block outputs at the 128-token cap), step time, weight drift.
- **Not in E20:** long-horizon lr (3e-5 to 5e-5) and batch size. They need 150M+ runs, and arms at 50M can't show them. They are queued after E20 if the 300M confirmation is borderline.
- **Budget:** about 2.1–2.8 GPU-h per arm (LD on all positions estimated +25–40% step time, unmeasured); about 10 GPU-h in total plus the confirmation run (about 13 h).

## Results

| Arm | FIM val CE @50M | L2R | Δ vs 4.544 | step tok/s | notes |
| --- | --- | --- | --- | --- | --- |
| T1 | 4.468 | 4.441 | −0.076 | 6.5k → 3.7k (CPU contention from E21 late in the run) | Below the 0.1 bar, so **not a win by rule**. The ≤ 4.44 prediction missed. At 25M: 5.136 vs 5.194 |
| LR | 3.465 | 3.391 | −1.079 (**−1.003 vs T1**) | about 4.9–5.2k (+25% step time vs T1's 6.5k start) | **Win**: beats T1 by 1.0, five times the predicted ≥ 0.2. At 25M: 4.538, already level with the control's 50M value |
| LC | — | — | — | — | Dropped (amendment above) |
| CB | **1.998** | 2.053 | −2.546 (−2.470 vs T1; −0.334 vs SI) | about 5.0–5.3k | **Win**, prediction CB ≤ min(LR, SI) met. At 25M: 2.457. The 50M export and state were lost: the parent killed the queue shell during the final save. Val at 50M is recorded; the 25M export exists |
| SI | 2.332 | 2.378 | −2.212 (**−2.136 vs T1**) | about 6.9k (no extra cost) | **Win**, both predictions met (step 0: 13.853 < 16.8). At 25M: 2.994. At 50M it is already below E10's 600M decayed point (2.491; v2 data, same val split) |

**SI 50M screens** (CPU fork, 4 threads, alongside training):
- **Fast SAFIM infill:** block 1.67, control 2.67, api 0.65, block_v2 4.00; avg(b,c,a) **1.66**. E10 600M scored 4.40 at FIM val CE 2.491.
  - Every student so far is at the task floor: SAFIM doesn't track val CE in the 2.3–2.6 range.
  - The outputs are well-formed but wrong (e.g. `return 0;`, `return value;` on api): syntax is learned, but content knowledge (API names, logic) is not.
  - [INFERENCE] Val CE averages over many easy tokens. Task accuracy needs the hard tokens, and those probably need CE much closer to the teacher's 0.78.
  - Block: 110/300 empty and 85 long, against E10 600M's 87 and 68.
- **Parity (5 prompts, smoke):** mean KL 0.0087, top-1 0.957. That is about 3× E10's deployment KL, but a SubLN export bug would show orders of magnitude more, so non-unit SubLN weights survive export.
  - No floor was measured yet (`configs/parity_e20.json`).

### 300M confirmation (recipe CB, distill-v2, E10's WSD path; `runs/e20/confirm`)

| Tokens | FIM val CE | L2R val CE | SAFIM-TF top1 (E22 screen) | E10 at the same point (FIM val CE) |
| --- | --- | --- | --- | --- |
| 50M | 2.442 | | 0.477 | |
| 100M | 2.179 | | 0.530 | 3.584 |
| 150M | 2.060 | | 0.552 | |
| 200M | 1.999 | | 0.536 | 3.188 |
| 250M (stable, mark for E23) | 1.923 | 2.019 | 0.567 | 3.062 |
| **300M (decayed)** | **1.622** | 1.754 | **0.637** | 2.644 (b250) |

- **SAFIM-TF top1 (E22 screen; E10 decayed: 300M 0.510, 600M 0.553).**
  - 300M is +0.127 [+0.117, +0.139] over E10 300M and +0.084 [+0.074, +0.095] over E10 600M.
  - The decay alone moved top1 by +0.070 (0.567 → 0.637), more than the whole stable stretch from 100M to 250M (+0.037).
  - First content token top1 at 300M: 0.458. Teacher-forced CE: 1.572.
  - The stable checkpoints aren't monotone (200M dips to 0.536), so judge only decayed points.

- **Adoption rule (≤ 2.49): passes.** The gap to the teacher (0.778) is 0.84, against E10's 1.87 at 300M.
- The trainer started before val top1 logging existed, so its val rows have no top1.
- **Fast SAFIM infill at 300M** (TQ2_0, fork CPU, 4 threads; paired against CPU references, D050):

| Split | n | 300M confirmation | Teacher-v1 (CPU) | Δ [95% CI] | E10 300M | Δ vs E10 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| block | 300 | 6.33 | 30.00 | −23.67 [−28.74, −18.59] | 2.00 | +4.33 [+1.52, +7.14] |
| control | 300 | 13.00 | 42.33 | −29.33 [−35.34, −23.33] | 2.00 | +11.00 [+7.11, +14.89] |
| api | 310 | 17.42 | 56.13 | −38.71 [−44.64, −32.78] | 4.19 | +13.23 [+8.86, +17.59] |
| block_v2 | 150 | 11.33 | 40.00 | −28.67 [−36.61, −20.73] | 4.00 | +7.33 [+2.39, +12.27] |
| **avg(b,c,a)** | 910 | **12.25** | 42.82 | **−30.57 [−33.85, −27.29]** | 2.73 | **+9.52 [+7.36, +11.68]** |

- **The D051 scale-up bar (fast SAFIM ≥ 10) passes: 12.25.** That is 4.5× E10's 300M score on the same data and schedule.
  - E22's top1-based expectation (about 4.4, from the 150M stable export) was too low. The decay phase moved the argmax far more than the stable curve suggested; the 300M top1 screen is pending.
- Compare tables: `runs/e20/evals/compare-confirm300-vs-{teacher-cpu,e10-300M}.md`.
