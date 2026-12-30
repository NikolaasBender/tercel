# E23: Distillation objective for argmax accuracy (decay branches from the E20 confirmation at 250M)

- **Status:** done (D055): no arm wins, forward KL τ = 1 stays. Trained 2026-12-29 13:37 → 2026-12-30 04:53 by `src/tercel/train/e23.sh`. The first launch (12-27) waited on the wrong status string, so the GPU sat idle until the relaunch (D054). Fast SAFIM: CTRL 11.39, RKL 11.39.
- **Phase:** 4; [D052](../decisions.md)
- **Paper:** distillation-objective section. E22 shows forward KL at τ = 1 lowers CE while lowering argmax accuracy in a capacity-limited ternary student.

## Question

Does a mode-seeking or sharper objective raise the student's argmax accuracy, which tracks SAFIM (E22), at equal tokens? The candidates are reverse KL, skew reverse KL, τ = 0.5, and more CE weight.

## Protocol (fixed before running)

- **Start:** the E20 confirmation's 250M state, `runs/e20/confirm/marks/step15260-250M` (ckpt_every rounds to 3,052 steps, so the 250M save is step 15260, snapshotted by Distill's helper). Recipe CB, distill-v2, stable lr 1e-4.
  - Branches decay one step after the confirmation and see data rows shifted by one step. So the **control is a forward-KL branch from the same mark** (`configs/train_e23_ctrl.toml`), not the confirmation's own 300M point. This was amended before any arm ran, on Distill's comparability note.
  - To start after the mark, every branch config sets `total_tokens = 300,015,616` and `decay_tokens = 50,003,968`: a decay over 3,052 steps, 15260 → 18312.
- **Arms:** each is a WSD decay branch 250M → 300M (50M tokens). Each is identical to `configs/train_e20_confirm.toml` except the loss.
  - **CTRL:** forward KL, τ = 1, λ = 1 (the confirmation's loss).
  - **RKL:** `ld_kind = "rkl"`.
  - **SRKL:** `ld_kind = "srkl"`, skew 0.1 (DistiLLM).
  - **T05:** τ = 0.5.
  - **CE2:** λ = 0.5 (LD weight halved against CE).
- **Primary metric:** SAFIM-TF top1 on E22's 450 items (`python -m tercel.eval.ce_breakdown screen`), paired item bootstrap against the control.
  - **Secondary:** val top1 (FIM), first-content-token top1, val CE, fast SAFIM (llama.cpp CPU) on the best arm and the control.
- **Decision rule:**
  - An arm wins if its SAFIM-TF top1 beats the control's with the paired 95% interval above 0 **and** by ≥ 0.01. That is a quarter of the E10 300M → 600M step, 0.043.
  - The best winning arm's objective becomes the default.
  - If none wins, forward KL τ = 1 stays.
- **Predictions** [INFERENCE, before results]:
  - RKL and SRKL raise top1 by 0.01–0.03 and raise val CE.
  - T05 is a smaller top1 gain.
  - CE2 is about neutral.
  - Literature: off-policy forward KL beats reverse KL on *loss* (Busbridge et al.; Minitron), which is the metric E22 shows is misleading here.
- **Budget:** 4 arms × about 2.7 GPU-h, plus 4 × about 50 CPU-min of screens.

## Results

All five branches ran 250M → 300M from the same mark (2026-12-29 13:37 → 2026-12-30 04:53), with the same data order and the same decay. Screens: 450 SAFIM items, teacher-forced, CPU fp32 (`runs/e22/scores/e23-*-300M.jsonl`). Δ is a paired item bootstrap against the control (10,000 resamples; `ce_breakdown.paired_top1_ci`).

| Arm | Change | SAFIM-TF top1 | Δ top1 vs ctrl [95% CI] | First content token top1 | TF CE (SAFIM) | Val FIM CE | Val FIM top1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CTRL | forward KL, τ = 1, λ = 1 | **0.638** | — | 0.460 | 1.568 | **1.623** | **0.690** |
| RKL | reverse KL | 0.643 | +0.005 [−0.002, +0.012] | 0.467 | 1.643 | 1.659 | 0.689 |
| SRKL | skew reverse KL, 0.1 | 0.636 | −0.002 [−0.008, +0.003] | 0.464 | 1.716 | 1.758 | 0.681 |
| T05 | τ = 0.5 | 0.637 | −0.002 [−0.008, +0.005] | 0.447 | 1.893 | 1.962 | 0.686 |
| CE2 | λ = 0.5 | 0.638 | −0.001 [−0.007, +0.006] | 0.460 | 1.623 | 1.683 | 0.685 |

- **Verdict: no arm wins (D055).** None beats the control by ≥ 0.01 with an interval above 0. Forward KL at τ = 1 stays the default.
- **Branch reproducibility:** CTRL reproduces the confirmation's own 300M decay: val FIM CE 1.6227 vs 1.6223, screen top1 0.638 vs 0.637.
- **Predictions:**
  - The RKL/SRKL top1 gain of 0.01–0.03 was refuted: +0.005 and −0.002, both within noise.
  - "RKL/SRKL raise CE" held. Every arm raised CE: by 0.04–0.34 nats on val FIM and 0.06–0.33 on the SAFIM items. CE2 raised it least on the SAFIM items (+0.06).
  - "CE2 is about neutral" held on top1 (−0.001).
- **Reading:**
  - Objective shape moves CE a lot and argmax accuracy not at all (|Δ top1| ≤ 0.005, inside ±0.012).
  - E22 attributed the τ = 1 student's CE/top1 split to forward-KL hedging. [INFERENCE] At this capacity and token count, though, top1 after decay is set by the run (tokens, decay), not by the loss shape.
  - The lever that measurably moved top1 in this program is the LR decay: +0.070 over 250M → 300M in the confirmation, against +0.037 for the stable 100M → 250M.
- **Secondary metric: fast SAFIM infill** (TQ2_0, fork CPU, 4 threads; `runs/e23/fast_safim.sh`). It agrees with the screen.

| Split | CTRL | RKL | RKL − CTRL [95% CI] | E20 confirmation 300M | CTRL − confirmation [95% CI] |
| --- | --- | --- | --- | --- | --- |
| block | 7.33 | 7.67 | +0.33 [−2.36, +3.03] | 6.33 | +1.00 [−1.17, +3.17] |
| control | 12.00 | 11.67 | −0.33 [−3.61, +2.94] | 13.00 | −1.00 [−4.40, +2.40] |
| api | 14.84 | 14.84 | +0.00 [−2.83, +2.83] | 17.42 | −2.58 [−5.67, +0.51] |
| block_v2 | 10.00 | 10.00 | +0.00 [−3.21, +3.21] | 11.33 | −1.33 [−4.54, +1.87] |
| **avg(b,c,a)** | **11.39** | **11.39** | **+0.00 [−1.70, +1.70]** | 12.25 | −0.86 [−2.55, +0.83] |

  - RKL ties the control exactly.
  - CTRL against the confirmation shows run-to-run spread between two near-identical runs: one step of decay offset and data shifted by one step. Fast SAFIM differences under about 1–2 points can't be resolved on 910 items.
