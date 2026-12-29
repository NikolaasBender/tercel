# E23: Distillation objective for argmax accuracy (decay branches from the E20 confirmation at 250M)

- **Status:** running. Driver `src/tercel/train/e23.sh` (log `runs/e23/progress.txt`). The first launch (12-27) waited on the wrong status string, so the GPU was idle until the relaunch on 12-29 (D054). ctrl started 2026-12-29 13:37, then rkl, srkl, tau05, ce2; each export is screened on CPU.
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

Not run yet.
