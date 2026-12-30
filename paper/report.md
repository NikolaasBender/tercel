# Tercel: BitNet distillation of a 0.5B code model for CPU fill-in-the-middle, on one consumer GPU — a negative result with working infrastructure

*Technical report, 2026-12-30. Project wound down by owner decision (D056). Every number below links the record it comes from. Sentences marked [INFERENCE] are the author's reasoning, not measurements.*

## Abstract

Tercel tried to distill Qwen2.5-Coder-0.5B into a ternary (BitNet b1.58-style) student that, on a laptop CPU (Intel i7-1185G7), would match or beat the stock model quantized to Q4\_K\_M on fill-in-the-middle (FIM) quality while being no slower in an editor ([plan](../docs/plan.md), [claims C01–C04](claims.md)). All of the training was done on one RTX 3090. **The goal was not reached.** The best student, recipe "CB" at 300M distillation tokens, scores **12.25** on the fast SAFIM infill subset ([E20](../docs/experiments/E20-recipe-repair.md)). The fine-tuned teacher scores 42.82 on the same CPU backend ([E20](../docs/experiments/E20-recipe-repair.md)). The bar, stock Q4\_K\_M on full SAFIM on that backend, is 39.53 ([C01](claims.md#c01), [D054](../docs/decisions.md)). A token-scaling run to 1B tokens ([E24](../docs/experiments/E24-cb-1b-curve.md)) was stopped by the owner at its 450M stable-phase save (`runs/e24/main.train.log`), before any decayed point was measured. Its stable FIM validation cross-entropy (CE) was still falling, more slowly each step: 1.876 at 300M, 1.839 at 350M, 1.805 at 400M and 1.774 at 450M.

The negative result has positive findings alongside it:
- an AST-FIM fine-tuned teacher that beats the stock model on SAFIM by +1.95 points, plus a measurement of forgetting when that fine-tune runs longer ([C08](claims.md#c08), [C19](claims.md#c19));
- learned abstention, with a measured cost ([C20](claims.md#c20), [E18](../docs/experiments/E18-abstain-artifact-check.md));
- export and inference findings for ternary Qwen2 in llama.cpp ([C12](claims.md#c12), [C13](claims.md#c13), [C14](claims.md#c14), [C16](claims.md#c16));
- a bit-exact int8 VNNI ternary GEMM that processes prompts 2.8–3.0× faster than Q4\_K\_M on the laptop ([C18](claims.md#c18), [E17](../docs/experiments/E17-ternary-pp-kernels.md));
- a 14 GiB training memory fit ([C07](claims.md#c07)) and a parity protocol that is relative to a noise floor ([C06](claims.md#c06), [E16](../docs/experiments/E16-parity-noise-floor.md)).

We also diagnosed and repaired three defects in the distillation recipe. The repair improved fast SAFIM 4.5× at equal tokens ([D049](../docs/decisions.md), [D053](../docs/decisions.md)). A pre-registered test of distillation objectives gave a null result with tight intervals ([D055](../docs/decisions.md)).

## 1 Introduction

Local code completion on a laptop (llama.vscode against llama-server) is limited by CPU time, not by model size on disk. The usual way to make a 0.5B code model cheap is 4-bit post-training quantization, and Q4\_K\_M is the de facto default. Ternary weights ({−s, 0, +s}, about 1.58 bits) promise smaller files and integer-only matrix products. In 2026 no open code implemented BitDistill's recipe for distilling an existing model into ternary weights ([D049](../docs/decisions.md): its code was only in an unmerged PR).

The project was pre-registered on 2026-12-20 ([plan](../docs/plan.md)). The success criteria (C01–C04) were: on the laptop CPU, the ternary student matches or beats Q4\_K\_M on SAFIM pass@1, own-repo FIM exact match and the unwanted-suggestion rate, at equal or lower median time-to-suggestion in llama.vscode. The plan names an XPS 13 7390; every laptop measurement was taken on an XPS 13 9310 (i7-1185G7; [E02](../docs/experiments/E02-latency.md)). Two gates were fixed: Gate 0 (export parity) and Gate 1 (student within about 2 SAFIM points of the teacher). All of the work was logged as it happened: experiments E01–E24, decisions D001–D056 and a claims ledger, C01–C20 written during the project and C21–C24 added at wind-down ([claims](claims.md)).

This report follows the [outline](outline.md). Sections 5–7 are rewritten because the main result is negative, and the real-use study (E13) and the ship evaluation (E12) never ran.

## 2 Related work (brief)

The full reviews are in `docs/literature/`. The parts that matter for the outcome:
- **BitNet b1.58 / 2B4T** train ternary models from scratch on up to 4T tokens ([ternary-convergence.md](../docs/literature/ternary-convergence.md)).
- **BitDistill** (Wu et al., 2025) converts Qwen3 / Qwen2.5-0.5B checkpoints. Before task distillation it uses SubLN, logit distillation (LD) at τ = 5, MiniLM-style attention-relation distillation (AD) and a **10B-token** continued-pretraining stage. No τ ablation is reported ([ternary-convergence.md](../docs/literature/ternary-convergence.md), [distill-efficiency.md](../docs/literature/distill-efficiency.md)).
- **ParetoQ** reports that ternary QAT of a pretrained model "saturates around 30B" tokens. The HF 1.58-bit fine-tuning blog and Tequila report results at 10B ([ternary-convergence.md](../docs/literature/ternary-convergence.md)).
- **Busbridge et al.** (distillation scaling laws) find τ = 1 best at every scale and τ > 3 harmful, particularly for small students ([distill-efficiency.md](../docs/literature/distill-efficiency.md)).
- **SAFIM** is the main quality benchmark. AST-FIM is the teacher's fine-tuning data format.
- **llama.cpp TQ1\_0 / TQ2\_0** are the ternary storage formats; see C13 for why they can't hold Qwen2.5-0.5B's rows as they are.
- **The bf16-cast problem:** casting latent weights to bf16 before export reverts small updates. Tercel measured this (C12).

## 3 Method

### 3.1 Student

Surgery on the teacher checkpoint replaces q/k/v/o/gate/up/down with BitLinear: per-tensor absmean ternary weights and per-token int8 activations. It also inserts SubLN ([E10 protocol](../docs/experiments/E10-distill-full.md), [student.md](../docs/student.md)). Embeddings and the LM head stay high precision. The code is in `src/tercel/student/` (`surgery.py`, `bitlinear.py`, `losses.py`, `export.py`, `bf16_cast.py`, `fliprate.py`).

### 3.2 Losses

The original recipe followed BitDistill as written: CE + 1·LD + 1000·AD. LD was forward KL at τ = 5 with no τ² factor, and CE and LD applied only to LOSS targets (the FIM middle plus end token, and every L2R token). AD ran at the last layer (23) over a 1,024-token relation window centred on the FIM middle ([distill-efficiency.md](../docs/literature/distill-efficiency.md), [E10](../docs/experiments/E10-distill-full.md)). The KL/CE losses are fused and chunked, which is what lets the run fit on one 3090 (§4).

The repaired recipe **CB** ([D053](../docs/decisions.md)) changes three things:
- forward KL at **τ = 1**;
- **calibrated SubLN init** (scale per norm calibrated to the full-precision input RMS);
- **LD on context positions**, normalised separately from the middle.

AD stays at layer 23, with lr 1e-4 and a warmup-stable-decay (WSD) schedule with (1 − √t) decay.

### 3.3 Data

The data is AST-FIM on code, with about 7% abstain examples (the middle is empty where code is already complete; [C20](claims.md#c20)). Distillation used `distill-v2` (1.02B tokens; [D054](../docs/decisions.md)) after the D046 rebalance. Validation is the fixed v1 split (2,471 rows), so CE is comparable across E05–E24 ([E10](../docs/experiments/E10-distill-full.md)). Details are in [data.md](../docs/data.md).

### 3.4 Export

Latents are exported directly as ternary codes (no bf16 cast; C12). The llama.cpp fork stores 896-wide rows as TQ2\_0 + Q2\_0, with a Q8\_0 embedding ([C13](claims.md#c13), [D013](../docs/decisions.md#d013-ternary-storage-in-gguf-and-subln-as-optional-tensors-on-qwen2)). The fork is seven patches under `patches/llama.cpp/`: optional SubLN tensors, per-token int8 activations, the ternary converter, a full-vocabulary logits dump, and the int8 GEMM (0007).

## 4 Setup

- **Hardware:** training on one RTX 3090 (24 GB); deployment target an XPS 13 9310 / i7-1185G7, 4 threads ([E02](../docs/experiments/E02-latency.md), [C17](claims.md#c17), [C18](claims.md#c18)).
- **Baselines** ([E01](../docs/experiments/E01-baselines.md)): Qwen2.5-Coder-0.5B at bf16, Q8\_0 and Q4\_K\_M, and 1.5B at Q4\_K\_M. On the original CUDA harness, SAFIM avg(block, control, api) `infill` was bf16 40.69, Q8\_0 40.77, Q4\_K\_M 39.00 and 1.5B Q4\_K\_M 52.86. After D050 (see §8), the student's bar became stock Q4\_K\_M on the CPU fork: **39.53** (block 29.50, control 38.14, api 50.97; [C01](claims.md#c01)). Other Q4\_K\_M bars: own-repo-v2 EM 24.00 ([C02](claims.md#c02)), abstain-v2 unwanted rate 29.6% ([C03](claims.md#c03)), median time to suggestion 2,050 ms at the tercel preset of 8 chunks ([C04](claims.md#c04), [E02](../docs/experiments/E02-latency.md)).
- **Metrics:** SAFIM pass@1 `infill` as avg(b,c,a). "Fast SAFIM" is the fixed 910-item b/c/a subset (plus block\_v2) used for screens ([D031](../docs/decisions.md)). Other metrics: FIM and L2R validation CE, SAFIM-TF top1 (teacher-forced argmax accuracy on 450 SAFIM items; [E22](../docs/experiments/E22-ce-task-gap.md)), own-repo EM, the unwanted-suggestion rate, and parity KL relative to an fp32-vs-fp64 floor ([D033](../docs/decisions.md), [D035](../docs/decisions.md)).
- **Protocol:** quality evals ran on single-slot servers ([D027](../docs/decisions.md#d027-quality-evals-run-on-single-slot-servers-multi-slot-batching-breaks-greedy-determinism)). Paired comparisons used a paired item bootstrap, and after D050 both sides ran on the same backend.

## 5 Results: what works

### 5.1 Teacher fine-tune (C08, C19)

An AST-FIM bf16 fine-tune of Qwen2.5-Coder-0.5B at lr 5e-6 for 50M tokens beats the stock model on full SAFIM infill: **42.64 vs 40.69, +1.95 [+0.95, +2.95]**, paired over 17,720 items. Own-repo EM gains **+3.75 [+1.52, +5.98]** ([C08](claims.md#c08), [E05](../docs/experiments/E05-teacher-lr-sweep.md), [D040](../docs/decisions.md)). Standard-mode block and block\_v2 regress by −2.5 and −3.5. In the LR sweep, lower was better on every metric ([E05](../docs/experiments/E05-teacher-lr-sweep.md), D037). On the CPU fork the teacher scores 42.44 on full SAFIM, +2.90 [+1.60, +4.20] over stock on the same backend ([D054](../docs/decisions.md)).

Running the same fine-tune 10× longer makes it worse (**C19**). At 500M tokens it is −1.33 [−2.51, −0.16] against the 50M run, and L2R validation CE rises from 0.953 to 0.982, above stock's 0.951 from 100M on ([C19](claims.md#c19), [E06](../docs/experiments/E06-teacher-finetune.md)). The teacher therefore stayed at the 50M run (D039/D040). A second teacher trained on rebalanced abstain data was rejected ([E19](../docs/experiments/E19-teacher-v2.md), [D047](../docs/decisions.md)).

### 5.2 Abstention (C20, E18)

About 7% abstain examples teach the teacher to stay silent where code is complete. The unwanted-suggestion rate is **0.33% against 28.7%** for stock, and stock's floor is 12.7% at any stop-rule k. The effect holds on the cursor-only Hard split (0.0 vs 16.8%) ([C20](claims.md#c20), [E18](../docs/experiments/E18-abstain-artifact-check.md)). On 1,200 replayed editing states, useful suggestions rise +3.1 [+1.1, +5.2] and appropriate silence +8.6.

There is a cost. At just-finished line ends, useful suggestions fall to 4.2% against 41.7% (CLOSED-EOL). They come back after Enter (67.0% vs 49.0%), and a trailing space adds +10.0 unwanted. The E18 verdict was "mixed, not an artifact" ([D043](../docs/decisions.md)). Figure: [E18 stop-rule sweep](../figures/E18-stoprule-sweep.png).

### 5.3 Export and inference findings

- **C12, the bf16 cast reverts updates.** On stock-bf16 latents, casting before export reverts *every* code flip when total movement (steps·lr) is ≤ 1e-5. It reverts 27% at 3e-5 and 6.3% at 1e-4. Direct fp32 export keeps them all ([C12](claims.md#c12), [student.md](../docs/student.md#the-bf16-cast-study-claim-c12)).
- **C13, TQ2\_0/TQ1\_0 can't hold Qwen2.5-0.5B rows.** 896 isn't a multiple of 256, and stock `llama-quantize` silently falls back to Q4\_0, which isn't exact for ternary values. The fork stores these rows as TQ2\_0+Q2\_0 ([C13](claims.md#c13)). The resulting dummy-student GGUF with a Q8\_0 embedding is 249.6 MB, against 397.8 MB for Q4\_K\_M (0.63×). The pre-registered ~200 MB estimate didn't account for the embedding ([C05](claims.md#c05), partly supported).
- **C14, the parity noise floor.** A ternary student with per-token int8 activations disagrees with itself between fp32 and fp64 PyTorch. Right after surgery the disagreement is chaotic (top-1 0.436, KL 0.533). After 27 steps at lr 1e-4 it collapses (0.973 / 0.00047), then grows with training (KL 0.0015 at 21M, 0.0030 at 42M tokens) ([C14](claims.md#c14), [E16](../docs/experiments/E16-parity-noise-floor.md)). Figure: [E16 noise floor](../figures/E16-noise-floor.png).
- **C16, multi-slot serving isn't deterministic.** With 8 slots, 70–78% of raw outputs and 97.2–97.5% of pass/fail outcomes agree with 1 slot. One slot reproduces 1,060/1,060 ([C16](claims.md#c16), [D027](../docs/decisions.md#d027-quality-evals-run-on-single-slot-servers-multi-slot-batching-breaks-greedy-determinism)).

### 5.4 Parity (C06, E04, E16)

The absolute top-1 ≥ 99% criterion (D014) fails even for PyTorch against itself (floor 0.971). It was replaced by a relative bound: mean KL < 0.01 and ≤ 3× the same export's fp32-vs-fp64 KL ([D033](../docs/decisions.md), [D035](../docs/decisions.md)). For the E16 one-hour student (20 prompts), the deployment GGUF (Q8\_0 embedding) is at **KL 0.00266 = 1.78× the floor** (0.00150). With an F32 embedding it is 0.00191 = 1.28× ([C06](claims.md#c06), [E04](../docs/experiments/E04-parity.md)). Gate 0 passed ([E04](../docs/experiments/E04-parity.md), D034). The final-student re-check (E12) never ran. A 5-prompt smoke on the E20 SI student gave KL 0.0087 with no floor measured ([E20](../docs/experiments/E20-recipe-repair.md)), so parity for the repaired recipe is unverified.

### 5.5 Latency and kernels (C15, C17, C18, E17)

- **C15, prompt processing dominates editor latency at 0.5B.** In llama.vscode as shipped, medians were 2.57 s (Q4\_K\_M), 2.70 s (Q8\_0) and 3.02 s (bf16), with overlapping CIs ([C15](claims.md#c15), [E02](../docs/experiments/E02-latency.md)). Shrinking the ring buffer from 8 to 4 chunks cut the Q4\_K\_M median from 2.05 to 1.67 s at no measurable EM cost ([E15](../docs/experiments/E15-ring-chunks.md)).
- **C17, stock ternary kernels lose on prompts.** In the same session the ternary path reached pp 271 / 263 tok/s against Q4\_K\_M's 471 / 460 (−42%), while generating faster ([C17](claims.md#c17), [E17](../docs/experiments/E17-ternary-pp-kernels.md)).
- **C18, an int8 VNNI GEMM fixes it.** Patch 0007 gives pp512 **1,390 / 1,309 vs 471 / 460 tok/s (2.8–3.0×)** at 4 threads and 3.1–3.9× at 8. It is bit-identical to the per-row path on 200/200 prompts (AVX2), and the AVX-512 kernel passes 20/20 unit tests ([C18](claims.md#c18), [D036](../docs/decisions.md)). The laptop end-to-end AVX-512 logits comparison was still pending at wind-down.

The *deployment* half of the goal (a ternary file that is smaller and processes prompts faster than Q4\_K\_M on this CPU) was therefore in hand. What the student needed was the quality half. [INFERENCE] The end-to-end editor-latency claim C04 was never measured with a student.

### 5.6 Training memory (C07)

Full BitDistill (CE + LD + AD) with fused, chunked losses and a 1k relation window fits in **13.99 GiB reserved** at 2048×8 and 4096×4. It peaked at 16.4 GB in nvidia-smi over 30 minutes. Throughput was 5,490 tok/s, or 474M tokens/day ([C07](claims.md#c07), [E03](../docs/experiments/E03-throughput.md)). That number set the budget for everything below.

## 6 The distillation story

### 6.1 Sweeps at 50M tokens (E07, E08)

- **LR sweep** ([E07](../docs/experiments/E07-distill-lr-sweep.md), [D042](../docs/decisions.md)): 1e-4 was chosen, at FIM validation CE 4.544. 5e-5 tied at 4.549. Every arm was about 0 on fast SAFIM and own-repo at 50M. Diagnostic arms: no-AD 5.13, CE-only 5.22 ([experiments index](../docs/experiments/experiments-index.md)).
- **AD layer** ([C10](claims.md#c10), one seed): layers 14 / 19 / 21 / 23 gave 4.717 / 4.652 / 4.538 / 4.544, and no-AD 5.130. Later layers were better, and layer 23 was kept (21 and 23 tie within D044's 0.1 switch bar).

### 6.2 E10: 1B-token WSD run, stopped by rule at 600M (D048)

E10 was pre-registered with cooldown branches at 250M→300M and 500M→600M, plus a "hopeless curve" stop rule ([E10](../docs/experiments/E10-distill-full.md)). At the decayed points:

| Point | FIM val CE | Fast SAFIM avg(b,c,a) |
| --- | --- | --- |
| E10 300M (b250) | 2.644 | 2.73 |
| E10 600M (b500) | 2.491 | 4.40 |
| Teacher-v1 | 0.778 | 42.92 (GPU harness) |

Sources: [D048](../docs/decisions.md), [experiments index](../docs/experiments/experiments-index.md). Rule R2 fired: the predicted gap at 1B was 1.61 nats (above 0.5) and SAFIM was below 10. **Gate 1 fails on this recipe** ([D048](../docs/decisions.md)). On fast-SAFIM block the student hit the 128-token cap with loops on 127/300 items at 300M and 131/300 at 600M. The teacher did so on 7/300 ([distill-efficiency.md](../docs/literature/distill-efficiency.md)).

### 6.3 Diagnosis (D049)

Two literature reviews, each with measurements on our own runs, found three recipe defects ([D049](../docs/decisions.md), [ternary-convergence.md](../docs/literature/ternary-convergence.md), [distill-efficiency.md](../docs/literature/distill-efficiency.md)):

1. **LD was nearly inert.** At τ = 5 with no τ² factor, LD's gradient on the student logits was about **1/1,300 of CE's** (0.00045 vs 0.595, 12 validation rows, 600M checkpoint). At τ = 1 it would be about 0.6 of CE's ([E20](../docs/experiments/E20-recipe-repair.md)). The objective had in practice been CE + AD.
2. **Supervision was sparse.** A mean of 1,182 of 16,384 tokens per step carried a loss (**7.2%**), so E10's "600M tokens" were about 43M supervised positions ([ternary-convergence.md](../docs/literature/ternary-convergence.md) M1).
3. **SubLN at scale 1 broke the function.** Inserting SubLN at γ = 1 alone takes the full-precision student's FIM CE to 18.9. A calibrated scale gives 3.2 (4 validation rows) ([D049](../docs/decisions.md)).

Supporting observations: latent weight drift grew like √t (relative L1 0.67 / 0.98 / 1.00 at 250M / 500M / 600M, with 40% of codes changed). [INFERENCE in source] this looks like noise-dominated diffusion. The decay branches gained 0.42 and 0.34 nats over their stable checkpoints ([ternary-convergence.md](../docs/literature/ternary-convergence.md) M2). None of these defects was a code bug. τ = 5 and the SubLN init came from BitDistill as written and were never checked against the LLM temperature sweeps ([D049](../docs/decisions.md), corrections).

### 6.4 E20: recipe repair

**50M arms** (seed 0; control = E07 lr 1e-4 at 4.544; [E20](../docs/experiments/E20-recipe-repair.md), [D051](../docs/decisions.md)):

| Arm | Change | FIM val CE @50M | Verdict |
| --- | --- | --- | --- |
| T1 | τ = 1 | 4.468 | −0.076: below the 0.1 bar, not a win |
| LR | T1 + LD on context, separately normalised | 3.465 | win (−1.003 vs T1) |
| SI | T1 + calibrated SubLN init | 2.332 | win (−2.136 vs T1) |
| CB | LR + SI | **1.998** | win; prediction CB ≤ min(LR, SI) met |
| LC | context CE/LD at weight 0.2 | — | dropped before running (old SubLN init) |

SI's 50M fast SAFIM was only **1.66**, against 4.40 for E10 600M, despite its lower CE. That decoupling led D051 to add a second scale-up bar: fast SAFIM ≥ 10 at 300M.

**300M confirmation** (CB, distill-v2, E10's WSD path; [E20](../docs/experiments/E20-recipe-repair.md), [D053](../docs/decisions.md)):

| Tokens | FIM val CE | SAFIM-TF top1 | E10 FIM val CE at the same point |
| --- | --- | --- | --- |
| 100M | 2.179 | 0.530 | 3.584 |
| 200M | 1.999 | 0.536 | 3.188 |
| 250M (stable) | 1.923 | 0.567 | 3.062 |
| **300M (decayed)** | **1.622** | **0.637** | 2.644 |

| Fast SAFIM split | 300M CB | Teacher-v1 (CPU) | Δ vs teacher | E10 300M | Δ vs E10 |
| --- | --- | --- | --- | --- | --- |
| block | 6.33 | 30.00 | −23.67 [−28.74, −18.59] | 2.00 | +4.33 [+1.52, +7.14] |
| control | 13.00 | 42.33 | −29.33 [−35.34, −23.33] | 2.00 | +11.00 [+7.11, +14.89] |
| api | 17.42 | 56.13 | −38.71 [−44.64, −32.78] | 4.19 | +13.23 [+8.86, +17.59] |
| **avg(b,c,a)** | **12.25** | **42.82** | **−30.57 [−33.85, −27.29]** | 2.73 | **+9.52 [+7.36, +11.68]** |

Both bars passed: CE ≤ 2.49 and fast SAFIM ≥ 10. CB became the default recipe ([D053](../docs/decisions.md)). That is 4.5× E10's 300M SAFIM on the same data and schedule. The gap to the teacher is still about 30 points.

### 6.5 E21: decode-time checks (CPU, E10 600M student)

No decode setting helped ([E21](../docs/experiments/E21-decode-checks.md), [D050](../docs/decisions.md)):
- **Truncating** at the first repeated line changed fast SAFIM by −0.11 [−0.33, +0.11].
- **DRY 0.8** cut block loops from 131 to 62 for +0.33 [0, +1.00], and hurt the teacher and stock.
- **Repeat penalty 1.1** hurt all three models.
- **Own-repo suppression** of about 30% split into about 6.5% model silence and about 25% sampler silence (llama.cpp's `3·p_eog·n > p_txt` rule acting on a flat distribution). The suppressed suggestions were wrong anyway.
- **On-policy pre-check:** the loop-entry token fell outside the teacher's top 25 on only 1/128 items (the teacher endorses the student's loop entries), and the student leaves the teacher's top-1 at a median of token 1. Teacher-vetoed on-policy distillation (SKD) would not target the loops, so it was shelved.

### 6.6 E22: CE does not track the task; argmax top1 does

Teacher-forced breakdown ([E22](../docs/experiments/E22-ce-task-gap.md), [D052](../docs/decisions.md)):

| Model | val CE | SAFIM-TF top1 | Fast SAFIM |
| --- | --- | --- | --- |
| E10 300M | 2.725 | 0.510 | 2.73 |
| E10 600M | 2.581 | 0.553 | 4.40 |
| E20 SI 50M | 2.410 | 0.482 | 1.66 |

Every argmax-based proxy orders the three measured students the way SAFIM does. Mean CE, KL and entropy get the order wrong (three points, descriptive). The τ = 1 forward-KL student **hedges**: SI is wrong more often (43.6% vs 38.8% of validation positions) but by about 1 nat less per miss. In argmax terms the confirmation at 150M ties E10 600M, which is about **4× token efficiency, against about 12× in CE terms**. Greedy llama.cpp output follows the teacher-forced argmax chain on 99.1–99.6% of items, so top1 is a close stand-in for deployed output.

### 6.7 E23: objective arms, a null result

Five 50M decay branches (250M → 300M) from the confirmation's 250M mark were scored by SAFIM-TF top1, paired against a forward-KL control ([E23](../docs/experiments/E23-argmax-objective.md), [D055](../docs/decisions.md)):

| Arm | top1 | Δ vs ctrl [95% CI] | Val FIM CE |
| --- | --- | --- | --- |
| CTRL (fwd KL, τ = 1) | 0.638 | — | 1.623 |
| RKL | 0.643 | +0.005 [−0.002, +0.012] | 1.659 |
| SRKL 0.1 | 0.636 | −0.002 [−0.008, +0.003] | 1.758 |
| τ = 0.5 | 0.637 | −0.002 [−0.008, +0.005] | 1.962 |
| λ = 0.5 | 0.638 | −0.001 [−0.007, +0.006] | 1.683 |

No arm met the rule (≥ 0.01 with the interval above 0), and every arm raised CE. The pre-registered prediction that RKL/SRKL would add 0.01–0.03 was refuted. Fast SAFIM agrees: CTRL 11.39 and RKL 11.39, Δ +0.00 [−1.70, +1.70]. CTRL against the original confirmation is −0.86 [−2.55, +0.83], which shows the run-to-run spread between two near-identical runs. Differences under about 1–2 points can't be resolved on 910 items ([E23](../docs/experiments/E23-argmax-objective.md)). The control reproduced the confirmation's decay (val FIM CE 1.6227 vs 1.6223).

### 6.8 E24: the 1B curve, stopped early

E24 continued CB from the confirmation's stable 250M state toward 1B tokens. It planned decayed points at 500M (branch from a 450M mark) and 1B, plus a pre-registered decision rule for any 10B request ([E24](../docs/experiments/E24-cb-1b-curve.md), [D054](../docs/decisions.md)). Main started 2026-12-30 04:53 (`runs/e24/driver.log`). Stable-phase validation lines (`runs/e24/main.train.log`, `^val step`; 16,384 tokens per step):

| Tokens (step) | FIM val CE | Val FIM top1 | Source |
| --- | --- | --- | --- |
| 250M (15,260; the start state) | 1.923 | — | [E20](../docs/experiments/E20-recipe-repair.md) |
| 300M (18,312) | 1.876 | 0.653 | `runs/e24/main.train.log` |
| 350M (21,364) | 1.839 | 0.658 | `runs/e24/main.train.log` |
| 400M (24,416) | 1.805 | 0.660 | `runs/e24/main.train.log` |
| 450M (27,468; the b450 mark) | 1.774 | 0.666 | `runs/e24/main.train.log` |

Main stopped at its 450M save (`runs/e24/STOP`, D056), so the b450 decay never ran and **no decayed point (500M or 1B) exists**. Stable-phase numbers can't be compared with decayed ones ([D053](../docs/decisions.md) calibration note): the confirmation's 50M decay alone moved FIM CE from 1.923 to 1.622 and top1 from 0.567 to 0.637 ([E20](../docs/experiments/E20-recipe-repair.md)). The stable curve fell 0.047, 0.037, 0.034 and 0.031 nats per 50M over 250M → 450M, so it was still falling but more slowly. [INFERENCE] That says nothing about whether fast SAFIM would have moved from 12 toward 39.5. Against the E24 rule, the 10B question stays unanswered.

## 7 Why it fell short

1. **Token budget, by one to two orders of magnitude** [INFERENCE from the literature]. The published conversions of pretrained models to ternary use about 10B tokens (BitDistill's continued pretraining, the HF blog, Tequila) up to about 30B (ParetoQ saturation), all counted as all-token training ([ternary-convergence.md](../docs/literature/ternary-convergence.md)). Our runs were 0.3–0.6B processed tokens. Under the original recipe that was about 43M supervised positions. The review estimates that reaching the fast-recovery plateau takes about 0.5–4B supervised positions, which is 1–10 days on the 3090 with all-position KD and 12–90 days at the 7.2% density ([ternary-convergence.md](../docs/literature/ternary-convergence.md)). Recipe CB added context LD, which raised density, but its total budget was still 0.3–0.45B tokens.
2. **Qwen is extremely overtrained.** Qwen2.5-0.5B saw about 5.5T tokens, about 36,000 tokens/param. In the TernaryLLM comparison the ternary gap grows with tokens/param (OPT Δ0.24–0.37 vs LLaMA-3-8B Δ0.61) ([ternary-convergence.md](../docs/literature/ternary-convergence.md)). [INFERENCE in source] Tercel sits at the far end of that trend.
3. **Most measurable gains came from LR decay, not the stable phase.** The decays gained 0.42 / 0.34 nats in E10 and 0.30 nats with +0.070 top1 in the confirmation. The confirmation's +0.070 top1 from decay was more than the whole stable stretch from 100M to 250M (+0.037) ([E20](../docs/experiments/E20-recipe-repair.md), [E23](../docs/experiments/E23-argmax-objective.md)). [INFERENCE] Screens on stable checkpoints therefore understate the end state, and decayed points cost an extra 50M tokens each, which compounds the budget problem.
4. **Lowering CE didn't make the student right more often.** Recipe changes that cut CE by large factors moved argmax accuracy much less (E22: 12× vs 4×). Loss shape didn't move argmax at all (E23). [INFERENCE] At 0.5B and this budget, top1 after decay looks set by tokens and schedule, not by the objective.
5. **Capacity.** The plan named a 0.5B ceiling, with the embedding table at about 28% of parameters, as a risk ([outline](outline.md) §9). This was not tested separately. E14 (1.5B teacher) never ran.

## 8 Methodology lessons

- **Single-slot determinism.** Batched llama-server serving changes about a quarter of greedy SAFIM completions and flips about 2.5% of pass/fail outcomes. At a ±2-point resolution, evals must run on one slot ([C16](claims.md#c16), [D027](../docs/decisions.md#d027-quality-evals-run-on-single-slot-servers-multi-slot-batching-breaks-greedy-determinism)).
- **Pair within one backend.** Stock Q4\_K\_M raw outputs differ between CUDA and CPU on about 1/3 of fast-SAFIM block items (198/300 match), while the teacher matches 287/300 ([D050](../docs/decisions.md), [E21](../docs/experiments/E21-decode-checks.md)). The student bar moved from 39.00 (CUDA) to 39.53 (CPU fork) ([D054](../docs/decisions.md)). Earlier mixed-backend tables stand as recorded but must not be cited as paired comparisons.
- **CE isn't the task metric.** Screen with an argmax proxy (SAFIM-TF top1) that has been checked against real decoding (99%+ agreement), and keep CE as a diagnostic ([D052](../docs/decisions.md)).
- **Stable vs decayed.** A screen on a stable checkpoint doesn't predict the decayed model. The 150M stable top1 screen predicted about 4.4 fast SAFIM, and the decayed 300M scored 12.25 ([E20](../docs/experiments/E20-recipe-repair.md), [D053](../docs/decisions.md)). Compare only decayed points, or branches from the same mark with a same-mark control ([E23](../docs/experiments/E23-argmax-objective.md)).
- **Pipeline bugs cost GPU time.** The first E23 driver waited for `status == "ok"`, but the trainer writes `"done"`, so the 3090 sat idle from the end of the confirmation (12-27 evening) until 12-29 13:37 ([D054](../docs/decisions.md)). Earlier, killing a queue's parent shell killed CB's trainer during its final save and lost its 50M export. The rule since then is to stop queues with flag files ([D051](../docs/decisions.md)). [INFERENCE] On a one-GPU budget, about 1.5 idle days was a material fraction of the total.
- **Pre-registration and stop rules worked.** E10's pre-registered stop rule ended a doomed run at 600M instead of 1B ([D048](../docs/decisions.md)). E20's adoption rules and amendments were fixed before results ([E20](../docs/experiments/E20-recipe-repair.md)). E23's null result is credible because its bar was fixed in advance ([D055](../docs/decisions.md)). Refuted predictions are recorded: the T1 ≤ 4.44 prediction, the RKL top1 gain, and E22's underprediction.
- **Check inherited hyperparameters.** τ = 5 and the SubLN init were copied from a paper that never ablated them, for a different regime ([D049](../docs/decisions.md)). Cheap probes (gradient ratio, init CE, supervision density) found all three defects in CPU-minutes ([ternary-convergence.md](../docs/literature/ternary-convergence.md) §0).

## 9 Limitations

- No student was ever evaluated on full SAFIM, own-repo, abstain, editor latency or real use. E12 and E13 never ran, so C01–C04 and C09 stay `hypothesis` in the [ledger](claims.md). The negative verdict rests on fast SAFIM (910 items) and the size of the gap (about 30 points against 39.53).
- C10 (AD layer) is one seed at 50M under the old recipe. AD's measured value was taken next to an inert LD and was not re-measured under CB.
- C18's laptop AVX-512 end-to-end logits check is pending. Parity for CB students is only a 5-prompt smoke test.
- Possible SAFIM contamination of Qwen's pretraining was not ruled out (plan risk). There was one target CPU.
- E24 has no decayed point, so the token-scaling curve for CB has a single decayed point (300M).

## 10 Artifacts

- **Code (public repo):** data `src/tercel/data/`, student surgery/losses/export `src/tercel/student/`, trainer and drivers `src/tercel/train/` (`distill.py`, `e10.sh`, `e23.sh`, `e24.sh`, `snapshot_mark.py`), evals `src/tercel/eval/` (`safim_fast.py`, `ce_breakdown.py`, `decode_checks.py`, `e18.py`, `latency.py`).
- **llama.cpp fork:** `patches/llama.cpp/0001–0007` (SubLN tensors, per-token int8 activations, TQ2\_0+Q2\_0 converter, logits dump, int8 VNNI GEMM). Design notes are in [llama-cpp-design.md](../docs/llama-cpp-design.md). SAFIM harness patches are in `patches/safim/`.
- **Configs:** `configs/` (for example `train_e20_confirm.toml`, `train_e24_main.toml`, `train_e24_b450.toml`).
- **Not released:** `runs/`, checkpoints and student weights. No student met the bar, so no weights were published.

## 11 What continuing would take

- **The E24 decision rule** ([E24](../docs/experiments/E24-cb-1b-curve.md)) still applies. Finish main to the 450M mark, run b450 (decay to 500M), continue to 1B with its decay, and measure fast SAFIM at each decayed point. If 1B beats 500M with an interval above 0, fit the three decayed points (300M, 500M, 1B) and size a 10B request on that fit. If the 500M → 1B gain is indistinguishable from 0, request no 10B run on this recipe and go back to recipe work. [INFERENCE] At about 45 h of 3090 time the 1B point is cheap. The 10B question is not.
- **Untested levers from the reviews:** lower stable LR or larger batch for long horizons, a λ-ramp of quantization, per-channel scales, data reuse with re-drawn FIM cuts, and on-policy distillation later, after off-policy KD has given support ([ternary-convergence.md](../docs/literature/ternary-convergence.md), [distill-efficiency.md](../docs/literature/distill-efficiency.md)). Loss shape is the one lever ruled out ([D055](../docs/decisions.md)).
- **Compute:** grant drafts exist for Templar and Lambda (`docs/grants/templar.md`, `docs/grants/lambda.md`) and were updated with E20 (D054). **Neither was submitted.** The cloud budget stayed at $0 throughout ([D054](../docs/decisions.md)).

## Appendix: claim status at wind-down

From the [claims ledger](claims.md), as of this report:
- **Supported:** C06, C07, C08, C10 (one seed), C12, C13, C14, C15, C16, C17, C18, C19, C20 (with scope), and the wind-down additions C21 (recipe defects and their repair), C22 (CE does not rank students by task quality; argmax top1 does), C23 (objective shape does not change argmax accuracy at 300M) and C24 (CPU and CUDA backends must not be mixed in paired comparisons).
- **Partly supported:** C05.
- **Not met within the budget run:** C01 (best student 12.25 fast SAFIM against the 39.53 bar).
- **Refuted at the budgets run (≤ 600M tokens):** C09.
- **Untested (E12 never ran):** C02, C03, C04.
- **Open:** C11 (E09 folded into E20, LC arm dropped).

## Appendix: timeline

| Date (2026) | Event | Record |
| --- | --- | --- |
| 12-20 | Plan pre-registered; claims C01–C12 written | [plan](../docs/plan.md), [claims](claims.md) |
| 12-22 | Training memory and throughput fixed (13.99 GiB, 474M tokens/day) | [E03](../docs/experiments/E03-throughput.md) |
| 12-23 | Baselines done; Gate 0 passed with the relative parity bound; int8 GEMM adopted | [E01](../docs/experiments/E01-baselines.md), [E04](../docs/experiments/E04-parity.md), [D036](../docs/decisions.md) |
| 12-24 | Teacher chosen (E05 50M run); E10 protocol and stop rule fixed before training | [D040](../docs/decisions.md), [E10](../docs/experiments/E10-distill-full.md) |
| 12-26 09:03 | E10 stop rule fires at 600M; Gate 1 fails | [D048](../docs/decisions.md) |
| 12-26 ~10:00 | Recipe defects found; E20 and E21 launched | [D049](../docs/decisions.md) |
| 12-26 ~23:00 | CB wins the 50M arms; 300M confirmation starts | [D051](../docs/decisions.md) |
| 12-27 | CE/task gap explained; CB adopted at 300M (fast SAFIM 12.25) | [D052](../docs/decisions.md), [D053](../docs/decisions.md) |
| 12-27 → 12-29 13:37 | 3090 idle because of the driver status-string bug | [D054](../docs/decisions.md) |
| 12-29 | Owner: scale on the 3090 only, $0 cloud; 1B curve after E23 | [D054](../docs/decisions.md) |
| 12-30 04:53 | E23 done (null result); E24 main starts | [D055](../docs/decisions.md), `runs/e24/driver.log` |
| 12-30 | Project wound down; E24 stopped at its 450M stable save, before any decayed point | D056, `runs/e24/main.train.log` |
