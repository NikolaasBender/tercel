# Literature: getting small LMs to ternary — token budgets, convergence tricks, and what they mean for E10

Written 2026-12-26 (LitTernaryRecipe), after E10 stopped at 600M (D048). Scope: how others take ≤3B models (ideally ~0.5B) to ternary / 1.58-bit, with the focus on **sample efficiency**: how many tokens the ternary phase used, how much quality came back, and which tricks sped it up. This extends [forgetting-and-ternary.md](forgetting-and-ternary.md) (Topic B there: BitNet b1.58, 2B4T, BitDistill, ParetoQ, Spectra, Scaling laws for precision, Nielsen et al., BitCPM4, Ouyang et al., BitNet a4.8, bitnet.cpp). Facts already recorded there are only summarised here; new facts carry their own citation.

Conventions: every quantitative claim from a paper names the model, tokens and bits. "All-token" means every position is a training target (standard LM loss). `[INFERENCE]` marks my reasoning, not a measurement. Sources were opened (arXiv HTML full text unless noted); figure readings are approximate and say so.

---

## 0. Four measurements made for this review (our own runs, 2026-12-26)

These were cheap (CPU, minutes) and change how the literature applies to us, so they come first. Scripts were throwaway (not committed); the numbers can be reproduced from the files named.

### M1. E10 supervises only ~7% of the tokens it processes

`runs/e10-tv1/main/train.jsonl`, 33,080 steps (0 → 542M tokens): `n_targets` per 16,384-token step has mean **1,182** and median **649**, i.e. **7.2%** of processed tokens carry CE and LD (the LOSS flag: FIM middle + end token, every token of L2R examples; [data.md](../data.md)). Total supervised positions by 542M processed tokens: **39.1M**. So E10's "600M tokens" is about **43M supervised positions** `[INFERENCE: linear extrapolation of the 542M count]`. The validation split has the same density (683,633 targets in 2,471 × 4,096 = 10.1M tokens, 6.8%).

Every budget in the table below counts all-token training (each position is a target). **Comparing E10's 0.6B to ParetoQ's 30B or the HF blog's 10B overstates our budget by about 14×.** In supervised positions E10 sits between Malik et al.'s 72M-token QAT run (general knowledge collapses; [forgetting-and-ternary.md](forgetting-and-ternary.md) "lower-confidence preprints") and nothing.

### M2. The latent weights have diffused about as far as their own size

ParetoQ's diagnostic (`‖W−W0‖₁/‖W0‖₁`, their Fig. 4) on the 168 ternary linears, W0 = teacher-v1 (`checkpoints/teacher-0.5b-sft`), W = fp32 latents from the trainer state:

| checkpoint | L1 relative change | codes ≠ init codes | note |
| --- | --- | --- | --- |
| main mark 250M (stable LR) | 0.669 | 32.4% | |
| main mark 500M (stable LR) | 0.975 | 39.7% | |
| b500, 600M (decayed) | 0.996 | 40.1% | per type: q 1.10, k 0.90, v 1.32, o 1.33, gate 0.89, up 0.97, down 1.05 |

- Absmean scales grew 1.36× (gate) to 1.88× (v) over init (weight decay is 0). Init absmeans are 0.013–0.019 per tensor type.
- ParetoQ reports **~40%** L1 change for ternary after **30B** tokens at lr 2e-5. E10 moved its latents **~2.5× further in ~1/50 of the tokens** (1/700 in supervised positions).
- **The change grows like √t, not t:** 0.975 / 0.669 = 1.46 for a 2× step count (√2 = 1.41; directed drift would give 2).
- An Adam random walk at lr 1e-4 over the 30,518 stable steps has per-weight displacement ≈ lr·√steps = 0.0175 `[INFERENCE: Adam's normalised step is ≈ lr per weight when gradient signs are inconsistent]`, the same size as the init absmeans (0.013–0.019).
- **Reading** `[INFERENCE]`: at lr 1e-4 with ~650 supervised positions per step, the latent updates are dominated by gradient noise. The pretrained information in the latents is being washed out, so E10 behaves closer to "ternary from scratch" than to "ternary fine-tuning". This is a recipe problem (LR × supervision density), not a code bug. Two consistent observations from E10: the decay branches gained **0.42 nats** (250→300M) and **0.34 nats** (500→600M) over the stable checkpoint, which is what a noise-dominated stable phase looks like ([Hägele et al. 2024](https://arxiv.org/abs/2405.18392); [Wen et al. 2024](https://arxiv.org/abs/2410.05192)); and the local power-law exponent of the stable gap keeps falling (M4).

### M3. Where the surgery student's CE 16.8 comes from (init decomposition)

CPU fp32, teacher-v1, **4 validation rows (0, 400, 800, 1200; 249 targets)**: a small sample, so read the orders of magnitude, not the decimals. Same forward call as the trainer (packed rows, position-id reset). Quantizers as in `bitlinear.py`, except for the per-row and per-group variants.

| configuration | FIM CE | L2R CE |
| --- | --- | --- |
| teacher, FP | 1.107 | 0.979 |
| surgery model with SubLN bypassed and quantization off (sanity) | 1.107 | 0.979 (identical) |
| FP weights + **SubLN γ = 1** (as in surgery), no quantization | **18.94** | 16.80 |
| FP weights + SubLN γ = 1 + A8 | 18.81 | 16.81 |
| ternary per-tensor, **no SubLN**, A16 | 16.64 | 15.61 |
| ternary per-tensor + SubLN γ = 1 + A8 (**= surgery**; full val gave 16.84) | 16.65 | 16.17 |
| ternary per-row + SubLN γ = 1 + A8 | 15.21 | 16.40 |
| ternary per-group-64 + SubLN γ = 1 + A8 | 16.47 | 17.70 |
| FP weights + **SubLN γ = calibrated** (scalar = mean per-token RMS of the FP input, per norm) | **3.21** | 1.89 |
| ternary per-tensor + SubLN γ = calibrated + A8 | 14.27 | 13.03 |
| ternary per-row + SubLN γ = calibrated + A8 | 15.14 | 15.42 |

- **SubLN inserted with γ = 1 destroys the FP model by itself** (CE 18.9, worse than uniform). The inputs it normalises are far from RMS 1: the o_proj input RMS is 0.023 / 0.38 / 0.87 at layers 0 / 12 / 23, and the down_proj input RMS is 0.10 / 0.15 / 1.31. Layer 0's attention output is therefore scaled up ~44×. A calibrated scalar γ removes most of this (CE 3.2). The remaining ~2 nats on FIM is the per-token magnitude that RMS normalisation discards.
- **Ternarization destroys it independently** (16.6 with no SubLN at all), as in the HF blog. Scale granularity (per-row, per-group-64) does not rescue the init (15.2–17.7), also as in the HF blog.
- **A8 per-token activations cost nothing measurable at init** (18.94 → 18.81).
- **Consequence** `[INFERENCE]`: any "gradual quantization" (λ-ramp) start is meaningless with γ = 1 SubLN, because at λ = 0 the model is already at CE 18.9. With calibrated γ, λ = 0 starts at CE ~3.2 / 1.9. That makes a λ-ramp a real function-preserving start, which the HF blog's runs had (their λ = 0 loss was ≈2) and ours never did.

### M4. Curve shape of E10

Stable-phase FIM val CE (`runs/e10-tv1/main/val.jsonl`), gap to teacher-v1 (0.778): 100M 2.806, 200M 2.410, 250M 2.284, 300M 2.219, 400M 2.116, 500M 2.054, 539M 2.032. Decayed: 300M 1.866, 600M 1.713.

- Local exponent of gap ∝ D^−α between consecutive stable points: 0.219 (100→200M), 0.188 (200→400M), 0.153 (250→500M), 0.135 (400→539M). **The curve is flattening.**
- A power law with a floor fitted to the seven stable points, gap = c + a·D^−α, gives c = **1.55 nats**, α = 0.57; it predicts a stable-phase gap of 1.64 at 10B. A pure power law on the same points gives α = 0.19 and 1.13 at 10B. The decayed two-point fit (Main's number) gives α = 0.123 and **1.21 nats at 10B**. Five to seven points cannot separate these forms `[INFERENCE]`, but the falling local exponent favours a floor: **the recipe as run is heading for a gap well above 1 nat, not towards the teacher.**
- See §2, "Does the published evidence say our curve should bend faster", for the comparison with published curves.

---

## 1. Paper table

"Recovery" compares the ternary model with its own full-precision (FP) counterpart on the paper's metric. Δnats = ln(ternary ppl / FP ppl), my arithmetic.

| Paper | Size(s) | Init | Ternary-phase tokens | Recovery vs FP | Tricks (init, quantizer, LR, WD, optimizer, kept high-precision, distillation) | Link |
| --- | --- | --- | --- | --- | --- | --- |
| **BitDistill** (Wu et al., 2025, preprint) | Qwen3 0.6/1.7/4B; Qwen2.5-0.5B; Gemma3-1B | FP checkpoint | Stage 2 (CT): **10B** FALCON tokens, all-token CE. Stage 3: task data, seq 512, batch 32, LR and epochs by greedy search (token count not stated) | Qwen3-0.6B MNLI 88.17 vs FP-SFT 88.01; CNNDM BLEU 14.41 vs 13.98, ROUGE-2 17.47 vs 17.77. Qwen2.5-0.5B MNLI 79.98 vs 79.91 (BitNet-SFT 60.80) | SubLN; per-tensor absmean W, per-token absmax A8; LD τ=5 (λ=1 summ., 10 cls.); single-layer MiniLM AD (γ=1e3/1e5); FP teacher = task-SFT model. Block/GPTQ/AWQ-initialised ternary +0.06/−0.12/+0.08 MNLI (Table 4). Emb/head FP | [arXiv 2510.13998](https://arxiv.org/abs/2510.13998) |
| **BitNet b1.58** (Ma et al., 2024, preprint) | 700M–3.9B | scratch | 100B | 700M ppl 12.87 vs 12.33 (0.043 nats); parity from 3B | absmean W, A8; emb FP | [2402.17764](https://arxiv.org/abs/2402.17764) |
| **BitNet b1.58 2B4T** (Ma et al., 2025, tech report) | 2B | scratch | 4T | Instruct, MMLU/GSM8K/IFEval avg 55.01 vs Qwen2.5-1.5B-Instruct bf16 55.72 (GPTQ-int4 52.15, AWQ-int4 51.17) | two-stage LR (high peak, then abrupt drop + cosine "cooldown"); WD cosine to 0.1 then 0; SFT needs larger LR and more epochs than FP; per-token A8; squared ReLU; numeric LR not published | [2504.12285](https://arxiv.org/abs/2504.12285) |
| **ParetoQ** (Liu et al., NeurIPS 2025) | MobileLLM 125M–1.5B; LLaMA-3 3B/8B | FP checkpoint | **30B** (120k iters, 16 GPU × batch 8); ternary "saturates around 30B", 3/4-bit around 10B. Budget split at 125M/100B: best at ~90% FP + ~10% QAT | Wiki2 ppl: 125M 19.8 vs 14.9 (Δ0.28); 350M 14.4 vs 10.4 (Δ0.33); 600M 11.4 vs 9.0 (Δ0.24); 1B 10.0 vs 8.0 (Δ0.22). 0-shot avg 600M 55.5 vs 58.2; 1B 58.5 vs 62.1 | SEQ: learnable per-channel scale, balanced levels; weight-only (activations 16-bit); AdamW, WD 0, lr 2e-5, cosine to 0; emb/head unquantized. ~40% L1 weight change ("reconstruction") | [2502.02631](https://arxiv.org/abs/2502.02631) |
| **HF blog: Fine-tuning LLMs to 1.58bit** (Mekkouri et al., Sept 2024, grey) | Llama3-8B-Instruct; SmolLM-135M | FP checkpoint | **10B** FineWeb-edu (5k steps × 2M-token batch); a 100B continuation | Wiki ppl 12.2 after 10B; 100B run "still lagged" Llama3-8B on average | λ-warmup `x + λ·(q(x)−x).detach()` on W and A, λ = min(step/1000, 1); lr 1e-4 "crucial"; per-tensor absmean (per-row/per-column and outlier-mean scales gave "no big improvements"); start loss ≈13 for both Llama3 and random init; group size 2 still ≈11; exponential/sigmoid λ schedules no better; **warmup gave no gain for SmolLM-135M** | [blog](https://huggingface.co/blog/1_58_llm_extreme_quantization) |
| **Continual QAT 16→1.58** (Nielsen et al., 2025, preprint) | OLMo-1B config | 16-bit at 2K/4K/6K steps of the same run | 10k steps × 4M batch (~42B total), switch at 2K best | final loss 3.088 (switch at 2K) vs 2.95 (16-bit) vs 3.15 (all-ternary): Δ0.14 | ~100-step loss spike after switch; λ phase-in and optimizer-state retention damp the spike but "no lasting impact"; their 16-bit model is undertrained (8B tokens) | [2502.11895](https://arxiv.org/abs/2502.11895) |
| **Spectra / TriLM** (Kaushal et al., ICLR 2025) | 99M–3.9B | scratch | 300B | Val-loss fit L = A·N^−0.26 + ε, TriLM A=185, ε=1.76; FloatLM A=159, ε=1.67 → at N=0.5B gap ≈ 0.23 nats (my arithmetic) | TriLM peak LR ~6× FloatLM; halve LR at the midpoint, WD off at 2/3; per-tensor scale; emb/head half precision | [2407.12327](https://arxiv.org/abs/2407.12327) |
| **Tequila** (Huang et al., ICLR 2026) | LLaMA-3.2-1B/3B | FP checkpoint | **10B** UltraFineWeb, constant lr 1e-4, seq 1024, group 128 | 1B 6-task avg: BF16 0.502, absmean 0.445, Tequila 0.471. 3B: 0.580 / 0.510 / 0.530. Granularity (1B, Tequila): per-tensor 0.463, per-channel 0.471, per-group 0.471 | dead-zone weights reactivated as an input-independent bias λΣw_i (λ=1e-3), precomputed at inference. Learnable quantizers (LSQ/SEQ/DLT) **underperform static absmean at 10B**: ParetoQ's SEQ 0.370 vs absmean 0.445 on 1B. Training-loss curve (Fig. 3, read off the figure): absmean ≈1.5 vs Tequila ≈1.45 at 10k steps; both near their plateau by ~4k steps | [2509.23809](https://arxiv.org/abs/2509.23809) |
| **TernaryLLM** (Chen et al., preprint) | OPT 125M–6.7B; LLaMA-1/2/3 7–8B | FP checkpoint | 10k steps, batch 16, RedPajama (sequence length not stated in what I read) | Wiki2: OPT-125M 39.92 vs 27.65 (Δ0.37); OPT-1.3B 18.51 vs 14.63 (Δ0.24); LLaMA-1-7B 7.46 vs 5.68 (Δ0.27); **LLaMA-3-8B 11.2 vs 6.1 (Δ0.61)** | DLT: learnable per-channel scale and shift; OFF: cosine feature KD on hidden states + logit KD (logit KD alone: LLaMA-1-7B 9.98→9.84); weight-only; AdamW WD 0, lr 5e-5–1e-4, cosine to 0.1×, 500 warmup | [2406.07177](https://arxiv.org/abs/2406.07177) |
| **DB-LLM** (Chen et al., 2024, preprint) | LLaMA-1/2 7B–65B | FP checkpoint | 20k data-free samples, 1 epoch, batch 2, lr 1e-5 | 2-bit (dual binarization), LLaMA-1-7B Wiki2 7.23 vs 5.68 | Deviation-aware distillation: re-weight KD by teacher/student entropy (ambiguous tokens) | [2402.11960](https://arxiv.org/abs/2402.11960) |
| **OneBit** (Xu et al., 2024, preprint) | OPT-1.3B/2.7B; LLaMA/LLaMA2 7–13B | SVID (sign × rank-1 value vectors from NMF) | 132k teacher-generated 2048-token sequences, KD | 1-bit, W1A16 | SVID init "improve[s] the model performance and convergence speed"; KD = logit CE + hidden-state MSE; Adam β2 0.98, lr 1e-4–4e-4 | [2402.11295](https://arxiv.org/abs/2402.11295) |
| **PT-BitNet** (Neural Networks 191, 2025) | up to 70B | FP, post-training | PTQ (no QAT) | — | ternary PTQ; **abstract only, full text paywalled, not read** | [doi](https://doi.org/10.1016/j.neunet.2025.107855) |
| **CAT-Q** (2026, preprint) | Qwen3 1.7B–235B, LLaMA-2 | FP, post-training | 512 × 2048 calibration tokens (~1M) | Qwen3-1.7B W1.58A8 avg 50.72 vs FP 61.42 (5 tasks); claims ≥ BitNet v1/v2 trained on 100B | learnable modulation of mean/scale/threshold, softened→hard ternarization, sliding-layer output reconstruction; group 128; runs in llama.cpp TQ1_0/TQ2_0 | [2606.26650](https://arxiv.org/abs/2606.26650) |
| **Falcon-Edge** (TII, May 2025, blog) | 1B, 3B | scratch | ~1.5T, WSD | — (leaderboard comparisons) | releases the bf16 latents ("universal": usable as a bf16 model) and a **pre-quantized** checkpoint for ternary fine-tuning (`onebitllms`) | [blog](https://huggingface.co/blog/tiiuae/falcon-edge) |
| **Compute-optimal QAT** (Dremov et al., ICLR 2026) | 86M–2.2B | FP phase of the same run | sweeps of D_fp/D_qat | 1/2/4/6-bit (no ternary) | optimal QAT fraction **grows** with tokens-per-parameter-byte (contradicts ParetoQ's fixed 10%); fused QAT + LR cooldown saves compute; 2-bit fit has QAT penalty ∝ S_qat^−0.03 (pure) and S_fp^−0.46·S_qat^−0.26 (interaction) | [2509.22935](https://arxiv.org/abs/2509.22935) |
| Scaling laws for precision (Kumar et al.); Low-bit favors undertrained LLMs (Ouyang et al.) | ≤1.7B; Pythia 160M–12B | — | — | PTQ damage grows with D/N (Ouyang: Δ ∝ D^0.525/(N^0.226 P^5.5)); BitNet replication falls behind bf16 later in training | see [forgetting-and-ternary.md](forgetting-and-ternary.md) B6/B9 | [2411.04330](https://arxiv.org/abs/2411.04330), [2411.17691](https://arxiv.org/abs/2411.17691) |
| BitNet a4.8 (Wang et al.) | 7B | — | — | — | outlier channels at o_proj/down_proj inputs | [2411.04965](https://arxiv.org/abs/2411.04965) |
| Scaling optimal LR across token horizons (Bjorck et al., ICLR 2025) | 50M–2.7B, FP pretraining | — | — | — | optimal LR ∝ D^−0.32: LR*(D2) ≈ LR*(D1)·(D2/D1)^−0.32 | [2409.19913](https://arxiv.org/abs/2409.19913) |
| Overcoming oscillations in QAT (Nagel et al., ICML 2022) | CNNs, 3/4-bit | — | — | — | latent weights oscillate across bin edges; oscillation dampening and iterative freezing (abstract read only) | [2203.11086](https://arxiv.org/abs/2203.11086) |

### Notes the table can't hold

- **BitDistill code.** `microsoft/BitNet/tree/main/bitdistill` returns 404 (Main, 2026-12-26). The code exists only in **open, unmerged PR #382** ([link](https://github.com/microsoft/BitNet/pull/382), head `yushuiwx/BitNet@bc5f850`, last update 2026-03-14). Its README ([raw, at that commit](https://raw.githubusercontent.com/microsoft/BitNet/bc5f85017df1883f8238805e13a13a02626e0b25/bitdistill/README.md)) documents only task-SFT launchers (`ds-exp-run-sft-baseline.sh`, `ds-exp-run-sft-bitdistill.sh` with lr, teacher, β, MiniLM weight and layer) built on LLaMA-Factory. I found no Stage-2 (continued pre-training) script or hyperparameters, and `bitdistill/qwen3-exp.sh` at that commit returned 404 to a raw fetch. So **Stage 2's LR, schedule and batch remain unpublished.** [ad-layer.md](ad-layer.md) links the dead `tree/main` URL; its "released script" facts come from this PR branch.
- **BitDistill's Stage 3 is small, and its metrics are forgiving.** Without CT, distillation alone already gives CNNDM BLEU 13.70 vs FP 13.98 (Table 5), and plain BitNet-SFT keeps 88% of FP's ROUGE average (24.15 vs 27.58). ROUGE and accuracy saturate; exact-match code infill does not. Parity on CNNDM tells us little about SAFIM `[INFERENCE]`.
- **The init is destroyed for everyone.** The HF blog's start loss ≈13 for both Llama3-8B and random init, and still ≈11 at group size 2, matches our surgery student at FIM CE 16.8 (above uniform, ln 151,936 = 11.9). The pretrained information survives only in the **latents**, and only as long as the optimizer doesn't diffuse them away (M2).
- **Heavily trained bases degrade most.** TernaryLLM: Δ0.24–0.37 nats on OPT (≈140–1,400 tokens/param), but Δ0.61 on LLaMA-3-8B (15T, ≈1,900 tokens/param). Qwen2.5-0.5B is at ≈36,000 tokens/param. That is the Ouyang/Kumar prediction; tercel is at its extreme.

---

## 2. Answers for tercel

### (1) What token budget does the literature suggest to approach the FP teacher?

What is measured, in all-token (supervised) tokens:

| Phase | Evidence |
| --- | --- |
| Fast recovery after the switch | Nielsen: spike over ~100 steps × 4M = **~0.4B**. HF 8B: loss from ~9.7 to ~2.8 within ~700 steps × 2M ≈ **1.4B**, plateau entry by ~2k steps (read off their FineWeb-edu figure; λ ramp confounds it). Tequila 1B: near-plateau by ~4k steps × ~1M ≈ **4B** (figure; tokens/step = 10B / 10k steps) |
| Saturation | ParetoQ ~**30B** (ternary, 125M–3B); Tequila/HF report at **10B**; BitCPM4 used 350B for 0.5B/1B |
| Residual gap at saturation, general text | ParetoQ Δ0.22–0.33 nats at 125M–1B; Spectra ≈0.23 at 0.5B (from scratch, 300B); TernaryLLM Δ0.24–0.37 at ~10k small-batch steps on undertrained OPT |
| Task-specific parity | BitDistill: 10B CT + task SFT. No published token-scaling curve for Stage 3 alone |

**Estimate for us** `[INFERENCE]`:
- In supervised positions, reaching the fast-recovery plateau takes roughly **0.5–4B**, and a teacher gap under ~0.5 nats on our FIM CE probably sits at or beyond the top of that range, because Qwen is extremely overtrained (Δ grows with tokens/param; LLaMA-3 vs OPT in TernaryLLM).
- At E10's 7.2% supervision density, 0.5–4B supervised positions = **7–55B processed tokens**. At 6.9k tok/s that is **12–90 days on the 3090**. With KD on every position (lift 1), the same supervised count costs 0.5–4B processed tokens: roughly **1–10 days on the 3090** (allowing ~30% slower steps), or **hours to a day on a rented H100**. The distill-v2 data (1.02B tokens) covers the lower end without repeats.
- The budget only helps if the run isn't noise-limited (M2/M4). **On the E10 recipe, more tokens alone look like a bad buy:** the curve heads for a floor of ~1.2–1.6 nats.

### (2) Which tricks plausibly speed convergence most per GPU-hour

Ranked by expected gain per cost. Test design notes:
- **Branch tests** start from E10's stable **250M mark** (`runs/e10-tv1/main/marks/step15259-250M`) and decay over 50M tokens, exactly like b250. The control already exists: **b250 = FIM CE 2.644, fast SAFIM 2.73**. Each costs ~2.2 h GPU plus ~1 h CPU fast SAFIM. They answer "does X help in the late regime".
- **From-init tests** run 150M tokens with WSD (30M decay); ~6.5 h each. Because data, teacher and schedule differ from E07, each from-init batch needs its own control arm (the E10 config at 150M).
- Decision metric: FIM val CE (all 2,471 rows); fast SAFIM as a tie-break, since it sits near 0 at these budgets.

| # | Change | Evidence | Expected effect | Cheapest test |
| --- | --- | --- | --- | --- |
| 1 | **Logit KD on every real position** (FIM prefix/suffix context too); CE stays on LOSS targets, optionally context CE at weight 0.2. This is D041's E09 arm D (+C) | M1: 93% of processed tokens are unsupervised. Every recipe in §1 trains on all tokens, and BitDistill's Stage 2 exists to add all-token signal. Prompt-loss weight ~0.2 ([fim-loss.md](fim-loss.md)). Teacher logits at context positions are already computed by the teacher forward; only the LM head work grows | **Largest.** ~14× supervised positions per processed token. Also lowers gradient noise per step, which attacks M2 directly. Cost ≈ +30% step time `[INFERENCE: head fwd/bwd on 16k instead of ~1.2k positions]`; subsample context positions to cap it | Branch test vs b250. Arm D (LD on all REAL positions, CE on LOSS), arm D+C (context CE ×0.2). Then a 150M from-init pair |
| 2 | **Lower peak LR for long horizons** (and/or larger batch) | M2: diffusive drift, L1 ≈1.0, √t growth. Large decay gains (0.42/0.34 nats). Bjorck: LR* ∝ D^−0.32, so E07's 50M optimum (5e-5 ≈ 1e-4, flat) maps to ≈2–4e-5 at 1B. ParetoQ's ternary runs use 2e-5 for 30B. HF/Tequila use 1e-4, but with 1–2M-token all-token batches (~1,000× more targets per step than E10) | Medium–large. Lower stable-phase floor, slower diffusion, smaller decay "rescue". With lift 1 in place the best LR may move up again | From init, 150M: lr {3e-5, 5e-5} vs 1e-4. Log the L1-drift diagnostic at 50M/100M/150M. Alternative arm: 4× batch (64k tokens/step) at 1e-4 |
| 3 | **Function-preserving start**: SubLN γ calibrated to the FP input RMS (scalar per norm) instead of 1, **plus** a λ-ramp of quantization (`w + λ·(q(w)−w).detach()`, same for A) over the first ~10–20M tokens | M3: SubLN γ=1 alone takes the FP model to CE 18.9; calibrated γ to 3.2. So today's student starts with no function-preserving path, while the HF λ-ramp runs started at loss ≈2. HF: λ-ramp helped 8B, not SmolLM-135M (whose SubLN/LN setup differs); Nielsen: no lasting effect over ~32B tokens. Our regime is budget-limited, so early damage matters more `[INFERENCE]` | Small–medium, front-loaded: should remove the CE 16.8 start and the early part of the curve. Whether the gain survives 300M depends on lift 2 (with diffusive LR, init information is lost anyway; M2). Free at inference (γ is a stored weight) | From-init 50M, 2×2: γ {1, cal} × λ-ramp {none, 10M} |
| 4 | **Per-output-channel absmean scale** | M3: per-row does not rescue the init (15.2 vs 16.6). Tequila: +0.008 avg (per-tensor → per-channel, 10B). HF: per-row "no big improvements". BitDistill block quant +0.06. Per-row fp32 scale is already supported by our `.scale` path in `ggml_mul_mat_ext` ([llama-cpp-design.md](../llama-cpp-design.md)); the int8 VNNI kernel applies scales after the integer sum, so per-row should be free `[INFERENCE: check the kernel]` | Small | Fold into lift 3's batch as one extra arm |
| 5 | **Anchor latents to init** (L2 toward W0, "L2-SP", instead of WD 0) | Not tested for ternary QAT in any paper I read `[INFERENCE: follows from M2]` | Unknown; if M2's diffusion is the problem, cheap insurance | Branch test, coefficient sweep {1e-3, 1e-2}·lr-scaled |
| 6 | **Better ternary init than RTN absmean** (CAT-Q / GPTQ-style layer-wise ternary reconstruction, OneBit-style SVID) | CAT-Q reaches usable ternary Qwen3-1.7B from ~1M calibration tokens; OneBit: SVID speeds convergence; BitDistill: GPTQ/AWQ inits ±0.1 after the full pipeline | Small–medium at 0.5B (no published point below 1.7B). Engineering cost of days | Only after 1–3; measure init FIM CE first (0 tokens), then 50M |
| 7 | **Tequila dead-zone bias** | +2.6 pts avg at 1B/10B, but training loss only ~0.05 lower | Small. Needs per-row biases on o/gate/up/down in the GGUF graph (Qwen2 loads only q/k/v biases) | Later |
| 8 | Keep more in higher precision (A16 in training, FP first/last layer, FP attention) | M3: per-token A8 costs nothing measurable at init (18.94 vs 18.81). ParetoQ/TernaryLLM-style results are weight-only; BitNet a4.8 outliers at o/down inputs. No paper ablates per-layer FP for ternary at 0.5B | Unknown, and costs latency against the Q4_K_M bar. Not where the damage is | Not now |
| 9 | LD temperature/weight (τ=1, KD-dominant) | E07/D042: LD added only 0.09 (CE-only 5.22 vs no-AD 5.13) at τ=5 without τ². Covered by LitDistillEfficiency's report | Possibly medium | Pair with lift 1 |

Not recommended now:
- **Learnable quantizers (SEQ/LSQ/DLT):** they converge slower than static absmean at 10B (Tequila Table 1).
- **A separate general-text CT stage:** lift 1 gets the same all-token signal on in-domain data.

### (3) Do our numbers look normal, or like a bug?

- **Init:** normal for ternary RTN. CE 16.8 at surgery matches the HF blog (≈13, init information lost). But M3 shows a second, self-inflicted cause: SubLN inserted at γ = 1 breaks the FP model by itself (CE 18.9). BitDistill also inserts SubLN with standard initialisation (as far as the paper says) and then spends 10B CT tokens. This is a recipe choice we inherited, not a code bug.
- **Rate:** in processed tokens E10 looks far behind TernaryLLM (Δ0.24 nats on OPT-1.3B after 10k small-batch steps), vs our 1.71 nats after 36.6k steps. In supervised positions (M1: ~43M) we are below every published ternary run. Below 100M QAT tokens the one data point (Malik et al., Qwen3.5-0.8B, 72M tokens) also shows collapse. So **slow is expected; nothing in the literature says 600M processed tokens at 7% supervision should be near the teacher.**
- **But two things are not "just tokens":**
  - **Weight diffusion (M2).** L1 change ≈1.0 and √t growth, against ParetoQ's 0.4 after 30B tokens. Lower LR or denser supervision should change this.
  - **The flattening curve (M4)** points to a floor of ~1.2–1.6 nats under this recipe.
- **No sign of an implementation bug** in what I checked. The quantizer matches BitDistill Eq. 1–3, and export parity is bitwise. Two cheap guards:
  - with quantization off and SubLN bypassed, the student must reproduce the teacher exactly. **M3's sanity row confirms this** (identical CE on 4 rows), so the model wiring and the forward path are right;
  - teacher and student logits must be compared at the same positions. In `distill.py` both hidden states are indexed with the same `sel` mask on the same `input_ids`/`position_ids` (lines 233–246), so they are aligned by construction (checked by reading the code, not by a test).

### Does the published evidence say our curve should bend faster than the two-point fit (1.21 nats at 10B)?

- **Not on this recipe.** Published ternary curves (HF 8B, Tequila 1B, Nielsen 1B) bend *early*: most recovery happens in the first ~0.4–4B all-token tokens, then the curve is nearly flat towards a residual gap of ~0.2–0.3 nats.
- Our stable curve also bends, but towards a much higher level (floor fit c ≈ 1.55 nats stable, ~1.2 decayed). The falling local exponent (0.22 → 0.14) says the 1.21-nat extrapolation is, if anything, optimistic for E10's recipe `[INFERENCE: few points]`.
- The published curves come from a different regime: all-token supervision, batches of 1–4M tokens, lr 2e-5–1e-4. Their shape predicts what a fixed recipe (lifts 1–2) could reach. It says nothing for continuing E10 as is.

---

## 3. Proposed decisions (for Main / Nick)

1. **Don't buy tokens for the E10 recipe.** Neither the measured curve (floor-like) nor the literature (budgets are all-token) supports extending E10 to 10B as is.
2. **Run E09 arm D/C (LD on all positions) as branch tests from the 250M mark first** (2 × ~2.2 h GPU, control b250 exists). It is the cheapest test of the biggest lever. If it beats b250 by ≥0.1 FIM CE, it becomes the default objective.
3. **Then a 150M from-init LR pair (3e-5, 5e-5) under the new objective**, logging the L1-drift diagnostic. This replaces E07's 50M-horizon LR choice, which Bjorck et al. predict is too high for ≥1B.
4. **Add the M2 diagnostic** (L1 drift and code agreement vs init) to every checkpoint report. It costs ~40 s CPU and separates noise-limited runs from token-limited runs.
5. **In the same from-init batch, test calibrated SubLN γ (+ λ-ramp)** (lift 3, 2×2 at 50M). M3 shows the current surgery breaks the FP model before any quantization. The fix is one line at surgery time and free at inference.
6. Only after 2–3: re-fit the curve. If it bends towards < 0.5 nats, the rented-H100 scale-up has a recipe worth scaling. Size it in **supervised positions**, not processed tokens.
7. Fix [ad-layer.md](ad-layer.md)'s BitDistill code link: point it at PR #382 (`yushuiwx/BitNet@bc5f850`), since `tree/main/bitdistill` is a 404. That file belongs to its owner, so this is noted here only.

## 4. Claims I could not verify

- BitDistill Stage-2 hyperparameters (not in the paper or the PR README; the PR's scripts not read).
- TernaryLLM's sequence length, and hence its token count.
- ParetoQ's per-run tokens per step (16 GPUs × batch 8 × sequence length; the length is not in the text I read). "~30B" is their own statement.
- Figure readings (HF, Tequila) are approximate.
- PT-BitNet beyond its abstract.
- M3 rests on 4 validation rows (249 targets); its orders of magnitude are robust, its decimals are not.
