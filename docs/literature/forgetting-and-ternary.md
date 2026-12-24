# Literature: (A) forgetting in small-model code fine-tuning, (B) ternary/low-bit training specifics

Scope: tercel (Qwen2.5-Coder-0.5B → ternary BitDistill student for FIM; bf16 AST-FIM teacher; 50M-token sweeps on one RTX 3090).
Every paper below was opened (arXiv abstract page, and for most the PDF full text). "Peer-reviewed" means the venue was confirmed on the paper or the venue page; anything else is marked preprint.

Numbers for context: Qwen2.5 was pre-trained on 18T tokens (BitNet 2B4T, Table 1). For a 0.49B model that is about 36,000 tokens per parameter, so the model is very heavily overtrained. The tied embedding is 151,936 × 896 = 136M parameters, about 28% of the model.

---

## Topic A: forgetting, schedules, replay

### A1. LoRA Learns Less and Forgets Less
- Biderman et al., 2024, **TMLR (08/2024)**. https://arxiv.org/abs/2405.09673
- **What they did.** They fine-tuned Llama-2-7B on code and math in two regimes:
  - continued pre-training on StarCoder-Python, at 0.25, 0.5, 1, 2, 4, 8, 16 and 20B tokens, each budget with **its own LR cooldown schedule**;
  - instruction fine-tuning on Magicoder-110K for 1–16 epochs.
  - Forgetting was measured as the mean of HellaSwag, ARC-C and WinoGrande.
- **Findings:**
  - Forgetting worsens with training duration, and code forgets more than math.
  - In code CPT at 20B tokens, full FT scores 0.545 on the forgetting average, against 0.617 for LoRA r=256. Full FT still reached a higher HumanEval (peak 0.263 at 20B).
  - Full FT learns perturbations with 10–100× higher rank than typical LoRA. LoRA forgets less than dropout or weight decay at matched learning.
  - An exhaustive LR sweep per method was "crucial".
- **What tercel can learn:**
  - Their design is what E06 lacked: **every token budget gets its own full decay**. Comparing E06's 500M run against E05's 50M run is therefore a fair test of duration, and the paper predicts the outcome: longer means more forgetting.
  - A cheap ablation for the teacher is LoRA or a frozen-embedding variant at r≈256, checking whether SAFIM holds while L2R CE stays at stock.
  - It does not apply to the ternary student, which must change every linear.

### A2. Simple and Scalable Strategies to Continually Pre-train Large Language Models
- Ibrahim et al., 2024, **TMLR (06/2024)**. https://arxiv.org/abs/2403.08763
- Companion preprint: Gupta et al. 2023, "How to (re)warm your model?", https://arxiv.org/abs/2308.04014.
- **What they did.** They used 405M models (and 10B for the weak shift) pre-trained on 300B Pile tokens, then continued on SlimPajama (300B, a weak shift) or German CC (200B, a strong shift).
- **Findings:**
  - Re-warming and re-decaying the LR (cosine to 0.1·ηmax) is *necessary* for the best adaptation.
  - A constant LR at the old ηmin (3e-5) forgets least but adapts least.
  - Higher ηmax gives more adaptation *and* more forgetting.
  - Warm-up length (0–2%) only changes the early transient.
  - With 5% replay on the weak shift and 25% on the strong one, the re-warmed models match the union-retrained baseline.
  - They propose "infinite" (constant + cooldown) schedules so that re-warming does not cause forgetting.
- **What tercel can learn:**
  - **The LR knob trades adaptation against forgetting, and replay is the knob that breaks the trade-off.** Even 5% replay of the old distribution is cheap. For us, "old distribution" means plain L2R code; see A6/A7 for how to get it without Qwen's data.
  - For Phase 5, the paper supports re-warming to a real peak and decaying fully, not continuing at a tiny constant LR.

### A3. Scaling Laws for Forgetting When Fine-Tuning Large Language Models
- Kalajdzievski, 2024, **preprint**. https://arxiv.org/abs/2401.05605
- **What they did:**
  - They LoRA-fine-tuned Llama-2-7B-chat on OpenOrca or Sept-2023 news: 260 steps, batch 32, context 512, ranks 8–256.
  - Forgetting metric: cross-entropy of the fine-tuned model **against the base model's own predictions** on WikiText-103.
- **Findings:**
  - Forgetting is linear in fine-tuning loss.
  - Forgetting is a shifted power law in the number of parameters tuned and in the number of update steps.
  - "Forgetting cannot be avoided through early stopping or by varying the number of parameters fine-tuned."
- **What tercel can learn:**
  - Adopt their metric. KL or CE of the teacher (or student) against stock Qwen's predictions on held-out L2R code is a cleaner forgetting signal than L2R CE against ground truth: it is not masked by transfer gains.
  - Their law predicts E06's monotone L2R rise with steps. Fitting `L_f = a·N^b + c` on E06's 50M-spaced checkpoints would give tercel its own forgetting curve.

### A4. Scaling Laws for Forgetting during Finetuning with Pretraining Data Injection
- Bethune et al., 2025, **ICML 2025**. https://arxiv.org/abs/2502.06042
- **What they did.** They pre-trained models at several scales (100 tokens per parameter, cosine schedule), then fine-tuned on several Pile domains with a mixture `(1−p)·D_ft + p·D_pre`. They fit scaling laws for overfitting and forgetting as functions of target data size, model size and p.
- **Finding:** "Injecting as little as 1% of pretraining data … prevents the model from forgetting the pretraining set."
- **What tercel can learn.** This sets a lower bound for a replay arm: 1–5% general or L2R code in the teacher fine-tune and in the distillation mix. It costs almost no FIM throughput. Their models are pre-trained at 100 TPP, far less saturated than Qwen (~36k TPP), so we may need more than 1% (see A5/A6).

### A5. Overtrained Language Models Are Harder to Fine-Tune
- Springer et al., 2025, **preprint** (arXiv v2; venue not confirmed). https://arxiv.org/abs/2503.19206
- **What they did.** They fine-tuned intermediate checkpoints of OLMo-1B and other models. The instruction-tuned OLMo-1B from the 3T-token checkpoint is more than 2% worse on several benchmarks than the one from 2.3T tokens.
- **Mechanism ("progressive sensitivity").** As pre-training goes on, both Gaussian perturbations and fine-tuning updates degrade the pre-training loss more. Smaller fine-tuning LRs degrade C4 perplexity less. Larger LRs, up to a point, improve in-domain perplexity.
- **What tercel can learn:**
  - This is the most direct explanation for C19/E06 and for the best teacher LR sitting at the sweep's low edge. A model at ~36k TPP sits far past their inflection point, so any long fine-tune should forget.
  - Expect the same at the ternary student's surgery, which is one large perturbation.
  - The paper argues for short schedules with full decay and low LR, which is what E05@50M already is.

### A6. Forgetting in Language Models: Capacity, Optimization, and Self-Generated Replay
- Marek et al., 2026, **preprint**. https://arxiv.org/abs/2605.26097
- **What they did.** Small LMs (2M and 6M parameters, up to 17,000 TPP). The 6M model was pre-trained on 100B tokens, then fine-tuned on a new language or task.
- **Findings:**
  - Self-generated samples used as replay (next-token loss or KL on the model's own generated text) "nearly eliminate forgetting".
  - Forgetting persists when the model is "pretrained close to saturation".
  - Low LR reduces forgetting but needs "substantially more training steps". Replay allows high-LR fine-tuning without forgetting.
- **What tercel can learn:**
  - We don't have Qwen's pre-training data, but **stock Qwen can generate L2R code** (or we score real code with stock logits).
  - A KL-to-stock term on a small L2R slice is the self-generated replay they describe. In distillation the teacher KL already plays this role for FIM tokens, so add L2R rows to the distillation mix.
  - Caveat: their models are tiny; the transfer to 0.5B is untested.

### A7. Replaying pre-training data improves fine-tuning
- Kotha & Liang, 2026, **preprint**. https://arxiv.org/abs/2603.04964
- **What they did.** Controlled pre-training: 150M-parameter models, 4B total tokens, 4M target tokens. Generic replay during fine-tuning raised target-data efficiency by up to 1.87× (2.06× for mid-training). For 8B models, it improved web-navigation success by 4.5% and Basque QA by 2%.
- **What tercel can learn.** Replay may not just cost FIM quality; it can *raise* SAFIM. A 50M-token replay arm (e.g. 5–10% L2R code) is worth one sweep slot in the teacher or distillation sweeps. Evidence comes from one group and one preprint.

### A8. Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations
- Hägele et al., 2024, **NeurIPS 2024 (spotlight)**. https://arxiv.org/abs/2405.18392
- **What they did.** They compared a constant LR plus cooldown (WSD) with cosine. Findings:
  - WSD matches cosine.
  - A cooldown of 10–20% of steps suffices; gains plateau around 20%.
  - A (1−sqrt) cooldown shape beats linear.
  - Stochastic weight averaging helps along the trajectory.
  - Scaling studies can reuse one constant-LR run with branched cooldowns.
- **What tercel can learn:**
  - **Run long runs as WSD with branch cooldowns.** One stable-phase run with 20% (1−sqrt) cooldowns branched at 50M, 100M and 200M would have answered E06's question (best budget) in a single run, with every checkpoint fairly decayed.
  - The same applies to E10's 0.5–1B distillation run and the Phase 5 warm-up.

### A9. Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective
- Wen et al., 2024, **preprint** (venue not confirmed). https://arxiv.org/abs/2410.05192
- **What they did.** They explain why WSD loss stays high during the stable phase and drops sharply during decay: progress along the "river" comes at high LR, and the "mountain" direction is resolved by the decay. WSD-S resumes from decayed checkpoints and beats WSD and cyclic cosine for multi-budget checkpoints at 0.1B–1.2B.
- **What tercel can learn.** **Never compare checkpoints taken mid-schedule at high LR against decayed ones.** E06's 100M and 200M fast-SAFIM numbers were taken near peak LR and are biased low by construction. For monitoring, either branch a short decay or use WSD-S.

### A10. Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs
- Bergsma et al., 2025, **ICLR 2025**. https://arxiv.org/abs/2502.15938
- **What they did.** At the optimal peak LR, linear decay-to-zero (D2Z) beats cosine-to-10% and continuous schedules like WSD at compute-optimal budgets, and the advantage grows with tokens per parameter. A 610M model trained 80 TPP with D2Z beats 200 TPP with 10× decay.
- **What tercel can learn.** For fixed-budget sweeps (E07/E08 at 50M), decay to **zero**, not 10%. If our cosine floors at 0.1·peak, this change is free. Their regime is pre-training, not fine-tuning a saturated model, so treat it as a default, not a law.

### A11. Efficient Training of Language Models to Fill in the Middle
- Bavarian et al., 2022, **preprint** (OpenAI; widely cited). https://arxiv.org/abs/2207.14255
- **Findings:**
  - In pre-training, FIM rates up to 90% leave left-to-right test loss unchanged; **at 100% FIM there is degradation**.
  - Learning FIM by *fine-tuning* an AR model is costly. Only 50B tokens at FIM rate 0.9 and 1.0× the pre-training LR closed the gap. Higher LR, higher FIM rate and longer fine-tuning all helped FIM.
- **What tercel can learn:**
  - If the AST-FIM shards (FIM plus about 7% empty-middle abstains) are ~100% FIM-formatted, the L2R CE rise is the 100%-FIM effect on top of forgetting. **Mix in ~10% plain L2R code** (rate ≤ 90%) in the teacher and student data.
  - Qwen2.5-Coder was already FIM-pretrained, so our fine-tune specializes rather than teaches FIM, and their "fine-tuning is expensive" result applies only partly.

---

## Topic B: ternary/low-bit specifics

### B1. The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits (BitNet b1.58)
- Ma et al., 2024, **preprint**. https://arxiv.org/abs/2402.17764
- **What they did.** Ternary absmean weights and 8-bit activations, trained from scratch on 100B RedPajama tokens. At 700M, perplexity is 12.87 against 12.33 for LLaMA, and the zero-shot average is 44.3 against 45.5. At 1.3B: 11.29 against 11.25. It matches from 3B (9.91 against 10.04).
- **What tercel can learn.** At our size (0.5B), even from-scratch ternary trails fp16 by about one point. Gate 1's 2-SAFIM-point margin is about what the literature's small-model gap implies; it is not a sign of a broken pipeline.

### B2. BitNet b1.58 2B4T Technical Report
- Ma et al., 2025, **technical report (preprint)**. https://arxiv.org/abs/2504.12285
- **Setup.** 2B parameters, 4T tokens, from scratch. Absmean ternary weights; **per-token absmax int8 activations**; SubLN; squared ReLU; no biases.
- **Schedule.** Two stages: high-peak cosine, then at about the midpoint an abrupt drop to a lower-peak cosine "cooldown" on curated data. Weight decay follows a cosine peaking at 0.1, then **0** in stage 2.
- **SFT.** Sum (not mean) loss reduction. The 1-bit model "benefited from a relatively larger learning rate during SFT" and needed more epochs than full-precision models.
- They report only **non-embedding** memory (0.4 GB).
- **What tercel can learn:**
  - Ternary fine-tuning wants a higher LR and longer runs than bf16. E07's 5e-5–3e-4 grid is sensible; do not carry the teacher's 5e-6 over.
  - Weight decay 0 in late or short phases is their default.
  - Their memory accounting excludes the embedding, so their headline footprint understates ours by the 28% embedding share.

### B3. BitNet Distillation (BitDistill)
- Wu et al., 2025, **preprint**. https://arxiv.org/abs/2510.13998
- **What they did:**
  - Stage 1: insert SubLN before the attention output projection and the FFN down projection.
  - **Stage 2, continued pre-training.** Plain next-token CE (Eq. 7) of the SubLN-modified ternary model on "only **10B tokens** sampled from the FALCON corpus", a *general web* corpus, not task data.
  - Stage 3: CE + λ·logit KL (τ=5) + γ·MiniLM Q/K/V relation KL at one layer, with λ=10, γ=1e5 for classification and λ=1, γ=1e3 for summarization. Sequence length 512, batch 32, LR and epochs chosen by greedy search. **No optimizer, LR or schedule is published for Stage 2.**
- **Why Stage 2 helps.** The paper argues it reshapes the Gaussian weight distribution toward the from-scratch BitNet shape, with more weights near the 0↔±1 thresholds, so small steps flip codes.
- **Ablation (Qwen3-0.6B, Table 5):**

| | MNLI acc | CNNDM BLEU | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|
| SubLN only | 76.30 | 11.69 | 14.13 | 25.11 |
| + CT, no distillation | 86.73 | 13.96 | 16.47 | 26.96 |
| + distillation, no CT | 88.04 | 13.70 | 16.91 | 27.16 |
| + distillation + CT | 88.17 | **14.41** | **17.47** | **27.49** |

  - The full pipeline on Qwen2.5-0.5B (Table 3, MNLI): fp16 SFT 79.91; BitNet-SFT 60.80; BitDistill 79.98.
- **What tercel can learn (Gate 1 / Phase 5):**
  - **The plan quotes only the MNLI gain (+0.13). On the generation task CT matters more:** +0.71 BLEU, +0.56 ROUGE-2 and +0.33 ROUGE-L on top of distillation. FIM is generation, so expect the warm-up to be worth more than the MNLI number suggests, though still small next to distillation itself.
  - Their warm-up is **general text**, while Phase 5 is code with FIM. That is a deliberate deviation and should be logged as one.
  - It has no published token-scaling curve; the only data points are 0 and 10B. Our 1–2B is an untested interpolation, so Phase 5 should log SAFIM at 250M, 500M and 1B (WSD branches, A8) to produce that curve.
  - The mechanism gives a cheap Gate-1 diagnostic: track the share of latent weights within ±ε of the ternary threshold (0.5·Δ) and the flip rate. If distillation already moves the histogram toward the from-scratch shape, a warm-up adds little.

### B4. ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization
- Liu et al., 2025, **NeurIPS 2025**. https://arxiv.org/abs/2502.02631
- **What they did:**
  - Budget split (MobileLLM-125M, 100B tokens total): the best quantized accuracy comes from **~90% full-precision training plus ~10% QAT**. It beats both PTQ and QAT from scratch, and accuracy drops sharply above 90% FP.
  - QAT fine-tuning token needs: 3- and 4-bit saturate around 10B tokens; **1.58, 1 and 2-bit saturate around 30B tokens** and never fully recover FP accuracy.
  - At ≤2 bits, weights move about 40% in L1 ("reconstruction"); at 3–4 bits about 10–20% ("compensation").
  - Ternary, 2-bit and 3-bit sit on the size–accuracy Pareto front above 4-bit. A ternary 600M model beats a previous ternary 3B.
  - Setup: embedding and output layers are **not** quantized but are counted in model size. Ternary runs use 120k iterations, LR 2e-5, cosine to 0.
- **What tercel can learn:**
  - For *general* quality, ternary QAT from a pre-trained model needs about 30B tokens, which is 30–60× our full budget. **We can only aim at task-specific recovery** (FIM on code), which is the BitDistill bet.
  - The "reconstruction" regime explains why a ternary student needs higher LRs and more tokens than the teacher fine-tune.
  - Their stretched elastic quantizer (SEQ) for ternary is an alternative to absmean, but llama.cpp's TQ formats assume absmean-style {−s, 0, +s}, so it is out of scope.

### B5. Spectra: Surprising Effectiveness of Pretraining Ternary Language Models at Scale (TriLM)
- Kaushal et al., 2024, **ICLR 2025**. https://arxiv.org/abs/2407.12327
- **What they did:**
  - Trained TriLMs, FloatLMs and QuantLMs from 99M to 3.9B on 300B tokens.
  - Above 1B, TriLMs beat QuantLMs and FloatLMs *per bit*. TriLM 3.9B matches FloatLM 3.9B on benchmarks but still has a perplexity gap on web corpora.
  - TriLM peak LRs are about 6× the FloatLM ones (560M: 1.6e-3→1.1e-3 against 2.8e-4).
  - Schedule: drop the peak LR at the halfway point and remove weight decay at two-thirds; both speed convergence.
  - Embedding and LM head stay in half precision. They *assert* that quantizing them degrades quality, citing older work; they do not ablate it.
- **What tercel can learn:**
  - At 0.5B the ternary-versus-float gap is at its largest. A ternary 0.5B should not be expected to match bf16 0.5B on general L2R; only the distilled task may match.
  - LR roughly 5–10× the float LR, and late weight decay of 0, are supported defaults for Phase 5 and E07.

### B6. Scaling Laws for Precision
- Kumar et al., 2024, **preprint** (venue not confirmed by me). https://arxiv.org/abs/2411.04330
- **What they did.** 465 pre-training runs, up to 1.7B parameters and 26B tokens.
  - **PTQ degradation grows with training data.** Past a point, more pre-training data *hurts* the post-quantized model.
  - Low-precision training shrinks the "effective parameter count": `N_eff = N(1−e^{−Pw/γw})(1−e^{−Pa/γa})(1−e^{−Pkv/γkv})`. Weight, activation and KV effects are independent and multiply.
  - Activations are more sensitive than weights, even at matched granularity. Runs with ≤3-bit activations diverge.
  - Models trained at low precision are *more robust* to post-train quantization ("robustification").
- **What tercel can learn:**
  - Qwen2.5-0.5B at ~36k TPP sits at the extreme of their "overtrained → quantization-sensitive" axis. This is a prior that the ternary gap will be large for general text.
  - The robustification result supports doing QAT with the exact deployed activation quantizer (per-token int8) rather than relying on PTQ-style conversion.

### B7. Continual Quantization-Aware Pre-Training: When to transition from 16-bit to 1.58-bit pre-training for BitNet language models?
- Nielsen et al., 2025, **preprint**. https://arxiv.org/abs/2502.11895
- **What they did.** OLMo-1B config on Dolma: 10K steps with a 4M-token batch (≈40B tokens), switching from 16-bit to 1.58-bit at 2K, 4K or 6K steps.
  - Every 16→1.58 schedule beat full 1.58-bit training. Final losses: 2.95 for 16-bit, about 3.15 for full ternary, about 3.088 for the switch at 2K steps (best).
  - Early switching causes a loss spike of about 100 steps.
  - Retaining the 16-bit optimizer state and gradually phasing in quantization strength both dampen the spike, but further training compensates.
- **What tercel can learn:**
  - We cannot keep Qwen's optimizer state, so expect a spike after surgery. This matches tercel's C14 observation that the parity floor is chaotic right after surgery and settles within a few dozen steps.
  - A λ-ramp (gradual quantization) is optional, not required. It is not worth a sweep slot unless E07's first 100 steps are unstable.

### B8. MiniCPM4: Ultra-Efficient LLMs on End Devices (§3.3 BitCPM4)
- MiniCPM Team, 2025, **technical report (preprint)**. https://arxiv.org/abs/2506.07900
- **What they did.** Ternary weights only, *no* activation quantization; they say activation quantization raised QAT cost without much inference saving on device.
  - In 5M and 150M probes with a WSD schedule, **re-warming the LR at the start of QAT "is critical"**.
  - Once QAT takes more than 40% of the total tokens (about 2× the decay-phase tokens), the final loss approaches that of from-scratch ternary.
  - BitCPM4-0.5B and 1B used **350B QAT tokens**. BitCPM4-0.5B beats Qwen3-0.6B on knowledge tasks.
- **What tercel can learn:**
  - This is independent support for an LR re-warm in Phase 5 and in distillation.
  - It is another data point that *general* ternary recovery at 0.5B costs hundreds of billions of tokens, so our 0.5–2B budget only works if the target is narrow.

### B9. Low-Bit Quantization Favors Undertrained LLMs: Scaling Laws for Quantized LLMs with 100T Training Tokens
- Ouyang et al., 2024, **preprint**. https://arxiv.org/abs/2411.17691
- **What they did.** 1,500+ GPTQ-quantized Pythia checkpoints, 160M–12B parameters, 1B–206B tokens. Quantization-induced degradation fits `ΔqLoss ≈ 0.017·D^0.525 / (N^0.226 · P^5.50)`: it grows with tokens and shrinks with size and bits.
- **BitNet appendix.** A small replication (120M and 1.2B) suggests native BitNet also falls behind bf16 as training continues; the gap "manifests later" than with PTQ.
- **What tercel can learn:**
  - This is a published analogue of C14: **sensitivity to quantization grows with training.**
  - Their law is for weight PTQ, not our fp32-versus-fp64 parity floor. Still, it predicts the floor keeps rising over E10's 0.5–1B tokens, which argues for gating parity relative to the floor of the same export (as D033 already does) and re-measuring the floor at every checkpoint.

### B10. BitNet a4.8: 4-bit Activations for 1-bit LLMs
- Wang et al., 2024, **preprint**. https://arxiv.org/abs/2411.04965
- **What they did.** They analysed the activation distributions of a 7B BitNet b1.58:
  - inputs to QKV and up/gate are Gaussian-like;
  - **inputs to the attention output projection and the FFN down projection have outlier channels** and a mass of near-zero entries;
  - low-bit activation quantization there causes large error, and "outlier dimensions" emerge "as the training progresses".
  - Their fix: 4-bit activations at the Gaussian sites, Q-Sparse top-k plus 8-bit at the outlier sites.
- **Consistent with:** Chen et al. 2025, "Scaling Law for Quantization-Aware Training" (**preprint**, https://arxiv.org/abs/2505.14302). In 268 W4A4 QAT runs, error falls with model size and rises with training tokens and coarser granularity. The FC2 (down projection) input's activation outliers are the main bottleneck, and weight error grows faster with tokens.
- **What tercel can learn:**
  - Per-token int8 absmax at `o_proj` and `down_proj` inputs is where rounding noise concentrates. A growing outlier would also make the per-token scale coarser for every other channel.
  - **Concrete check for C14:** log per-layer absmax/RMS (or kurtosis) of the inputs to `o_proj` and `down_proj` at each checkpoint, plus the parity KL contributed by each layer. If floor growth tracks outlier growth there, the literature's mechanism applies.
  - SubLN sits exactly before these two projections in BitDistill, so the check also tests whether SubLN is keeping their scale in check.

### B11. Bitnet.cpp: Efficient Edge Inference for Ternary LLMs
- Wang et al., 2025, **ACL 2025**. https://arxiv.org/abs/2502.11880
- **What they did:**
  - Built ternary CPU kernels: TL lookup-table kernels, and I2_S (int2 with scale), which is "lossless".
  - They state lossless inference requires matching the training-time quantization. llama.cpp's TQ1_0/TQ2_0 quantize activations **per 256-element block (Q8_K)**, which "is inconsistent with" BitNet training and "hinder[s] TQX_0 from achieving lossless inference".
  - Note: this paper describes b1.58 activations as int8 **per-tensor**, while the 2B4T report says **per-token**; the conflict is unresolved.
- **What tercel can learn:**
  - Our fork already uses a per-row int8 path (E07 timing probe), the right fix per this paper. Any stock-kernel path (Q8_K blocks) adds a mismatch on top of the floor.
  - C13 (row length 896 is not a multiple of 256) is the same block-alignment problem they solve with block-fitting weight splitting.

### B12. MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases
- Liu et al., 2024, **preprint** (ICML 2024 venue not confirmed by me). https://arxiv.org/abs/2402.14905
- **What they did.** At 125M with a 32k vocabulary, input and output embeddings are more than 20% of the parameters, against 3.7% in LLaMA-7B. Tying them saves 16M parameters (11.8%) for −0.2 points average accuracy, which is recovered by adding layers.
- **What tercel can learn:**
  - Qwen2.5-0.5B is already tied, so the remaining lever is the precision of that one 136M-parameter tensor. It serves as both input lookup and LM head, so its quantization noise reaches the logits directly.
  - No paper I found ablates embedding or LM-head precision (Q8_0 vs Q6_K vs F16) for a ternary-body model. Standard practice keeps it at 16-bit (Spectra, ParetoQ, 2B4T) without measuring. tercel's own C06 data (Q8_0 embedding: parity KL 1.78× the floor, against 1.28× with F32) is more specific than anything published.

### Lower-confidence recent preprints (opened; abstract-level only)
- **Capability-Stratified Degradation in Ternary Language Models.** Malik et al., 2026, preprint. https://arxiv.org/abs/2608.28809
  - Qwen3.5-0.8B → ternary with **72.4M QAT tokens**. MMLU linear probe: 26% against 44% for the teacher (near chance). Ten tasks retain on average 77% of the teacher.
  - Task fine-tuning then reaches 95.6% of the teacher on SST-2. They warn that letter scoring fails (98.6% "A").
  - **Lesson:** at our budget, general knowledge is lost while a narrow task is recoverable. This supports judging Gate 1 on SAFIM only, and using continuation-style scoring.
- **Embeddings Are Overpriced? A Frozen 16 MB Vocabulary for Small and Ternary Language Models.** Bathula, 2026, single-author preprint. https://arxiv.org/abs/2610.22428
  - A frozen binarized 512-bit-code embedding costs 0.20 nats of validation loss but ties or beats the learned table on LAMBADA, HellaSwag and PIQA, with a BitNet b1.58 body in a 46 MB llama.cpp model.
  - **Lesson:** embedding precision is a real lever at small scale. Not directly usable, since it trains from scratch.

---

## Synthesis

1. **E06 is the expected outcome, not an anomaly.**
   - Forgetting grows as a power law in steps (Kalajdzievski) and with duration in code CPT (Biderman).
   - It is worse for heavily overtrained bases (Springer: progressive sensitivity; Marek: capacity saturation). At ~36k TPP, Qwen2.5-0.5B is an extreme case.
   - A low LR reduces forgetting only by learning less per step (Ibrahim, Marek).
   - So "50M with full decay > 500M at the same peak" is what the literature predicts. The low-edge optimal LR (5e-6) is a symptom of the same sensitivity.

2. **Replay breaks the trade-off, and we can do it without Qwen's data.**
   - The literature converges on 1% (Bethune) to 5–25% (Ibrahim) replay, and replay may even improve the target (Kotha & Liang).
   - Self-generated replay or a KL-to-base term works (Marek).
   - For tercel: add 5–10% plain L2R code (≤90% FIM rate, Bavarian) to the teacher and student mixes, with a KL-to-stock or KL-to-teacher target on those rows.

3. **Schedule design for 50M sweeps.**
   - Evaluate only decayed checkpoints (Wen).
   - Decay to zero (Bergsma).
   - Use WSD with 20% (1−sqrt) cooldown branches for multi-budget questions (Hägele), so one run answers "how many tokens".
   - E06's mid-run fast-SAFIM numbers were taken at near-peak LR and should not be read as a learning curve.

4. **Gate 1 / Phase 5: what BitDistill's warm-up is.**
   - 10B tokens of *general* FALCON text, plain CE, on the SubLN ternary model. No LR, schedule or token-scaling curve is published.
   - At 0.6B its marginal value over distillation is tiny on MNLI (+0.13) but **larger on generation** (CNNDM +0.71 BLEU, +0.56 ROUGE-2). The plan's "why it is optional" paragraph should cite both numbers.

5. **Token budgets put tercel firmly in the task-specific regime.**
   - General ternary recovery needs about 30B tokens (ParetoQ), 350B (BitCPM4) or 4T (2B4T). With 72M tokens, general knowledge collapses (Cloe).
   - Only task-specific recovery via distillation is plausible at 0.5–2B tokens, which is BitDistill's claim.
   - Phase 5 should therefore be read as "does warm-up help FIM", not "does it restore Qwen".

6. **Optimization defaults for ternary are different from the teacher's.**
   - Ternary prefers about 5–10× higher LR (Spectra, 2B4T SFT) and weight decay 0 late (2B4T, Spectra).
   - An LR re-warm at QAT start is critical (BitCPM4, Ibrahim).
   - Expect a post-surgery spike of about 100 steps (Nielsen); retaining optimizer state is impossible for us, but the spike washes out.

7. **The growing parity floor has published analogues but no direct study.**
   - Quantization sensitivity rises with training: Ouyang (∝ D^0.53), Kumar (PTQ worsens with data), Chen (QAT error rises with tokens), Springer (perturbation sensitivity).
   - Activation outliers concentrate at `o_proj` and `down_proj` inputs and grow during training (BitNet a4.8, Chen).
   - Nobody measures fp32-versus-fp64 disagreement of a per-token-int8 QAT model. C14 is new; per-layer outlier logging at those two sites is the experiment the literature suggests.

8. **Embedding precision is unstudied for ternary-body models.**
   - Everyone keeps the embedding and head at 16-bit and excludes them from size claims (2B4T, ParetoQ, Spectra), with no ablation.
   - With a 28% share and a tied LM head, a Q8_0 / Q6_K / F16 embedding comparison on SAFIM-fast plus parity KL would itself be a publishable data point.

9. **Suggested experiment design (fits the 3090):**
   - **(a) Distillation sweeps:** E07/E08 with D2Z or WSD-branch schedules.
   - **(b) Replay arm:** 50M tokens with 10% L2R rows; report SAFIM, L2R CE and KL-to-stock.
   - **(c) If Gate 1 fails, Phase 5 as one WSD run:**
     - code-plus-general (or L2R) mix;
     - LR re-warm to ternary scale;
     - branched cooldowns at 250M, 500M and 1B;
     - each branch followed by a short fixed distillation probe;
     - track the threshold-proximity histogram and the flip rate.
   - **(d) Parity floor:** per-layer outlier and parity tracing at every 50M checkpoint.
   - **(e) Embedding precision:** a three-way GGUF comparison.

10. **Where the literature is silent:**
    - no ternary FIM or code-completion student;
    - no forgetting study of sub-1B *code FIM* fine-tunes;
    - no Stage-2 token-scaling curve or schedule for BitDistill;
    - no ablation of a code-only versus general warm-up;
    - no study of numeric (fp32 vs fp64) parity of QAT models.

## Claims I could not verify
- Venues for Kumar et al. (often cited as ICLR 2025), Springer et al., Wen et al. and MobileLLM (often cited as ICML 2024). The papers I opened did not show them.
- BitDistill Stage-2 hyperparameters (LR, schedule, sequence length, batch) are not in the paper. I did not check the GitHub code. I also could not confirm whether BitDistill quantizes or keeps the embedding and LM head.
- BitNet b1.58 activation granularity: the 2B4T report says per-token; the bitnet.cpp paper says per-tensor during training. I did not resolve this.
- "Qwen2.5 = 18T pre-training tokens" comes from 2B4T's Table 1, not from the Qwen report, which I did not open.
- Marek et al., Kotha & Liang, Bethune et al. (beyond the 1% headline), Malik et al. (Cloe) and Bathula: I read the abstracts and grepped parts of the full text. Exact model scales and domains are not fully checked.
- Ouyang et al.'s BitNet evidence is one small appendix replication (120M and 1.2B), so it is suggestive only.
- The mechanism "per-token absmax scale growth → rising fp32/fp64 parity floor" is my [INFERENCE] from B9 and B10. No paper tests it.
