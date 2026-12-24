# Literature: loss on the FIM middle only, or on all tokens? (E09 / C11)

Context: today tercel puts CE + logit KD (LD) on the LOSS flag: FIM middle + end token, and every token of L2R examples. The teacher was trained with the same mask (D037). E09 compares that against the REAL flag: every non-pad token, so prefix, suffix and sentinel positions of FIM examples also get loss. AD (attention relations) already covers a 1,024-token window around the middle regardless of the mask.

All papers below were opened (arXiv abstract + full PDF text, or ACL Anthology PDF). "Peer-reviewed" means a venue I confirmed from the paper or Anthology page; otherwise "preprint".

---

## Topic 1 — FIM objective: what loss coverage the FIM literature uses and tests

### 1.1 Efficient Training of Language Models to Fill in the Middle
Bavarian et al., 2022. Preprint, widely cited (OpenAI). https://arxiv.org/abs/2207.14255
- **What they did:** They trained models of up to 6.9B on 100B tokens of code and of natural language, with FIM rates 0, 0.25, 0.5, 0.75, 0.9 and 1.0 (the rate ablation used 50B tokens). FIM up to 90% left left-to-right (L2R) test loss and HumanEval unchanged ("FIM-for-free"). At 100% there was degradation.
- **Loss coverage, Sec. 3:** "we keep the loss on all three sections prefix, middle, and suffix, so FIM training does not cause a decrease in the autoregressive learning signal. Preliminary experiments, although not reported here, suggest that this choice is crucial for the FIM-for-free property to hold." Masking the sentinels made no difference, but "it is important to always train on the <EOT> tokens."
- **Fine-tuning finding, Sec. 5:** Teaching FIM to an AR model by fine-tuning is expensive. Of 16 runs on a 100B-token XL model, only the 50B-token, 90%-FIM, 1.0× LR run matched FIM pretraining. They suggest attention-pattern "ossification" as the cause.
- **Their framing of FIM's difficulty:** A FIM test loss on the middle span only is their measure of P(middle | prefix, suffix). FIM is harder than L2R mainly because the model must stop (emit EOT) at the right place.
- **What tercel can learn:**
  - "FIM-for-free" is about keeping *L2R* ability while learning FIM, at pretraining scale. The evidence that all-token loss is what makes it free comes from unreported preliminary experiments. It is a hint, not a measurement.
  - Our L2R examples already carry all-token loss, so the "AR learning signal" Bavarian protected is partly preserved already. E09 tests something narrower: whether *context positions inside FIM examples* add useful signal.
  - Keep the end token in the loss in every arm. It is the stop and abstain decision.
  - Masking sentinels is harmless by their account, so the all-tokens arm may drop the sentinel targets (see 1.2).

### 1.2 InCoder: A Generative Model for Code Infilling and Synthesis
Fried et al., 2023. ICLR 2023. https://arxiv.org/abs/2204.05999
- **What they did:** Causal-masking training of 1.3B and 6.7B models. Spans are moved to the end, and "cross-entropy loss on all tokens except the mask sentinel tokens <Mask:k>, so that the model does not generate these tokens during inference."
- **Inference finding:** Appending an extra `<Mask:1>` in the prompt (a hint that more document follows) "substantially improved the ability of the model to predict <EOM>."
- **What tercel can learn:**
  - This is a second precedent for all-token loss in FIM-style data, with sentinel targets excluded. That is a cleaner definition of the "all tokens" arm than REAL-flag-includes-sentinels.
  - Predicting `<|fim_suffix|>` after the prefix means predicting where a random cut falls, which is noise. Exclude it as a target.

### 1.3 SantaCoder: don't reach for the stars!
Ben Allal et al., 2023. Preprint (BigCode). https://arxiv.org/abs/2301.03988
- **What they did:** A 1.1B model trained on 118B tokens, with context-level, character-level FIM at rate 0.5 and SPM+PSM. "The autoregressive training objective is unchanged," i.e. loss on the whole transformed sequence.
- **Result:** Against a no-FIM run they found "a small but consistent drop": HumanEval pass@100 2–4% lower and MBPP 1% lower. This contradicts strict FIM-for-free at ~1B.
- **What tercel can learn:** At small scale, FIM costs some L2R ability even *with* all-token loss. So all-token loss is not a guarantee against forgetting. Measure L2R CE directly in E09 (our forgetting signal, D037) rather than assuming it.

### 1.4 aiXcoder-7B: A Lightweight and Effective Large Language Model for Code Processing
Jiang et al., 2024 (v3 Jan 2025). Preprint; venue not verified. https://arxiv.org/abs/2410.13187
- **What they did:** Three objectives: NTP, random FIM, and Structured FIM (SFIM). SFIM picks an AST node inside a function, then a span ending at a line end. The loss is written explicitly as `loss_FIM = −log p([prefix; suffix; middle]) − log p([suffix; prefix; middle])`, i.e. over the whole reordered sequence. SFIM is chosen with p=0.7, and PSM/SPM is 30/70.
- **What tercel can learn:** A production code-completion model that, like our data, uses AST-structured middles still trains on the full sequence. None of these papers ablates the mask itself.

### 1.5 Evaluation of LLMs on Syntax-Aware Code Fill-in-the-Middle Tasks (SAFIM)
Gong et al., 2024. ICML 2024. https://arxiv.org/abs/2403.04814
- **What they did:** A benchmark of 17,720 examples (block, control-flow and API completion) from code submitted after April 2022, with syntax-aware truncation. Across 15 LLMs, FIM-pretrained models also did better in L2R mode; e.g. StarCoder beat CodeGen-16B in L2R.
- **Truncation result (Table 3):** Truncation changes rankings. CodeLlama-13B goes from 16.4 to 41.4 pass@1, while the FIM-only InCoder-6B goes from 21.8 to 25.2.
- **What tercel can learn:**
  - The benchmark is relevant; the mask question is not studied.
  - Our abstain/stop behaviour lives in the end token. Score E09 *without* post-processing truncation (and with it, as a second column). A mask change mostly shifts when the model stops, and truncation hides that (see also 1.7).

### 1.6 Structure-Aware Fill-in-the-Middle Pretraining for Code (AST-FIM)
Gong et al., 2025. Preprint. https://arxiv.org/abs/2506.00204
- **What they did:** 1B (500B tokens) and 8B (1–2T tokens) Llama-3-architecture models were pretrained from scratch with FIM rate 0.7, using AST-FIM (single-node + aligned-span masking) vs random-character FIM. At 1B, AST-FIM kept L2R intact (HumanEval+ 15.9 vs 15.9 for pure L2R) while Rand-FIM fell to 11.6. On SAFIM, AST-FIM led Rand-FIM by 4.2–5.3 pts across the three subsets (33.5 vs 28.2 Algorithm, 41.2 vs 36.1 Control, 60.3 vs 56.1 API).
- **Loss wording:** The text says the rearranged sequence is trained "using NLL loss, just like in ordinary left-to-right training". It also says the model "is then trained to predict the middle part using NLL loss". These read as whole-sequence loss, but the paper does not state a mask.
- **Training-loss observation:** AST-FIM training loss sits between Rand-FIM and L2R, i.e. structured middles make FIM sequences "easier".
- **What tercel can learn:**
  - Our data is AST-FIM. The L2R damage seen in Rand-FIM is attributed to broken structure, not to the mask, so AST middles reduce the forgetting risk that motivates all-token loss.
  - Their whole-sequence loss numbers bundle prefix/suffix CE with middle CE. Report middle-only CE separately in E09 so the arms are comparable.

### 1.7 Planning-Aware Code Infilling via Horizon-Length Prediction (HLP)
Ding et al., 2025. EMNLP 2025 (arXiv 2024). https://arxiv.org/abs/2410.03103 · https://aclanthology.org/2025.emnlp-main.1672
- **What they did:** Continued pretraining of DeepSeek-Coder 1.3B/6.7B and StarCoder2 3B/7B (200K steps, batch 512, FIM rate 0.5). The NTP loss (Eq. 2) covers the whole PSM sequence: prefix+suffix, middle and <EOI>.
- **Method:** They add a linear `hlp_head` (L1 loss, λ=0.1) that predicts the normalized remaining middle length (M−t)/M at each *middle* token. Gains are up to 24% relative. SAFIM for DS-1.3B goes from 47.7 to 50.0. Dropping post-processing costs base models 4–10% relative.
- **Ablations, App. A.5/A.6:**
  - HLP on middle tokens only slightly hurt L2R (DS-1.3B HumanEval 26.3 → 25.5). The authors attribute this to "unbalanced training on prefix and suffix parts". Adding an L2R-side head (tokens to end of line) restored it to 26.2 while keeping most of the FIM gain.
  - HLP on all middle tokens beat HLP on the first token only.
  - The raw (unnormalized) target failed.
- **What tercel can learn:**
  - This is the clearest primary evidence that loss which only covers the middle can shift the model away from L2R, even as an auxiliary term.
  - Their remedy was to keep a balanced L2R-side signal, which our L2R examples already provide.
  - HLP is cheap: one linear head of 896 floats for 0.5B, removed at export. It directly targets the stop/abstain decision. Worth a separate experiment, *not* bundled into E09.

### 1.8 Improving FIM Code Completions via Context & Curriculum Based Learning
Sagtani et al., 2025. WSDM 2025. https://arxiv.org/abs/2412.16589
- **What they did:** LoRA fine-tuning (r=8, α=16, LR 3e-4, 1 epoch) of DeepSeek-Coder-1B/6.7B, DeepSeek-Coder-V2-Lite and StarCoder2 3B/7B/15B on curriculum (hard AST node types) and repo-context FIM examples. Gains were "more pronounced for smaller parameter models", and online A/B tests improved.
- **Loss coverage:** The paper does not state which tokens carry loss.
- **What tercel can learn:**
  - Small-model FIM fine-tuning gains come from *which middles* are chosen (hard AST nodes, context), not from the loss mask.
  - This supports keeping E09 a pure mask experiment on fixed data.
  - None on the mask question itself.

### 1.9 Alignment with Fill-In-the-Middle for Enhancing Code Generation (StructureCoder)
Ren et al., 2025. EMNLP 2025. https://aclanthology.org/2025.emnlp-main.419
- **What they did:** DPO on FIM-formatted code blocks split by AST. In Sec. 4.3.2 they ablate *which segments carry the DPO loss* on Qwen2.5-Coder-1.5B-Instruct.
- **Result:** Loss on the suffix hurt on the hardest set (LiveCodeBench); adding prefix loss on top changed nothing.
- **Their argument:** Once the middle differs, suffix likelihood penalizes an unrelated segment. Prefix terms cancel because the prefix is identical in chosen and rejected.
- **What tercel can learn:**
  - This is preference loss, not CE/KD, so it transfers only partly.
  - The mechanism is relevant to PSM CE. Suffix positions in PSM are predicted from prefix only, without the middle (Bavarian Fig. 10 notes "the suffix probability no longer depends on the middle span"). That is a different conditional from deployment, and is the main way suffix loss could add noise rather than signal.
  - E09 could split "all tokens" into prefix-only and prefix+suffix arms if the first result is ambiguous.

---

## Topic 2 — Code-LM technical reports: how they apply FIM loss

None of the five reports states a loss mask for FIM *pretraining* explicitly. All describe it as the Bavarian data transformation trained with the ordinary NTP objective. [INFERENCE] That means loss on the whole transformed sequence.

### 2.1 StarCoder: may the source be with you!
Li et al., 2023. TMLR (12/2023). https://arxiv.org/abs/2305.06161
- **Setup:** 15.5B, character-level FIM, rate 0.5, PSM/SPMv2 50/50, applied to the code inside the metadata template.
- **Loss coverage:** No mask is stated.
- **What tercel can learn:** Confirms 0.5 as the standard rate. No mask evidence.

### 2.2 StarCoder 2 and The Stack v2: The Next Generation
Lozhkov et al., 2024. Preprint (under review at TMLR per PDF header). https://arxiv.org/abs/2402.19173
- **Setup:** Repo-context, file-level FIM. Each repo is a FIM candidate with p=0.5, then each file chunk with p=0.5; metadata is never transformed.
- **Bug report:** StarCoder2-15B underperformed on FIM because "due to an implementation bug, the FIM-rate was smaller than intended for most of the training."
- **What tercel can learn:** Silent data-pipeline bugs in FIM rate and masking are real at the largest labs. Before E09, assert the LOSS/REAL flag counts per example type: abstain = 1 LOSS token; FIM LOSS = len(middle)+1.

### 2.3 Code Llama: Open Foundation Models for Code
Rozière et al., 2023. Preprint (Meta). https://arxiv.org/abs/2308.12950
- **What they did:** Infilling trained by causal masking: "the reordered sequence is predicted autoregressively". FIM rate 0.9, PSM/SPM 50/50, only on documents not cut across contexts.
- **Results:** Table 5: FIM had no cost on AR test loss (0.408 vs 0.407 at 7B) but a small pass@k cost, up to 3.3 points pass@100 at 13B. Code Llama-Python models were fine-tuned *without* infilling.
- **What tercel can learn:**
  - Test loss can be flat while pass@k moves. In E09, judge forgetting by L2R pass@k or exact match, not L2R CE alone.
  - A model that already learned FIM can lose much of it if fine-tuned without FIM. In tercel, ternarization plays a similar role.

### 2.4 DeepSeek-Coder: When the Large Language Model Meets Programming
Guo et al., 2024. Preprint. https://arxiv.org/abs/2401.14196
- **What they did:** An ablation on DeepSeek-Coder-Base 1.3B (Python subset): FIM 0%, 50%, 100% PSM, and 50% MSP. 100% FIM was best on HumanEval-FIM but weakest on L2R completion. They chose 50% PSM, document-level, `<｜fim_start｜>pre<｜fim_hole｜>suf<｜fim_end｜>mid<|eos_token|>`.
- **Loss coverage:** No mask is stated.
- **What tercel can learn:** At 1.3B there is a measurable FIM/L2R trade-off driven by the *share of training tokens* spent on FIM. A middle-only mask on FIM examples also shifts that share: L2R tokens dominate the loss even more, since middles are short. This is the confound E09 must control (see Synthesis).

### 2.5 Qwen2.5-Coder Technical Report
Hui et al., 2024. Preprint. https://arxiv.org/abs/2409.12186
- **Pretraining:** File-level FIM in the 5.2T-token, 8K-context stage (`<|fim_prefix|>…<|fim_suffix|>…<|fim_middle|>…<|endoftext|>`), then repo-level FIM in the ~300B long-context stage. No FIM rate and no mask are stated.
- **Post-training "Mixed Tuning":** "a majority of standard SFT data and a small part of FIM instruction samples". Middles are tree-sitter-extracted logic blocks, i.e. AST-FIM, like ours. The SFT loss mask is not stated.
- **What tercel can learn:**
  - Our base model and token format come from here. The base model saw FIM with (inferred) whole-sequence loss for trillions of tokens, so its prefix/suffix-position predictions in FIM format are already trained.
  - Our teacher was then fine-tuned 50M tokens with middle-only loss. [INFERENCE] Its distributions at context positions are therefore mostly inherited from the base model.
  - KD at those positions in E09 distils base-model L2R behaviour, not the AST-FIM fine-tune.

---

## Topic 3 — Instruction tuning: prompt-loss masking vs loss on all tokens

FIM maps onto instruction tuning as prompt = prefix+suffix and response = middle+end. FIM is an extreme *short-completion* case: middles are usually a small fraction of the example. Rare long-middle examples can approach parity, and abstain examples have a response of one token.

### 3.1 Instruction Tuning With Loss Over Instructions (Instruction Modelling, IM)
Shi et al., 2024. NeurIPS 2024. https://arxiv.org/abs/2405.14394
- **What they did:** LLaMA-2-7B/13B and others trained on 7+ instruction sets (Alpagasus, LIMA 1,030 examples, Code Alpaca, Less MMLU Chat, …) and evaluated on 21 benchmarks. Loss on instruction+output (IM) beat output-only loss in many settings; AlpacaEval 1.0 more than doubled in the best case.
- **Two drivers:** (1) a high instruction-to-output length ratio; (2) few training examples.
- **Mechanism:** Reduced overfitting. IM had higher train loss but lower test loss, and its outputs were less similar to the training data. KL-to-base regularisation could *not* substitute, because it hurt instruction following.
- **What tercel can learn:**
  - FIM examples sit at the favourable end of driver (1).
  - Driver (2) is weaker for us: about 50M tokens and many examples, though the *student* has lost capacity to ternarization.
  - Expect the all-tokens arm to have higher train middle-CE but possibly lower held-out middle-CE. Log both, because a train-loss comparison alone will favour the middle-only arm by construction.

### 3.2 Instruction Fine-Tuning: Does Prompt Loss Matter?
Huerta-Enochian & Ko, 2024. EMNLP 2024. https://arxiv.org/abs/2401.13586 · https://aclanthology.org/2024.emnlp-main.1267
- **What they did:** 60 runs: LLaMA-1/2 7B × 3 Alpaca variants × 10 prompt-loss weights (PLW). Datasets were split by generation ratio R_g = completion/prompt length; AlpacaDataShort has R_g = 0.08.
- **Result on short-completion data:** Performance had a statistically significant *negative quadratic* relation to PLW. Small PLW (0.01–0.5) was best on multiple-choice and short-generation benchmarks; PLW ≈ 1 was best on long-generation benchmarks.
- **Explanation:** Small non-zero PLW preserves pretrained weights; large PLW reduces overfitting and lengthens generations. Weight decay and other common regularisers did not replicate the effect.
- **What tercel can learn:**
  - This is the closest analogue to E09, and R_g for FIM is in their "short" regime.
  - It argues for a *weighted* arm (context weight ≈0.1–0.3), not just 0 vs 1.
  - Their "PLW=1 lengthens generations" is a warning for us. Context loss could change stopping, i.e. abstain rate and over-long middles. Track mean generated middle length and the abstain confusion matrix per arm.

### 3.3 On the Effect of Instruction Tuning Loss on Generalization (Weighted Instruction Tuning, WIT)
Chatterjee et al., 2025. TACL 2025. https://arxiv.org/abs/2507.07817 · https://aclanthology.org/2025.tacl-1.62.pdf
- **What they did:** A grid of λ_p, λ_r ∈ {0, 0.2, …, 1.0} over 5 models (Llama-3.2-1B, Gemma-2-2B, Llama-3.2-3B, Mistral-7B, Llama-3-8B) × 3 datasets (LIMA, Alpaca-Cleaned, Tülu-v2).
- **Results:** Conventional masking (0, 1) was "never the optimal choice". Full loss (1, 1) was optimal in only 1 of 15 model×dataset combinations. Low-to-moderate λ_p with moderate-to-high λ_r was best; average optimal λ_p ≈ 0.2–0.36 and λ_r ≈ 0.5–0.6 by dataset. The average relative gain over (0, 1) was +6.55%. It was also a better start for subsequent preference tuning.
- **What tercel can learn:**
  - Includes a 1B model, the closest scale in this topic to our 0.5B.
  - Replicates 3.2 with a larger grid and points to the same conclusion: the interesting arm is λ_context ≈ 0.2, and the binary E09 may miss the optimum on both sides.
  - Caveat: these are instruction benchmarks with full-precision students, not FIM exact match with ternary students.

### 3.4 Rho-1: Not All Tokens Are What You Need
Lin et al., 2024. NeurIPS 2024. https://arxiv.org/abs/2404.07965
- **What they did:** Selective Language Modeling: train only on the top-k% of tokens by excess loss (current model − reference model). 60% for TinyLlama-1.1B and 70% for 7B on 15B OpenWebMath tokens. Few-shot math accuracy improved by up to 30% absolute, matching DeepSeekMath with 3% of the tokens. An ablation found ~60% selection best.
- **What tercel can learn:**
  - This is the opposite direction from all-token loss: dropping uninformative tokens *helps* when a reference model is available.
  - We have a teacher, which is a natural reference model.
  - [INFERENCE] A middle-ground arm could weight context tokens by teacher–student KL or excess loss, instead of a flat λ. That is a follow-up, not E09.

---

## Topic 4 — Distillation: which positions get the KD loss

### 4.1 MiniLLM: Knowledge Distillation of Large Language Models (on-policy reverse-KL)
Gu et al., 2023/2024. Peer-reviewed; venue not verified in text (see unverified list). https://arxiv.org/abs/2306.08543
- **What they did:** Reverse-KL policy-gradient distillation over *response* tokens y given prompt x (GPT-2 / OPT / LLaMA students, 120M–13B). The response-only KD is combined with a separate LM loss L_PT on a pretraining corpus.
- **Ablation (App.):** Removing L_PT dropped canonical-NLP accuracy for 1.3B from 70.2 to 65.7 (7B: 78.8 → 74.3). Instruction-following was essentially unchanged (52.8 vs 53.2).
- **What tercel can learn:**
  - Response-only KD is the norm in task distillation. Labs then *add back* an all-token LM loss to stop forgetting, from a separate corpus.
  - Our L2R examples already play L_PT's role. The question is whether FIM-context tokens add anything beyond that, or whether the L2R share should simply be tuned.

### 4.2 On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD)
Agarwal et al., 2024. ICLR 2024. https://arxiv.org/abs/2306.13649
- **What they did:** The token-level divergence (Eq. 2) is averaged over *output* positions only: (1/L_y) Σ_n D(p_T(·|y<n, x) ‖ p_S(·|y<n, x)). Mixing in student-generated outputs (on-policy) beat supervised KD and SeqKD on T5 summarization, translation and GSM8K, with JSD/reverse-KL variants.
- **What tercel can learn:**
  - Silent on prompt-position KD: it is never tested.
  - The relevant lesson for FIM is exposure bias *in the middle*, which is where on-policy middles would help. Context positions are always teacher-forced ground truth, so KD there has no exposure-bias benefit.

### 4.3 DistiLLM: Towards Streamlined Distillation for Large Language Models
Ko et al., 2024. ICML 2024. https://arxiv.org/abs/2402.03898
- **What they did:** Skew KL / skew reverse KL plus an adaptive off-policy schedule for student-generated outputs; GPT-2, OPT and OpenLLaMA students. KD is on responses. Following Gu et al. and Ouyang et al., "we add a language modeling loss to the OpenWebText corpus for all experiments."
- **What tercel can learn:**
  - Same pattern as MiniLLM: response-position KD plus an all-token LM term on generic text.
  - Skew KL is a cheap fix if LD on low-probability context tokens destabilises the ternary student. [INFERENCE]

### 4.4 BitNet Distillation (BitDistill)
Wu et al., 2025. Preprint (Microsoft Research). https://arxiv.org/abs/2510.13998
- **Recipe:** Stage 1 SubLN. Stage 2 continued pretraining on 10B FALCON tokens. Stage 3 distillation fine-tuning, with logit KD defined on P(y_i | x_i) for downstream (x, y) pairs (Eq. 8) and MiniLM attention-relation distillation summed over *all |x| positions* at a single layer (Eq. 11). Tasks are classification (MNLI, QNLI, SST-2) and CNN/DM summarization, with max sequence length 512.
- **What tercel can learn:**
  - Our recipe's source applies LD to targets (≈ our LOSS flag) and AD over all positions (≈ our window). Current tercel matches BitDistill.
  - BitDistill's all-token LM signal comes from Stage 2 (10B tokens), which tercel's 50M-token budget cannot afford.
  - [INFERENCE] All-token CE on FIM context is a cheap partial stand-in for Stage 2. That is the strongest *ternary-specific* reason to expect the all-tokens arm to help. Expect the effect, if any, early in training and on L2R CE.

### 4.5 Token-Scaled Logit Distillation for Ternary Weight Generative Language Models (TSLD)
Kim et al., 2023. NeurIPS 2023. https://arxiv.org/abs/2308.06744
- **What they did:** Ternary QAT of GPT-2/OPT (125M–6.7B) and LLaMA. Logit KD and ground-truth CE over all N input tokens (Eq. 5).
- **Findings:**
  1. Causal attention makes quantization error accumulate toward later tokens.
  2. Logit KD + GT CE overfits, because high-confidence teacher tokens duplicate the GT signal.
  3. Scaling per-token KD by teacher confidence/entropy fixes it.
- **What tercel can learn:**
  - Direct ternary evidence that dense, all-position logit KD is the default for ternary generative QAT.
  - The *risk* of adding many easy, high-confidence tokens is overfitting/redundancy, not dilution. FIM context tokens (copying identifiers, boilerplate) are largely high-confidence.
  - If the all-tokens arm uses LD, consider TSLD-style token scaling, or apply LD to context and CE only to the middle (an arm in the design below).
  - Error accumulating at later positions matters: middles come last in PSM, after long contexts.

### 4.6 Pre-training Distillation for Large Language Models: A Design Space Exploration
Peng et al., 2025. ACL 2025. https://arxiv.org/abs/2410.16215 · https://aclanthology.org/2025.acl-long.181
- **What they did:** All-token KD during pretraining: GLM-4-9B teacher, 1.9B–6.8B students, 100B–500B tokens. Logits truncated top-p 0.95 / top-k 100, with loss (1−α)·LM + α·KD.
- **Findings:** Gains are consistent. Larger students benefit more, and a bigger teacher is not always better. A higher KD proportion helps while LR is at its maximum (WSD).
- **What tercel can learn:**
  - All-position KD helps when the goal is general LM quality. The smaller the student, the smaller the gain, which is relevant at 0.5B ternary.
  - Top-k=100 truncation makes all-position LD affordable if E09 shows it is worth it.
  - In our fused kernel, the LM head runs only on LOSS positions. Running it on all REAL positions multiplies head FLOPs by roughly total/LOSS tokens. [INFERENCE: ratio depends on our middle-length distribution.]

---

## Synthesis

- **No paper ablates "middle-only vs all tokens" for FIM CE, and none does it for FIM distillation.**
  - The only direct statement is Bavarian et al.'s *unreported* preliminary result that all-token loss is "crucial" for FIM-for-free in pretraining.
  - Every FIM pretraining recipe (InCoder, SantaCoder, Code Llama, aiXcoder, HLP, AST-FIM) uses whole-sequence loss. InCoder excludes sentinels, and the remaining tech reports are inferred to do the same.
  - Practice is uniform, but untested in the fine-tuning/distillation regime E09 is about.
- **The protective effect people cite is for L2R ability, not FIM quality.**
  - HLP's middle-only auxiliary loss nudged L2R down, and a balancing L2R-side head fixed it. MiniLLM and DistiLLM add an all-token LM loss to preserve general ability.
  - tercel already has all-token L2R examples. Prediction: the all-tokens arm changes L2R CE more than FIM exact match, and the FIM gain, if any, is small.
- **The instruction-tuning literature is the best analogue, and it says the optimum is neither 0 nor 1** (Huerta-Enochian; WIT).
  - Short-completion data (completion/prompt ≈ 0.08 at the extreme), which is our FIM regime, favours a small non-zero prompt weight, roughly 0.01–0.5, most often ≈0.2–0.3.
  - Full weight helps long generation and lengthens outputs, which for us means stopping/abstain behaviour may move.
- **Distillation literature is silent on prompt-position KD.**
  - GKD, MiniLLM, DistiLLM and BitDistill put logit KD on target positions only. TSLD and pretraining-distillation put it on all positions.
  - Nobody compares the two. Ternary-specific evidence (TSLD) says dense KD is the default, but high-confidence tokens cause redundancy/overfitting with CE. FIM context tokens are mostly such tokens.
- **There are mechanistic reasons to treat suffix positions separately.** In PSM, suffix tokens are predicted without the middle (Bavarian Fig. 10), a conditional never used at deployment. Preference-loss work found suffix loss harmful and prefix loss neutral (StructureCoder). Sentinel targets (`<|fim_suffix|>` after the prefix = cut-point guessing) are noise and should be excluded (InCoder; Bavarian: sentinel masking does not matter).
- **The main confound is normalization.** If the all-tokens arm averages over all REAL tokens, the middle and end-token gradient shrinks by the context/middle ratio, often 10× or more. Abstain examples drop from 1/N_LOSS to 1/N_REAL weight each. Any result would mix "more signal" with "much smaller effective LR on the task".
- **Suggested E09 design** (same data, seeds, steps and LR; ≥2 seeds per arm, given 50M-token noise):
  - **A, current:** CE+LD on middle+end (LOSS flag).
  - **B, all-tokens:** CE+LD on all REAL tokens except sentinel targets. Normalize so the middle+end term keeps the A-arm scale: loss = L_mid + λ·L_ctx with each term mean-normalized over its own tokens and λ=1. Also run the naive pooled mean once to show the confound.
  - **C, weighted:** λ_ctx = 0.2 (WIT/PLW optimum region).
  - **D, split:** CE on middle+end only, LD on all context tokens. This isolates whether the gain is teacher knowledge at context positions, which BitDistill/TSLD would predict.
  - Optional **E, prefix-only:** context loss on prefix only, if B ≠ A and the cause is unclear.
  - **Metrics:**
    - Held-out middle-only CE and KL to the teacher;
    - SAFIM / our FIM exact match *without* truncation (plus with);
    - Abstain precision/recall and the end-token probability at position 0;
    - Mean generated middle length vs reference;
    - L2R held-out CE and an L2R pass@k (Code Llama: loss can hide pass@k shifts);
    - Wall-clock and tokens/s, since the LM head on all positions costs extra.
- **Where the literature points:** expect A ≈ B on FIM exact match, B ≥ A on L2R CE, and C or D best overall. If B wins clearly, the likely reason is the missing BitDistill Stage-2 continued pretraining, not FIM per se. In that case compare against simply raising the L2R share before adopting B.

## Claims I could not verify

- Bavarian et al.'s "all-token loss is crucial for FIM-for-free" rests on experiments the paper says were not reported. There are no numbers to check.
- What loss mask StarCoder, StarCoder2, DeepSeek-Coder and Qwen2.5-Coder actually used for FIM pretraining. None states it. "Whole sequence" is my inference from "follow Bavarian et al." and "unchanged autoregressive objective".
- What loss mask Qwen2.5-Coder used for its FIM instruction samples in "Mixed Tuning". Not stated.
- AST-FIM's exact mask. The text says both "just like in ordinary left-to-right training" and "trained to predict the middle part". The GitHub API call to inspect gonglinyuan/ast_fim returned nothing, so I could not check the code.
- Whether BitDistill's released code applies LD to all positions or only to targets. The paper's Eq. 8 writes P(y|x); I did not read the code.
- The venues of MiniLLM (I believe ICLR 2024) and aiXcoder-7B (I believe ICSE-SEIP 2025). The opened PDFs do not print the venue.
- Sagtani et al. do not state their loss mask, so their small-model gains cannot be attributed to either choice.
- That Qwen2.5-Coder-0.5B specifically (not only the series) was pretrained with FIM. The report describes FIM for the series without per-size exceptions.
- I found no 2025 Ding et al. FIM-planning paper separate from HLP (arXiv 2410.03103, EMNLP 2025). If the task meant another paper, it is not covered.
