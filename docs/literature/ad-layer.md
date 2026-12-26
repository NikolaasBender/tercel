# Which layer(s) to use for attention-relation distillation? (E08, claim C10)

Scope: the layer (or layers) where tercel applies the MiniLM-style Q/K/V relation KL ("AD") between the bf16 FIM teacher and the ternary student. Both are Qwen2.5-Coder-0.5B: 24 layers, 14 query heads, 2 KV heads, head dim 64, so the K/V width is only 128. Today tercel uses `ad_layer = -1` (0-indexed layer 23) with natural heads. The plan for E08 is a sweep over the last 3–4 layers. C10 states: "later layers are better targets for AD on FIM".

Conventions: layer indices are **0-indexed** unless marked "(1-indexed)". "Peer-reviewed" means the venue is shown on the arXiv page or in the ACL Anthology. "Preprint" means no venue was found.

---

## A. Where "one layer, near the top" comes from: the MiniLM line

### 1. MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers
Wang, W. et al., 2020. NeurIPS 2020 (peer-reviewed). <https://arxiv.org/abs/2002.10957>

- **What they did.** They distilled BERT-base into smaller students (6/4/3 layers × 384 hidden), using only the **last** teacher layer. The targets were the attention distributions (Q·K) and value relations (V·V), mapped onto the student's last layer. Their Table 7 compares this with TinyBERT-style uniform layer-to-layer distillation. Average dev score over SQuAD2/MNLI/SST-2:
  - 6×384: last layer 81.9 vs layer-to-layer 81.3;
  - 4×384: 80.0 vs 79.0;
  - 3×384: 78.1 vs 77.0.
- **Their reasoning.** Distilling only the last layer gives the student "more flexibility" and avoids searching for a layer mapping.
- **What tercel can learn.** This is the origin of the single-layer rule that BitDistill copies. The evidence comes from a **smaller, differently shaped student**, task-agnostic pre-training, and encoders. It does not compare last vs. upper-middle, and it does not cover same-architecture QAT. MiniLM supports "one layer beats all layers". It is weak evidence for "the last layer in particular".

### 2. MiniLMv2: Multi-Head Self-Attention Relation Distillation for Compressing Pretrained Transformers
Wang, W. et al., 2021. Findings of ACL-IJCNLP 2021 (peer-reviewed). <https://arxiv.org/abs/2012.15828>

- **What they did.** They generalised MiniLM to Q-Q, K-K and V-V relations with arbitrary "relation heads". This is the exact loss in BitDistill's Algorithm 1 and in tercel. They then swept which **teacher** layer feeds the student's last layer:
  - **base-size teachers (12 layers):** the **last** layer is best;
  - **large-size teachers (24 layers):** an **upper-middle** layer is best. That is layer 21 (1-indexed) for BERT-large / BERT-large-wwm, and layer 19 (1-indexed) for RoBERTa-large and XLM-R-large.
- **Table 4** (BERT-large-wwm teacher, 12×384 student, avg of SQuAD2/MNLI/SST-2): MiniLM with last layer 85.0 → with upper-middle layer 85.7 → full MiniLMv2 86.2.
- **Table 8:** more relation heads help.
- **What tercel can learn.**
  - The teachers that favoured upper-middle layers have **exactly 24 layers, as our teacher does**. Their best layers translate to tercel indices **20** (BERT-large) and **18** (RoBERTa / XLM-R). Index 20 falls inside the planned "last 4" sweep; index 18 falls just outside it.
  - Their "base → last, large → upper-middle" split is by model size and depth, not by task. A 0.5B, 24-layer decoder does not clearly sit on either side, so the sweep should reach at least down to 18.
  - Caveat: the student was always a smaller model mapped to its own last layer, never a same-shape student.
  - Relation-head count mattered in their study. Tercel's K/V relations use only 2 heads × 64 dims (`docs/student.md`). That choice is itself a hyperparameter the literature does not test at this size.

### 3. A Comparative Analysis of Task-Agnostic Distillation Methods for Compressing Transformer Language Models
Udagawa, T. et al., 2023. EMNLP 2023 Industry Track (peer-reviewed). <https://aclanthology.org/2023.emnlp-industry.3/>

- **What they did.** They independently reproduced output-distribution (OD), hidden-state (HS, several layer mappings) and MiniLMv2 attention-relation (MHA) transfer, across 4 student architectures, monolingual and multilingual. For MHA they tried only the last three teacher layers (L, L−1, L−2) into the student's last layer.
  - The upper-middle **(L−1) or (L−2)** gave the best results, consistent with MiniLMv2.
  - MHA transfer generally beat HS, which beat OD.
- **What tercel can learn.** This is an independent replication that "one or two below the top" beats "the top" for relation distillation (encoders, task-agnostic). For tercel that means index 21 or 22 vs 23. It supports including at least 21 and 22, which the planned sweep already covers. It says nothing about layers below L−2.

---

## B. Layer mapping and layer selection in general (mostly encoders)

### 4. TinyBERT: Distilling BERT for Natural Language Understanding
Jiao, X. et al., 2020. Findings of EMNLP 2020 (peer-reviewed). <https://arxiv.org/abs/1909.10351>

- **What they did.** Layer-to-layer distillation of embeddings, hidden states (MSE) and **unnormalised attention scores** (MSE) at every mapped layer, with a uniform map g(m) = 3m for a 4-layer student of a 12-layer BERT, applied at both pre-training and fine-tuning time.
- **Table 4 (TinyBERT4, average of MNLI-m/mm, MRPC, CoLA):**
  - uniform 75.6;
  - top-only (last 4 teacher layers) 70.9;
  - bottom-only 71.3.
  - Top beat bottom on MNLI but lost on MRPC and CoLA. They conclude that different tasks need knowledge from different depths.
- **What tercel can learn.** This is the main counter-evidence to "top layers are always best". When every student layer is matched, the best layer set depends on the task, and spreading across depth won. It is still a different regime from ours (shallow student, all-layer matching, MSE on raw scores), and BitDistill reports that all-layer AD is worse than single-layer AD in ternary QAT (entry 7). One takeaway: an **"all layers" arm is cheap to add** and directly tests BitDistill's single-layer claim on FIM.

### 5. Revisiting Intermediate Layer Distillation for Compressing Language Models: An Overfitting Perspective
Ko, J. et al., 2023. Findings of EACL 2023 (peer-reviewed). <https://aclanthology.org/2023.findings-eacl.12/>

- **What they did.** They compared three schemes for distilling attention-head (MHA, KL) and intermediate-representation (IR, MSE) knowledge from BERT-base to BERT-small on GLUE:
  - last-Transformer-layer distillation (L-ILD);
  - uniform layer-to-layer distillation (U-ILD);
  - many-to-many mapping.
- **Findings.** Layer-to-layer intermediate distillation **overfits the training set**. Distilling **only the last layer** generalises better, and the paper recommends it as the mapping. They add a consistency-regularised variant (CR-ILD).
- **What tercel can learn.** It gives the mechanism behind "single layer": intermediate matching acts as a strong constraint that can overfit. Our 50M-token sweeps on one fine-tuning distribution (AST-FIM plus 7% abstain) is the regime where overfitting matters most. **E08 should log train-vs-held-out AD loss and LD per arm**, so that a layer that "wins" by over-constraining shows up. Note that the evidence is again encoder fine-tuning with a smaller student.

### 6. Revisiting Intermediate-Layer Matching in Knowledge Distillation: Layer-Selection Strategy Doesn't Matter (Much)
Wen, Y. et al., 2025. Findings of IJCNLP-AACL 2025 (peer-reviewed). <https://aclanthology.org/2025.findings-ijcnlp.105.pdf>

- **What they did.** Controlled comparison of forward, reverse, all-to-one (middle layer) and random-order hidden-state matching. Models: BERT, BART, T5, and **Qwen3-8B → 10-layer student**. Students were either randomly initialised or weight-copied.
- **Results with weight-copied BERT on MNLI-m:**
  - no matching 77.4;
  - forward 79.7, reverse 79.2, all-to-one 79.4, random 79.0.
  - Seed std is about 0.5 (weight-copied) and about 1.4 (random init).
- **Results with Qwen3:**
  - HellaSwag: none 35.2, forward 37.9, reverse 35.0;
  - CoQA: none 33.7, reverse 37.7.
- **Their explanation.** From the student's side, teacher layers form acute angles with each other, so matching any of them pulls the student in a similar direction.
- **What tercel can learn.** This is the most important caution for E08. Even with a decoder LLM, *whether* you match moved results more than *which layer*. Differences between strategies were about the size of seed noise. Their setup is the closest published regime to ours: weight-copied student with logit KL plus a matching term.
- **Recommendations that follow:**
  - E08 needs a **γ = 0 (no AD) control arm**;
  - E08 needs **seed replicates**, or at least a measured seed std, before C10 can be claimed;
  - the prior for "the layer matters a lot" should be low.
- They matched activations, not Q/K/V relations, and used KD fine-tuning, not QAT. [INFERENCE] The acute-angle argument should carry over to relation matrices, since adjacent layers' Q/K/V geometry is similar.

---

## C. Ternary / quantised decoders (closest to our setting)

### 7. BitNet Distillation (BitDistill)
Wu, X. et al., 2025. arXiv preprint. <https://arxiv.org/abs/2510.13998> · code: only in the unmerged PR <https://github.com/microsoft/BitNet/pull/382> (checked 2026-12-26; the earlier `tree/main/bitdistill` link returns 404)

- **What they did.**
  - Pipeline: SubLN, then 10B-token continued pre-training, then CE + logit KL (τ = 5) + MiniLMv2 Q/K/V relation KL at **one layer**.
  - Base models: Qwen3 0.6B/1.7B/4B, plus Qwen2.5-0.5B and Gemma3-1B.
  - Tasks: MNLI/QNLI/SST-2 and CNN/DM. γ = 1e5 for classification, 1e3 for summarisation.
  - Ablation (Table 6, MNLI, 0.6B): neither 86.73, LD 87.32, AD 87.67, both 88.17.
- **Layer choice (§4.4, Fig. 3b).** They argue that "a single layer gives the 1.58-bit student more optimization flexibility" than all layers. Their Fig. 3b sweeps every single layer of **Qwen3-0.6B (28 layers) on MNLI without continued pre-training**. Stated findings:
  1. one layer beats all layers;
  2. the choice of layer matters a lot;
  3. later layers tend to be better.
- **My reading of the heatmap** (approximate, ±0.1):
  - range about 86.2–88.0;
  - worst: layers 1 (~86.2), 0 (~86.4) and 7 (~86.9);
  - best: **16 and 23 (~88.0)**, then 11, 15 and 25 (~87.9);
  - layer 24 dips to ~87.25; the last layer, 27, is ~87.8.
  - Single run, no error bars, and no number is shown for the all-layers arm.
- **Released script.** The example launch for Qwen3-1.7B (28 layers) passes `distill_layer = 24`, i.e. **L−4**, not the last layer. The trainer applies it to the same index in the student.
- **Other implementation details** (`trainer.py`):
  - relations are cosine similarities with softmax at temperature 1;
  - there is no causal or padding mask;
  - `split_head_number` defaults to 32.
- **What tercel can learn.**
  - C10 is a hypothesis *derived from* this figure. The figure says "later half", not "last layer". The spread between single layers (~1.8 pt) is as large as the whole AD gain (+0.94 alone, +0.85 on top of LD), and seed noise is unmeasured.
  - Mapped by relative depth onto our 24 layers: their two peaks (16/28 and 23/28) are **≈ 13–14 and ≈ 19–20**, and their script's L−4 is **19 or 20**.
  - Two consequences for the plan:
    - a sweep restricted to 20–23 would miss the mid-depth peak and MiniLMv2's 18;
    - the per-layer curve is non-monotone (their L−3 is a dip), so do not interpolate between adjacent arms.
  - Their `split_head_number = 32` would give Qwen2.5-0.5B's 128-wide K/V only 4 dimensions per relation head. That is not transferable; tercel's natural-head choice avoids it.

### 8. Token-Scaled Logit Distillation for Ternary Weight Generative Language Models (TSLD)
Kim, M. et al., 2023. NeurIPS 2023 (peer-reviewed). <https://arxiv.org/abs/2308.06744>

- **What they did.** Ternary QAT of GPT-2 (0.1–1.5B) and OPT (0.1–6.7B), comparing layer-to-layer KD (hidden-state MSE plus attention-score MSE at every layer, plus logits) against logit KD and their token-scaled logit KD.
- **Ternary PTB perplexity:**

  | Model | FP16 | L2L + logit | Logit only | TSLD |
  |---|---|---|---|---|
  | GPT-2 0.1B | 20.91 | 23.79 | 22.84 | 21.74 |
  | OPT-1.3B | 13.75 | 17.62 | 14.80 | 14.60 |

- **Their analysis.** Causal attention makes quantisation error accumulate toward later tokens. L2L KD forces middle layers to copy the teacher and then fails to match the final logits. Logit KD lets middle-layer attention *deviate* from the teacher, which compensates for the accumulated error, and still recovers the final distribution.
- **What tercel can learn.**
  - This is direct ternary, decoder-only evidence that **forcing intermediate attention to match can hurt**.
  - It suggests a "less constraint is better" prior: one layer, modest γ, and a γ = 0 control.
  - [INFERENCE] Pinning layer 23 constrains the layer that most directly feeds the logits, which is exactly where TSLD's logit-KD student diverged from the teacher's middle layers. It is an open question whether a late AD layer conflicts with LD less or more than a mid-depth one. E08 should log LD and CE alongside the AD loss to see any conflict.
  - This was all-layer MSE on raw scores, not single-layer relation KL.
  - FIM-specific angle: the middle tokens are the *latest* tokens in PSM order, which is where TSLD's accumulated error is largest.

### 9. LLM-QAT: Data-Free Quantization Aware Training for Large Language Models
Liu, Z. et al., 2023. arXiv preprint (widely cited). <https://arxiv.org/abs/2305.17888>

- **What they did.** QAT of LLaMA 7–30B on teacher-generated data. Table 5 ablates KD targets on LLaMA-7B (W4A6):
  - logits only: avg zero-shot 63.1, Wiki2 PPL 10.8;
  - logits + attention: 61.1, PPL 12.2;
  - logits + hidden: 34.9;
  - logits + hidden + attention: 38.2.
  - Their conclusion: attention or hidden-layer distillation "hampers the performance", so they use logits only.
- **What tercel can learn.** This is a second decoder-QAT data point where adding attention matching to logit KD **hurt**. The text does not say which layers or which loss form were used (see "Could not verify"). Do not assume AD helps FIM; E08 must include no-AD.

---

## D. Which layers carry code / syntax structure?

### 10. AST-Probe: Recovering Abstract Syntax Trees from Hidden Representations of Pre-trained Language Models
Hernández López, J. A. et al., 2022. ASE 2022 (peer-reviewed). <https://arxiv.org/abs/2206.11719>

- **What they did.** They probed CodeBERT, GraphCodeBERT, CodeT5 (encoder), CodeBERTa and RoBERTa (all 12 layers) for a low-dimensional "syntactic subspace" from which the full AST can be recovered. AST recovery F1 **peaks in the middle layers**, and the subspace is much smaller than the hidden size.
- **What tercel can learn.** In encoder models, full-tree syntax lives mid-depth, not at the top. If AD is meant to transfer "code structure" (the BitDistill rationale: attention captures structural dependencies), the structure argument points to **mid-depth (≈ 10–14 of 24)**, not layer 23. Caveat: encoders only, hidden states rather than attention relations.

### 11. Probing Pretrained Models of Source Codes
Troshin, S. & Chirkova, N., 2022. BlackboxNLP 2022 (peer-reviewed). <https://aclanthology.org/2022.blackboxnlp-1.31/>

- **What they did.** Per-layer linear probes on syntax, namespace, data-flow, algorithm and readability tasks for CodeBERT, GraphCodeBERT, CodeT5, PLBART, BERT and the **decoder-only CodeGPT2** (117M, 12 layers).
  - **Middle layers (4–10 of 12)** give the most informative representations for syntax- and data-flow-related tasks.
  - The **last layers** win only on variable-name prediction, which is close to the pre-training (token-prediction) objective.
- **What tercel can learn.** The one 12-layer decoder in the study follows the same pattern: structure mid-depth, next-token-like information at the top. FIM is a token-prediction task, so the top layers carry "what to emit" and the middle layers carry "how the code is structured". [INFERENCE] An AD arm at about 55–70% depth (13–16 of 24) tests the structure hypothesis; the last layer tests the output-geometry hypothesis.

### 12. Neuron-Guided Interpretation of Code LLMs: Where, Why, and How?
Yin, Z. et al., 2025/2026. Accepted at FSE 2026 (per arXiv comment). <https://arxiv.org/abs/2512.19980>

- **What they did.** Layer-wise analysis of **Llama-3.1-8B and Qwen2.5-Coder-32B** (decoder code LLMs) on C++/Java/Python/Go/JS during generation.
  - AST-node prediction from hidden states is **highest in the earliest layers**, falls to a minimum around layer 9/32 (Llama) and 36/64 (Qwen-Coder-32B), then **recovers in the higher layers**. They attribute the recovery to the model needing to reconstruct syntactically valid output.
  - Language-agnostic "concept layers" sit mid-depth: 8–15 (Llama), 31–43 (Qwen-Coder-32B).
- **What tercel can learn.** This is the only decoder code-LLM evidence found, and it comes from **our model family** (at 32B). It suggests three regimes:
  - early layers: surface syntax;
  - middle (~50–67% depth): abstract semantics;
  - upper layers: syntax re-materialised for output.
  - For a 24-layer Qwen2.5-Coder this maps very roughly to: concept band ≈ 12–16, syntax recovery ≈ 18–23 [INFERENCE: depth scaling from 64 to 24 layers is not established].
  - The upper "output syntax" band supports C10's *spirit*, as a band rather than the single last layer.

---

## Also checked (briefly; each opened and verified)

- **DistilBERT** (Sanh et al., 2019, NeurIPS EMC² workshop): <https://arxiv.org/abs/1910.01108>
  - What it did: initialises the student by taking every other teacher layer and adds a cosine loss on final hidden states.
  - For tercel: no layer-selection study. Weight-copy initialisation is the regime where Wen et al. found matching gives only about +2 points.
- **TED: "Less is More: Task-aware Layer-wise Distillation"** (Liang et al., ICML 2023): <https://arxiv.org/abs/2210.01351>
  - What it did: on GPT-2 (12 → 6 layers, OpenWebText PPL), plain layer-wise distillation (LWD) was *worse* than logit KD (29.7 vs 29.1); TED's learned task-aware filters helped (28.5).
  - For tercel: raw every-layer matching in a decoder does not beat logit KD unless the matched signal is filtered to the task.
- **MiniLLM** (Gu et al., ICLR 2024): <https://arxiv.org/abs/2306.08543>
  - What it did: reverse-KL on-policy distillation; logit-level only.
  - For tercel: no layer evidence. It shows that state-of-the-art decoder KD effort goes into the logit loss, not intermediate matching.
- **DistiLLM** (Ko et al., ICML 2024): <https://arxiv.org/abs/2402.03898>
  - What it did: skew-KL plus adaptive off-policy distillation; logit-level only.
  - For tercel: same as MiniLLM.
- **Minitron: Compact Language Models via Pruning and KD** (Muralidharan et al., NeurIPS 2024): <https://arxiv.org/abs/2407.14679>
  - What it did: best practices #6/#7 say to use logit-only KD "when depth isn't reduced significantly", and to add intermediate-state losses only for heavy depth pruning. They saw no gain from intermediate losses for Minitron 8B/4B.
  - For tercel: our student keeps full depth, so we are in their "logit-only suffices" regime. This makes the γ = 0 control essential.
- **A Study on Hidden Layer Distillation for LLM Pre-Training** (Guigon et al., 2026, preprint, abstract only): <https://arxiv.org/abs/2605.11513>
  - What it did: hidden-layer distillation from Gemma3-3.4B into 123M/735M students over ≤168B tokens. It did not consistently beat logit KD downstream, but gave a systematic perplexity gain.
  - For tercel: expect small effects from AD as well.
- **Towards Efficient Fine-tuning of Pre-trained Code Models** (Shi et al., ISSTA 2023): <https://arxiv.org/abs/2304.05216>
  - What it did: lexical, syntactic and structural code properties sit in the lower, intermediate and higher layers respectively; fine-tuning changes mostly the **top two layers**.
  - For tercel: our teacher is a FIM fine-tune, so the teacher–base difference (the FIM-specific knowledge) is likely concentrated near the top. That is an argument *for* late layers [INFERENCE].
- **What Do They Capture? A Structural Analysis of Pre-Trained LMs for Source Code** (Wan et al., ICSE 2022): <https://arxiv.org/abs/2202.06840>
  - What it did: CodeBERT/GraphCodeBERT attention aligns with the AST, and better in **deeper layers** (e.g. CodeBERT layer 11 head 1: 67% of attention on AST-related pairs).
  - For tercel: this is attention-level, not hidden-state, evidence, and it points late. It supports C10 for *attention* specifically.
- **CAT-probing** (Chen et al., Findings EMNLP 2022): <https://aclanthology.org/2022.findings-emnlp.295/>
  - What it did: the attention–AST agreement score changes sharply in the middle layers (4–8 of 12) and converges in the last layers (9–11).
  - For tercel: mixed. The middle layers are where structure is being built; the last layers are stable.
- **What do pre-trained code models know about code?** (Karmakar & Robbes, 2021, arXiv): <https://arxiv.org/abs/2108.11308>
  - What it did: for 12-layer code encoders, "no single layer consistently" wins, and properties are spread across layers.
  - For tercel: this argues against expecting a sharp optimum.
- **Understanding and Improving KD for QAT of Large Transformer Encoders** (Kim et al., EMNLP 2022): <https://arxiv.org/abs/2211.11014>
  - What it did: for sub-2-bit BERT QAT, MSE on attention scores is insufficient. Attention-map (KL) and attention-output losses work better, with task-dependent preference.
  - For tercel: supports KL on normalised relations (what we do) over score MSE. No layer-selection result.

---

## Synthesis

- **"Single layer" is well supported; "last layer" is not.**
  - MiniLM, Ko et al., BitDistill (stated) and TSLD/LLM-QAT (negative results for all-layer matching) all favour little intermediate constraint.
  - On *which* single layer: MiniLMv2 (24-layer teachers) and Udagawa et al. both find **upper-middle beats last**. BitDistill's own sweep peaks at 16/28 and 23/28 rather than 27/28, and its released script uses L−4.
  - For a 24-layer teacher, the published optima land at **indices ~18–21**, with a second BitDistill peak near **~13–14**. Tercel's current choice, 23, is the top layer.
- **C10 as worded ("later is better") is roughly what the literature says, but as a band, not a point.** A sweep of only the last 3–4 layers (20–23) cannot distinguish "late band" from "upper-middle" from "mid-depth". It would also miss MiniLMv2's 18 and BitDistill's mid peak.
- **The expected effect size is small relative to noise.**
  - BitDistill: the whole AD term is worth about +0.9 pt, and the layer-to-layer spread is about 1.8 pt, from single runs.
  - Wen et al.: layer-selection differences are about seed noise (std ≈ 0.5–1.4), and even a decoder LLM shows "matching vs none" > "which layer".
  - Minitron, LLM-QAT and TSLD suggest that for a full-depth, quantised decoder, logit KD alone may be as good or better.
  - E08 therefore needs a **γ = 0 arm** and **≥ 2 seeds** on its top arms before C10 can move past "hypothesis".
- **Code-structure evidence is split by depth.** Full-AST syntax in hidden states sits mid-depth (AST-Probe, Troshin incl. a decoder, Shi). Attention–AST alignment is strongest in deeper layers (Wan, CAT-probing). In Qwen2.5-Coder-32B, syntax is decodable early, dips mid-depth and returns near the top (Yin et al.). Since AD matches Q/K/V *relations* (attention-like), the attention-level findings (deeper is better) are the more relevant, which mildly supports C10.
- **FIM fine-tuning likely moves the top layers most** (Shi et al.: fine-tuning changes the top two layers). The teacher's FIM-specific behaviour is therefore plausibly in the upper layers. This is a reason a late AD layer could matter more for FIM than for MNLI [INFERENCE].
- **Where the literature is silent:**
  - FIM specifically: no paper distils with an attention/relation loss on a FIM objective or reports layer sweeps for code completion;
  - abstain / empty-middle behaviour;
  - same-architecture weight-copied QAT layer sweeps, other than BitDistill's single MNLI figure;
  - GQA with very narrow K/V (2 × 64) relation heads;
  - whether a layer-k AD loss also pulls layers k±1 (Wen et al.'s angle argument suggests it does).
- **Suggested E08 design.** One seed per arm first, then 2 more seeds on the best two arms and on γ = 0. Same 50M-token protocol and learning rate as the E07 winner.
  - **Arms (0-indexed):**
    - **23** (current, last);
    - **21** (L−2; Udagawa / MiniLMv2-base);
    - **19 or 20** (L−4/L−5; BitDistill script L−4, MiniLMv2-large 20/18, BitDistill 23/28 by depth);
    - **14** (mid-depth; BitDistill 16/28, AST-Probe, Yin concept band);
    - **γ = 0** (no AD; Minitron, LLM-QAT, TSLD).
    - Optional sixth arm, "all layers": BitDistill claims it is worse but shows no number; it is cheap to confirm.
  - **Metrics:**
    - SAFIM fast subset (primary);
    - abstain precision/recall;
    - held-out LD and CE;
    - diagnostic relation KL at *every* layer on the eval set (no training on it), to see how far pinning layer k spreads to the others.
  - **Decision rule.** Adopt a non-default layer only if it beats layer 23 by more than about 2× the measured seed std. Otherwise keep 23 (zero cost) and record C10 as "not distinguishable".
- **Implementation note.** BitDistill's released loss uses cosine relations at temperature 1, softmax over all L positions with no causal or padding mask, and `split_head_number = 32`. If tercel's `ad_window` or masking differs, layer results from BitDistill transfer only loosely. Keep the head split at natural heads; 32 splits would leave our K/V with 4 dims per head.

## Claims I could not verify

- **Which AD layer BitDistill used for its headline results** (Tables 1–6). The paper does not state it. The released example script uses layer 24 for Qwen3-1.7B, but that may only be an example.
- **The size of BitDistill's "single layer > all layers" gap.** No all-layers number appears in the text or in Fig. 3b. The per-layer values above are my reading of the heatmap colour scale (±0.1), from a single run without continued pre-training.
- **LLM-QAT's attention/hidden distillation:** which layers and which loss form were used is not specified in the section I read.
- **MiniLMv2's same-architecture behaviour:** whether its upper-middle finding holds when student and teacher share architecture and the student is weight-copied (all of their students were smaller).
- **Karmakar & Robbes venue:** often cited as ASE 2021 NIER; the arXiv page lists no venue.
- **Guigon et al. 2026:** only the abstract was read.
- **Sheared LLaMA:** not opened and not cited. [INFERENCE] It is a pruning paper and likely irrelevant to layer choice for relation distillation.
- **Depth mapping from 64 or 28 layers to 24:** mapping Yin et al.'s Qwen2.5-Coder-32B layer bands, or BitDistill's 28-layer optima, onto our 24-layer model by relative depth is my extrapolation, not a published result.
