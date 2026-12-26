# Literature: sample-efficient distillation into a ternary student; repetition loops and over-abstention

Written 2026-12-26 after the E10 stop rule fired (D048). The question from Nick: what does the literature say about distilling into a much weaker (here ternary) student, and what can tercel lift before spending money on scale? This report covers the loss design (KL direction, temperature, CE and AD weights, which positions get the loss), on-policy distillation, sparse logits, and the two failure modes the E10 student shows: degenerate repetition loops and silence. Ternary-specific training budgets and convergence tricks are in `ternary-convergence.md` (LitTernaryRecipe). Layer choice for AD is in [ad-layer.md](ad-layer.md), and loss coverage on FIM context in [fim-loss.md](fim-loss.md). Those topics are cross-referenced here, not repeated.

Tags: **[peer]** = peer-reviewed venue (where the venue came from a listing rather than the publisher page, see "Claims I could not verify"); **[preprint]** = arXiv only, or the venue wasn't confirmed; **[grey]** = blog or PR. Every source was opened (the abstract page plus the HTML full text, unless marked "abstract only"). Numbers from papers keep the paper's setting next to them. Our own numbers carry the file they come from. `[INFERENCE]` marks reasoning that nobody has measured.

---

## 0. What tercel already shows (measured, before any literature)

| Quantity | Value | Source |
| --- | --- | --- |
| Objective | CE + 1·LD + 1000·AD. LD is forward KL at τ = 5 with **no τ² factor**. CE and LD apply only to LOSS targets: FIM middle + end token, and every L2R token. | `configs/train_e10_main.toml`, `src/tercel/student/losses.py` (`reference_ce_kl`) |
| Supervised positions per step | **1,183 of 16,384 tokens (7.2 %)**, mean over 32,940 E10 steps. 600M "tokens" ≈ 43M supervised positions. | `runs/e10-tv1/main/train.jsonl` (`n_targets`) |
| Loss terms during E10 (means over step windows) | steps 1k–1.2k: CE 5.59, LD 0.155, γ·AD 13.6 · steps 15.0k–15.3k: CE 3.12, LD 0.149, γ·AD 8.15 · steps 32.6k–32.9k: CE 2.85, LD 0.148, γ·AD 7.06 | same file |
| 50M-token diagnostics (D042) | FIM val CE: full 4.544; no-AD 5.130; CE-only 5.217. **LD adds 0.087 nats on top of CE; AD adds 0.586.** | journal 2026-12-22 |
| Loops that run to the 128-token cap (fast SAFIM `infill`, greedy; "loop" = a line of > 3 chars repeated ≥ 3×, or a ≥ 6-char span repeated 3× back to back) | student 300M: block 127/300, control 18/300, api 24/310 · **student 600M: 131/300, 23/300, 48/310** · teacher-v1: 7/300, 3/300, 0/310 · stock Q4\_K\_M: 12/300, 33/300, 2/310 · stock bf16: 6/300, 13/300, 0/310 | `runs/safim/*/infill/*/generations.jsonl`, fast ids from `configs/fast_eval_safim.json`. Detector written for this report; not a pre-registered metric. |
| Own-repo, editor mode (infill sampler), 800 items | empty: student 300M 304, **600M 242 (30 %)**, teacher-v1 36, stock Q4\_K\_M 42 · loops: 68 / 53 / 29 / 49 · EM: 12 / 23 / 250 / 192 | `runs/ownrepo/*/items-editor.jsonl` |
| Raw-empty answers under greedy decoding (fast SAFIM `infill`, 600M) | block 4/300, control 6/300, api 5/310 | `runs/safim/student-e10tv1-600M` |

Three things stand out.

- **LD does almost nothing.** Its value barely moves (0.155 → 0.148) while CE halves, and removing it costs 0.087 nats at 50M. The run behaves like CE + AD.
- **Only 7 % of the tokens we pay for carry a loss.**
- **Loops did not shrink between 300M and 600M** while CE fell (block 127 → 131, api 24 → 48). In editor mode the same checkpoint fails mostly by **silence**; under greedy decoding it almost never stops at once (≤ 2 % raw-empty), and fails mostly by **looping**. [INFERENCE] One flat, uncertain distribution produces both symptoms. The infill sampler turns it into silence, greedy decoding turns it into a loop.

**Probe (measured for this report, CPU, 2026-12-26).**

- **Setup:**
  - student: E10 600M decayed export (`runs/e10-tv1/b500/exports/step36622-600M`, PyTorch ternary-v1 in fp32, not the GGUF);
  - teacher: teacher-v1 (`checkpoints/teacher-0.5b-sft`);
  - data: the first 12 rows of `data/shards/val`, 3,301 LOSS positions, with the E10 targets and attention reset;
  - script: `/tmp/lde/probe.py`, a throwaway, so the numbers here are the record.
- **Gradient size:** the L2 norm of each term's gradient with respect to the student's logits, averaged over positions.

  | Term | Gradient norm | Cosine with the CE gradient |
  | --- | --- | --- |
  | CE | **0.595** | — |
  | LD at τ = 5, as trained (no τ²) | **0.00045** | 0.28 |
  | LD at τ = 1 | **0.366** | 0.65 |

  **The LD term we train with has about 1/1,300 of CE's gradient**, far below Hinton's 1/τ² = 1/25 approximation. At τ = 5, softening over a 151,936-token vocabulary leaves both distributions nearly flat, so their difference is tiny. At τ = 1 the same KL would carry about 60 % of CE's gradient, pointing mostly the same way.
  - KL values: τ = 5 0.139 (training logs 0.148); τ = 1 **1.58 nats**.
  - Mean entropy over LOSS positions: student **3.20 nats**, teacher **0.93**.
- **Position 0 of the 26 non-abstain FIM middles in these rows:**

  | | Student | Teacher |
  | --- | --- | --- |
  | Entropy (nats) | 4.09 | 1.04 |
  | Candidates left after `top_k 40` / `top_p 0.99` (mean n) | 25.1 | 11.2 |
  | Silent under the infill rule | 4/26 | 1/26 |
  | Argmax is EOG | 1/26 | 0/26 |

  Both models are silent on the 2 abstain middles. The sample is tiny, but it points the same way as §0: the student's silence comes mostly from **sampler silence on a flat distribution**, not from the student preferring EOG.

---

## 1. Sourced table

| # | Paper | Status | Setting (models, tokens, bits) | What they measured | Lift for tercel |
| --- | --- | --- | --- | --- | --- |
| 1 | [Busbridge et al., Distillation Scaling Laws](https://arxiv.org/abs/2502.08606) (Apple, 2025) | [preprint] (ICML 2025 per citing papers, not confirmed on the arXiv page) | BF16 transformers, students and teachers 143M–12.6B, a few B to 512B tokens, trained from scratch (μP) | Distillation beats supervised training only while student compute/tokens stay under a student-size-dependent threshold, and only if the teacher already exists. The capacity gap: student CE depends on the teacher only through teacher CE, and a stronger teacher can give a worse student; it is a gap in *learning capacity*, not just size. **τ ∈ [0.5, 10]: τ > 3 hurts, "particularly harming smaller students"; τ = 1 best at every scale** (students 198M–1.82B at 20 tok/param, App. G.2). Mixing weight λ (KD vs NTP): student CE "mostly flat for λ > 0.5" (G.1). Forward KL 2.42 vs reverse KL 2.70 data CE, 1.82B → 546M (G.5). Top-k = 128 teacher truncation +0.11 nats; top-p 0.9 +0.13; λ = 0.7 with k = 128 is within 0.01 (G.4). | τ = 1, forward KL off-policy. At 1B tokens on a 0.5B model (2 tok/param) we are deep in the regime where distillation should beat supervised training, so a run that behaves like CE + AD wastes the teacher. |
| 2 | [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (2015) | [preprint] (NIPS 2014 DL workshop) | — | "the magnitudes of the gradients produced by the soft targets scale as 1/T², it is important to multiply them by T² when using both hard and soft targets" | Our LD has no τ² at τ = 5. In Hinton's high-temperature approximation that is an effective LD weight of about 1/25 next to CE [INFERENCE: the approximation assumes logits small relative to τ]. |
| 3 | [Muralidharan et al., Compact LMs via Pruning and KD (Minitron)](https://arxiv.org/abs/2407.14679) | [peer] NeurIPS 2024 | Nemotron-4 15B → 8B/4B pruned students, retrained on < 3 % of the original data | **τ ∈ {0.1, 0.5, 1.0, 3.0}: best at τ = 1.0.** Forward KLD beats reverse KLD, cosine and MSE (8B depth-pruned: LM loss 2.155 vs 2.665 for RKLD). **Logit KD alone (2.107) beats CE + logit KD (2.117)** on Nemotron-3 8B. Top-K ≤ 100 teacher logits: "significant drop in accuracy"; larger K no better than full. Intermediate-state losses help only when depth is pruned a lot. | Same as #1: τ = 1, forward KL. Test dropping CE. AD might be redundant at full depth (our student keeps depth). |
| 4 | [Sreenivas et al., LLM Pruning and Distillation in Practice](https://arxiv.org/abs/2408.11796) | [preprint] | Llama 3.1 8B → 4B, Mistral NeMo 12B → 8B | Production recipe: "logit-only distillation, minimizing the forward KL … and ignore the LM cross-entropy loss altogether". | Industry default for recovery after a lossy model surgery is pure forward-KL KD. |
| 5 | [Gemma Team, Gemma 2](https://arxiv.org/abs/2408.00118) | [preprint] (tech report) | 2B / 9B students trained by KD on > 50× compute-optimal tokens | A 2B model at 500B tokens: from scratch 60.3 vs distilled from 7B 67.7 (3-benchmark average). Validation perplexity gain from KD holds at 200M / 400M / 1B students (23 → 21, 19 → 17, 17 → 15). | KD keeps paying far past compute-optimal token counts. That supports scaling the *distillation* run, not switching to supervised training. |
| 6 | [Wu et al., BitNet Distillation (BitDistill)](https://arxiv.org/abs/2510.13998) | [preprint] | Qwen3 0.6B–4B, Qwen2.5-0.5B, Gemma3-1B → ternary; 10B-token continued pretraining, then task KD at 512 tokens | τ = 5.0; λ = 10, γ = 1e5 for classification; **λ = 1, γ = 1e3 for summarisation** (our values). No τ ablation is reported. Eq. 9 has no τ². | Our LD settings come from a recipe that never tested them, built for short classification/summarisation fine-tunes after 10B tokens of warm-up. Nothing pins τ = 5 for our regime. |
| 7 | [Ko et al., DistiLLM](https://arxiv.org/abs/2402.03898) | [peer] ICML 2024 | GPT-2 / OPT / OpenLLaMA students, dolly-15k instruction data + an OpenWebText LM loss | Skew KL D(p ‖ αp + (1−α)q) gives bounded gradients when q ≈ 0. **α = 0.1 best** for SKL and SRKL. Adaptive off-policy replay of student outputs: 2.2–3.4× faster than on-policy at similar quality, 2.5–4.3× vs prior KD methods. | Skew KL (α = 0.1) is a one-line change if LD at τ = 1 proves unstable. A replay buffer makes a student-output phase affordable. |
| 8 | [Ko et al., DistiLLM-2](https://arxiv.org/abs/2503.07067) | [preprint] (ICML 2025 per citing papers, not confirmed) | Includes **Qwen2.5-Coder-7B-Inst → Qwen2.5-Coder-1.5B** and DS-Coder 6.9B → 1.3B | Contrastive loss: SKL on teacher outputs (pull up) + SRKL on student outputs (push down). HumanEval for the Qwen2.5-Coder pair: student 30.73 → GKD 40.85, DistiLLM 39.63, **DistiLLM-2 42.24**; MBPP 60.84 → 62.70. | The only code-model KD result in this family, and in our model family. Supports the on-policy / student-output phase for code. |
| 9 | [Wu et al., Rethinking KL Divergence in KD for LLMs (AKL)](https://arxiv.org/abs/2404.02657) | [preprint] (COLING 2025 per citing papers, not confirmed) | Instruction-following KD | FKL and RKL "share the same optimization objective and both converge after a sufficient number of epochs". Early on, FKL fits the head of the distribution and RKL the tail. | KL direction is a second-order knob for a far-from-converged student. Temperature and weight matter more. |
| 10 | [Agarwal et al., GKD: On-Policy Distillation of LMs](https://arxiv.org/abs/2306.13649) | [peer] ICLR 2024 | T5-small/base/large (77M–800M) from a supervised-FT T5-XL (3B); summarisation, translation, GSM8K | On-policy (student-sampled, γ = 1) GKD beats supervised KD and SeqKD. Relative gains over the initial student: 2.1× summarisation, 1.7× translation, 1.9× arithmetic. **On-policy GKD on 5 % of XSum beats supervised KD on 100 %.** Mode-seeking divergences give higher quality and lower diversity. All students start from a supervised-FT checkpoint. | On-policy is the most sample-efficient regime measured, but it was always applied to a student that was already competent. |
| 11 | [Gu et al., MiniLLM](https://arxiv.org/abs/2306.08543) | [peer] ICLR 2024 | GPT-2 / OPT / LLaMA students, 120M–13B | Lower exposure bias (ExAccErr), better calibration, better long-response quality. **Small students reward-hack: "q sometimes produces degenerated sentences … that receive high scores from the teacher (e.g., repeated phrases)"**, and the sequence-level reward "favors short sentences, which causes the student model to output empty responses". Fixes: teacher-mixed sampling (α = 0.2), single-step decomposition, length normalisation. | Our two symptoms, loops and empties, are the two pathologies MiniLLM saw in small on-policy students. An on-policy phase needs teacher-mixed or teacher-intervened sampling. |
| 12 | [Thinking Machines, On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (Oct 2025) | [grey] | Qwen3-8B-Base student, Qwen3-8B/32B teacher, math reasoning; personalisation | Per-token reverse KL on student rollouts, discount 0. AIME'24 60 % → 70 % at 9–30× less compute than extrapolated SFT. Teacher scoring is one forward pass, and partial rollouts suffice. They note that SFT (forward KL) "adds support for new tokens"; reverse-KL on-policy then "perform[s] mode seeking within the initialization's support". | Run on-policy late, after off-policy KD has given the student support. A per-token reverse KL is easy to add to our fused loss. |
| 13 | [Xu et al., Speculative KD (SKD)](https://arxiv.org/abs/2410.11325) | [preprint] (ICLR 2025 per citing papers, not confirmed) | Gemma-7B → 2B, **Qwen-7B → Qwen-0.5B**; translation, summarisation, math | On-policy KD "can suffer from low-quality training examples" and "is highly sensitive to the student's initialization". SKD lets the student propose tokens and the teacher replace any token outside its top-K (K = 25). Gains over SFT for Gemma-7B → 2B: +41.8 % translation, +230 % summarisation, +160 % arithmetic. | The safe form of on-policy for a weak student: the teacher vetoes the first loop token, so rollouts never contain long loops. |
| 14 | [Anshumann et al., Sparse Logit Sampling](https://aclanthology.org/2025.acl-long.885) ([arXiv](https://arxiv.org/abs/2503.16870)) | [peer] ACL 2025 | Pretraining KD, students 300M–3B | Cached top-K teacher probabilities are a biased estimate ("scaled-up and mis-calibrated" student). Importance-sampled random logits are unbiased, with < 10 % overhead over CE. | Only relevant if we cache teacher logits. While AD needs live teacher Q/K/V, we can't drop the teacher forward anyway. Low priority. |
| 15 | [Peng et al., Pre-training Distillation design space](https://arxiv.org/abs/2410.16215) | [peer] ACL 2025 | GLM-4-9B → 1.9–6.8B, 100–500B tokens, KD on all tokens | Summarised in [fim-loss.md §4.6](fim-loss.md). All-token KD helps; top-p 0.95 / top-k 100 truncation is workable. | All-position LD (E09 arm D). |
| 16 | [Kim et al., TSLD](https://arxiv.org/abs/2308.06744) | [peer] NeurIPS 2023 | Ternary GPT-2 / OPT / LLaMA QAT | Summarised in [fim-loss.md §4.5](fim-loss.md) and [ad-layer.md §8](ad-layer.md). Dense all-token logit KD is the ternary default; layer-to-layer matching hurts. | Same as #15. |
| 17 | [Muennighoff et al., Scaling Data-Constrained LMs](https://arxiv.org/abs/2305.16264) | [peer] NeurIPS 2023 | Up to 9B params, 900B tokens, supervised | "up to 4 epochs of repeated data yields negligible changes to loss compared to having unique data". | distill-v2 (1.02B tokens) can probably feed a 2–4B-token run without new data [INFERENCE: measured for supervised pretraining, not KD or FIM]. Re-drawing the FIM cut points each epoch adds variety at no cost. |
| 18 | [Arora et al., Why Exposure Bias Matters](https://aclanthology.org/2022.findings-acl.58) | [peer] Findings ACL 2022 | GPT-2 text generation | Error accumulation from exposure bias is real, grows faster than linearly in length, and perplexity does not capture it. **Lower exposure bias correlates with less repetitive output.** | Explains why val CE improves while loops don't (§0). Off-policy CE can't see the loop. |
| 19 | [Xu et al., Learning to Break the Loop (DITTO)](https://arxiv.org/abs/2206.02369) | [peer] NeurIPS 2022 | LMs on Wikitext-103, CNN/DM | Self-reinforcement: the more often a sentence has been repeated in context, the more likely the model repeats it again, and the effect is stronger for sentences with high initial probability. DITTO trains on synthetic repeated sentences with a penalty and reduces repetition without hurting perplexity. | Once our student enters a loop, the loop feeds itself. This applies to the teacher too, which is the reward-hacking path in #11. DITTO is a cheap training-side fix. |
| 20 | [Guan & Huang, Self-Contrastive Training](https://arxiv.org/abs/2307.01542) | [peer] Findings ACL 2023 (abstract only) | GPT-2 | "LMs capture simple repetitive patterns faster with the MLE loss". Penalising a premature checkpoint's repetition predictions mitigates loops. | Undertrained models over-predict repetition. Our student is undertrained by construction. |
| 21 | [Welleck et al., Unlikelihood Training](https://arxiv.org/abs/1908.04319) | [peer] ICLR 2020 (abstract only) | Wikitext-103 LMs | MLE "assigns too much probability to sequences containing repeats". Token- and sequence-level unlikelihood reduce repetition at equal perplexity. | A training-side option if decoding and on-policy fixes fall short. |
| 22 | [Liu et al., Code Copycat Conundrum (DeRep)](https://arxiv.org/abs/2504.12608) | [preprint] | 19 code LLMs, 1B–15.5B (sub-1B excluded), HumanEval-P/J, MBPP | Repetition at character, statement and block level (20 patterns). **Repetition penalty 1.2 on DeepSeekCoder-1.3b-Instruct: rep 29.1 → 0.5 but Pass@1 18.5 → 0.2.** DeRep, a rule-based post-processor, gives Pass@1 +208 % over greedy on average. | Don't use plain repetition penalty for code. A post-hoc loop truncation is the cheapest measurable fix, and it can be applied to saved generations. |
| 23 | [Dong et al., Rethinking Repetition in Code Generation (RPG)](https://aclanthology.org/2025.acl-long.48) | [peer] ACL 2025 (abstract only) | Code LLMs; CodeRepetEval, HumanEval, MBPP | "Structural repetition" (same grammar shape, varying tokens) is the dominant kind in code. RPG detects it with grammar rules and decays the critical tokens. | Our `else { … }` loop is structural. A grammar-aware stop needs code in the client or a llama.cpp sampler; there is no off-the-shelf llama-server flag. |
| 24 | [SynthCoder](https://arxiv.org/abs/2508.15495) | [preprint] | Seed-Coder-8B, Qwen2.5-Coder-7B FIM post-training | Names "AP7: erroneous context repetition" (code-echo: the FIM model copies prefix or suffix context instead of completing) and suppresses it with DPO negatives that duplicate existing code. | A FIM-specific repetition mode worth separating from self-loops in our loop counts. |
| 25 | [Qwen2.5-Coder Technical Report](https://arxiv.org/abs/2409.12186) | [preprint] | 0.5B–32B, 5.5T tokens (all sizes) | Code : text : math = 70 : 20 : 10 was chosen over 100 : 0 : 0 and 85 : 10 : 5 (7B ablation, Table 3). FIM sentinels are Qwen's own. | Our student is being asked to recover, from 1B tokens of code-only FIM data, a model that saw 5.5T mixed tokens. [INFERENCE] General-text and L2R positions matter (see #15, §3.1 test T4). |
| 26 | [Gong et al., SAFIM](https://arxiv.org/abs/2403.04814) | [peer] ICML 2024 | 15 LLMs, 17,720 FIM items | Prompt design and syntax-aware truncation post-processing "make huge impact". Pretraining method and data quality often outweigh model size. | Post-processing is part of the result. Any loop truncation we add must be applied to every model in a comparison. |
| 27 | [Beyond 4 Bits: Data-Centric PTQ and Recovery](https://arxiv.org/abs/2610.28537) | [preprint] | 2-bit PTQ, Qwen3-MoE reasoning, MATH-500 | 2-bit quantisation increases looping (72.1 → 40.5 accuracy). A repetition penalty of 1.3 restores 63.4, **but also helps bf16**, so the gap only shrinks from 31.6 to 13.7. | Low-bit models loop more. A decode fix must be scored on the baseline too, or it inflates the gap closed. |
| 28 | [Holtzman et al., The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) | [peer] ICLR 2020 | GPT-2 | Maximisation decoding (greedy, beam) produces repetitive degenerate text; nucleus sampling avoids much of it. | We decode greedily on SAFIM (D011). Greedy decoding is part of why the uncertain student loops. |
| 29 | [llama.cpp PR #9702 (DRY sampler)](https://github.com/ggml-org/llama.cpp/pull/9702), after [text-generation-webui #5677](https://github.com/oobabooga/text-generation-webui/pull/5677) | [grey] | — | DRY ("Don't Repeat Yourself") penalises a token that would extend a sequence already seen in the last `dry_penalty_last_n` tokens: multiplier·base^(len − allowed_length). Merged 2024. The PR's demo uses multiplier 0.8, base 1.75, allowed_length 2. | The only n-gram-style anti-loop control in llama-server (see §2.8). |
| 30 | [MiniLM](https://arxiv.org/abs/2002.10957), [MiniLMv2](https://arxiv.org/abs/2012.15828), [Guigon et al. 2026](https://arxiv.org/abs/2605.11513) | see [ad-layer.md](ad-layer.md) | — | MiniLM-family results are task-agnostic encoder distillation. They give no token-efficiency curve for attention-relation loss in decoders. Hidden-layer distillation for LLM pretraining (≤ 168B tokens) did not consistently beat logit KD downstream (Guigon, abstract only). Minitron (#3) found no gain from intermediate losses at full depth. | Our measured AD gain (0.586 nats at 50M) is large, but it was measured next to a nearly inactive LD. Re-measure it once LD works (T2). |

---

## 2. Findings by topic

### 2.1 When distillation pays, and the capacity gap

- Busbridge et al. (#1) is the only controlled study, and it covers BF16 students trained from scratch. Distillation wins when an existing teacher is reused and the student's token budget is small relative to its size; its advantage vanishes at large budgets. Our 1B tokens for 0.5B parameters (2 tokens/param) sits well inside the winning regime. Gemma 2 (#5) reports KD still helping at 10–50× compute-optimal tokens.
- **Capacity gap.** Busbridge models it as a gap in learning capacity, not size. A ternary student with the teacher's architecture has the teacher's shape but less capacity. [INFERENCE] That is why a same-size teacher behaves like a "much stronger" one here. The law's remedy, a weaker or less-trained teacher, has no tested analogue for ternary students. The nearest one in our setting is that **stock Qwen (val CE 0.924) is a slightly weaker teacher than teacher-v1 (0.778)**. That is not worth a run before the loss fixes below [INFERENCE].
- **None of these laws covers a warm-started student whose init was damaged by surgery** (CE 16.8 right after surgery, D042). Budgets for that recovery are LitTernaryRecipe's topic.

### 2.2 KD divergence, temperature and CE weight

- **Temperature.** The two LLM studies that sweep it both find τ = 1 best: Busbridge (τ ∈ [0.5, 10], students 198M–1.82B, "τ > 3 reduces performance … particularly harming smaller students") and Minitron (τ ∈ {0.1, 0.5, 1, 3}). BitDistill's τ = 5 is stated, not ablated (#6). Hinton's τ² factor is missing in both BitDistill's Eq. 9 and our code (#2).
- **Direction.** Off-policy, forward KL beats reverse KL in both controlled LLM comparisons (#1: 2.42 vs 2.70; #3: 2.155 vs 2.665). AKL (#9) says the two converge given enough epochs, and they differ early: FKL fits the head, RKL the tail. Reverse KL belongs on student-generated data (#8, #12).
- **CE weight.** Minitron: logit KD alone ≥ CE + KD (#3, #4). Busbridge: flat for KD weight > 0.5, and lower weights help only when the teacher is weak (#1). Our teacher is far stronger than the student (val CE 0.78 vs 2.49), which argues for KD-heavy weights.
- **Skew KL** (DistiLLM, α = 0.1) is a stability device for the q ≈ 0 regime. Keep it in reserve.

### 2.3 Dense supervision: all-token LD, data reuse

- Pretraining-distillation work (#15) and ternary QAT (#16) apply logit KD to every position. Task-KD papers (GKD, MiniLLM, DistiLLM, BitDistill) put KD on response tokens and add a separate all-token LM loss, or a 10B-token warm-up in BitDistill's case. The design question is in [fim-loss.md](fim-loss.md). **The new fact is the measured 7.2 % supervised density (§0):** with LD on all REAL positions, each step would carry about 14× more teacher-labelled positions for one extra LM-head pass [INFERENCE: cost estimate in §3.1].
- **Data reuse:** up to 4 epochs ≈ unique data in supervised pretraining (#17). On-policy distillation reuses prompts well (#12: one prompt for 20 steps nearly matched the teacher on AIME). For tercel, re-drawing FIM cut points per epoch turns the 1.02B-token source set into new examples [INFERENCE].

### 2.4 Sparse / top-k logits

- Top-k truncation costs quality unless mixed with CE: +0.11 nats at k = 128 in Busbridge (#1), within 0.01 nats when combined with λ = 0.7 CE; Minitron saw a "significant drop" at K ≤ 100 (#3). Sparse Logit Sampling (#14) shows top-K is biased and miscalibrates the student; random importance sampling is unbiased.
- **Sample efficiency:** none of these makes training more sample-efficient. They save storage or compute only when teacher logits are cached. We run the teacher live and need its Q/K/V for AD, so sparse logits buy nothing now. If AD is dropped (T2), caching the teacher's sampled logits (#14) could save the teacher forward (about a quarter of step FLOPs [INFERENCE]).

### 2.5 Attention-relation distillation (AD)

- Its token efficiency isn't measured for decoders in the literature (#30). Minitron saw no gain from intermediate losses without depth pruning; LLM-QAT and TSLD saw losses (see [ad-layer.md](ad-layer.md)). Our E07/E08 data say AD is the single largest lever at 50M (+0.586 nats), and γ·AD is about 70 % of the loss value in E10.
- [INFERENCE] One explanation fits all of it. With LD at τ = 5 contributing little gradient, AD was the only dense teacher signal the student got. Once LD works, AD's gain may shrink to the small values others report. That is the hypothesis T2 tests.

### 2.6 On-policy distillation, exposure bias and repetition

- Every on-policy method (GKD #10, MiniLLM #11, DistiLLM #7, DistiLLM-2 #8, SKD #13, Thinking Machines #12) beats off-policy KD at equal data on generation tasks. All start from a competent, SFT-initialised student. MiniLLM measured lower exposure bias. Arora (#18) links lower exposure bias to less repetition.
- **Two documented failure modes appear in small students.** MiniLLM's sequence-level reverse KL let small students reward-hack with repeated phrases and empty responses (#11). SKD reports on-policy KD is fragile when the student's samples are poor or out-of-distribution for the teacher (#13). Self-reinforcement (#19) means the teacher, also an LM with in-context copying, can assign high probability to continuing a loop already in context. The penalty then concentrates on the **loop-entry token** [INFERENCE: not measured for our teacher].
- **Fixes in the literature:** teacher-mixed sampling (MiniLLM α = 0.2), teacher top-K veto (SKD, K = 25), a per-token signal with zero discount rather than a sequence reward (#12), length normalisation (#11), and replay buffers for cost (#7).

### 2.7 Training-side repetition fixes

- **Unlikelihood** (#21) and **DITTO** (#19) penalise repeats explicitly. **Self-contrastive training** (#20) targets the "undertrained models over-predict repetition" bias directly. **SynthCoder** (#24) uses DPO negatives that echo context, a FIM-specific variant.
- None was tested on ternary or distilled students, and all add a loss term. They are second-line options after on-policy.

### 2.8 Decode-side fixes and what llama-server supports

Checked in our fork (`third_party/llama.cpp-tercel`, `common/sampling.cpp`, `tools/server/README.md`, `server-context.cpp`):

| Control | llama-server | Notes for FIM code |
| --- | --- | --- |
| `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty` | yes (`"penalties"` sampler) | Code repeats tokens legitimately. Penalty 1.2 collapsed Pass@1 on a 1.3B code model (#22). |
| DRY: `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers` | yes (`"dry"` sampler, PR #9702) | Off by default (multiplier 0). Default breakers `\n`, `:`, `"`, `*` stop matching at newlines. Multi-line loops need breakers set to `none`, or `["\n"]` removed. |
| n-gram blocking (`no_repeat_ngram_size`) | **no** | DRY with a large multiplier is the closest equivalent. |
| `n_indent`, `t_max_predict_ms`, `n_predict`, `stop` | yes | Bound a loop's latency cost; don't fix its content. `n_indent` already ends some block loops in `infill` mode. |
| XTC, top-n-σ, mirostat, adaptive-p | yes | Sampling-diversity tools. Not useful for greedy FIM. |
| Grammar / RPG-style structural penalty | only via GBNF grammars | Not practical for general code. |

**Two fork-specific facts matter.**

1. `server_slot::init_sampler` calls `common_sampler_accept(…, is_generated=false)` on **every prompt token** (`server-context.cpp` ≈ l. 537–543). The penalty and DRY histories therefore start out holding the end of the FIM prompt: the suffix tail, `<|fim_middle|>` and the current-line prefix. With a window of 64, DRY also penalises **suffix echo**, the SynthCoder AP7 failure (#24), and so does a repeat penalty.
2. Our SAFIM and Real-FIM runs use `samplers: ["top_k"]`. Penalties and DRY only act if they appear in the request's `samplers` list, ahead of `top_k`.

**The infill sampler's silence rule depends on entropy.** `llama_sampler_infill_apply` returns EOG when `3·p_eog·n > p_txt`, where n is the number of candidates left after `top_k 40`, `top_p 0.99` (editor mode). A confident model keeps n small. A flat model keeps n ≈ 40 and goes silent once p(EOG) exceeds about 1/120 of the text mass. That explains how the student is silent on 30 % of own-repo items in editor mode while it almost never emits EOG first under greedy decoding (§0). The probe in §0 supports it on 26 val middles: the student keeps 25 candidates against the teacher's 11, and goes silent under the infill rule 4 times against 1 argmax-EOG.

### 2.9 Code / FIM distillation specifics

- **Little exists.** The only code KD results with modern decoders are DistiLLM-2 (#8: Qwen2.5-Coder-7B-Inst → 1.5B, HumanEval/MBPP) and SKD (#13: Qwen-0.5B students, not on code). No paper distils a FIM model, or any ternary code model, and SAFIM (#26) evaluates only full-precision models. The Qwen2.5-Coder report (#25) says nothing about distillation. Its data notes favour mixed code/text/math for small coders.
- On repetition in small code models, the evidence is from 1B+ models (#22, #23). The 0.5B class was explicitly excluded in #22. Our loop table (§0) appears to be the first measurement for a sub-1B ternary FIM student [INFERENCE: negative search result].

---

## 3. Answers for tercel

### 3.1 Are we losing efficiency to the loss design? Probably yes, mostly through LD temperature and loss coverage

**Evidence.**

- τ = 5 without τ² is the setting both controlled LLM sweeps rank worst-to-middling, and it is worst for small students (#1, #3).
- Our LD value is flat over 540M tokens, and LD's measured contribution at 50M is 0.087 nats (§0). **The probe measures LD's logit gradient at 1/1,300 of CE's.** In practice the objective has been CE + AD.
- Only 7.2 % of positions are supervised.
- CE weight and KL direction are second-order: forward KL is right off-policy (#1, #3), and the KD weight is flat above 0.5 (#1).
- AD's large measured gain may be partly a stand-in for the missing LD signal (§2.5).

**Cheap tests.** All use the E07/E08 protocol: 50M tokens, lr 1e-4, the same data and seed, scored by decayed FIM val CE against the layer-23 arm's **4.544**. At about 6.7k tok/s each arm takes about 2.1 GPU-h (E07 measured 6,739 tok/s). The predictions are pre-registration candidates, not measurements. The adoption bar is D044's 0.1 nats.

| Arm | Change from E10 recipe | Predicted 50M FIM val CE (vs 4.544) | Why |
| --- | --- | --- | --- |
| A0 | none (re-run once on the same shards and teacher as E07/E08, for a same-day noise check) | 4.54 ± 0.05 | E07's 5e-5 and 1e-4 arms ended 0.005 apart (different LRs, not seeds; no seed replicate exists) |
| **T1** | τ = 1, λ = 1 | **≤ 4.44** (≥ 0.1 better); LD at τ = 1 keeps falling instead of staying flat | #1 and #3 put the optimum at τ = 1. The probe measures LD's logit gradient going from 1/1,300 to 0.6 of CE's (§0) |
| T2 | T1 with γ = 0 (no AD) | within 0.15 of T1 (the AD gain falls from 0.586) | Minitron: no intermediate-loss gain at full depth (#3); LLM-QAT / TSLD ([ad-layer.md](ad-layer.md)) |
| T3 (optional) | τ = 5, λ = 25 (τ² restored) | ≈ A0 (within 0.05) | Separates "weight" from "temperature". Even ×25, the probe puts LD's gradient at about 2 % of CE's (25 × 0.00045 against 0.595), so restoring τ² alone should not be enough |
| **T4** | T1 + LD on every REAL position except sentinel targets. CE stays on LOSS; context LD is averaged separately (L_mid + 1·L_ctx, D041 arm D) | **≥ 0.2 better than T1**, with the larger gain on L2R val CE. Also report CE at equal GPU-hours. | About 14× more teacher-labelled positions per step (§0); all-token KD in #15 and #16. Cost: LM head on 16,384 instead of about 1,183 positions per step. I estimate +25–40 % step time [INFERENCE: head ≈ 2·896·151,936 FLOPs per position against about 0.7 GFLOPs/token for the body]. |
| T5 | T1 with CE weight 0 (pure forward KL) | within ± 0.05 of T1 | Minitron: logit-only ≥ CE + logits (#3); Busbridge: flat above 0.5 (#1) |

About 11 GPU-h for all six arms. **Then a single 300M confirmation** of the winning recipe: WSD with a 250M stable phase and a 50M decay, the same shape as E10's b250, about 12.4 GPU-h. Score it directly against E10's 300M point (FIM val CE 2.644, fast SAFIM 2.73, loops 127/300 on block). Proposed adoption rule: the 300M point reaches **FIM val CE ≤ 2.49**, which is E10's 600M value. That means at least 2× token efficiency, and it changes how big any scale-up needs to be.

### 3.2 Would on-policy distillation late in training fix the loops? Plausibly for loops, not for silence, and only in a teacher-guarded form

- **For it:**
  - On-policy KD is the most data-efficient regime measured (#10: 5 % of the data beat 100 % off-policy).
  - It lowers exposure bias (#11), and lower exposure bias goes with less repetition (#18).
  - Our loop rate did not fall from 300M to 600M while val CE did. That is the signature of an error that teacher-forced training can't see (#18) [INFERENCE: two points].
  - The teacher loops far less (7/300 vs 131/300), so at the loop-entry token it would mostly choose something else. A per-token reverse KL concentrates the penalty exactly there (#12).
- **Against, or caveats:**
  1. Every positive result started from a competent student (#10, #12). On-policy is "highly sensitive to the student's initialization" (#13). Our student's SAFIM is 4.40 against the teacher's 42.92.
  2. Small students reward-hack with repeated phrases and empty answers (#11). Self-reinforcement (#19) suggests the teacher endorses a loop once it is in context.
  3. **Position-0 silence is out of on-policy's reach.** At the first middle token the context is identical on- and off-policy (no student tokens yet), so on-policy distillation adds nothing there. Silence has to come from better LD, more capacity, or a decoding change (§3.3).
- **The form to use: SKD-style teacher-vetoed rollouts** (#13).
  - Rollouts: the student generates the middle, up to 64 tokens. The teacher replaces any token outside its top-25, so loops are cut at entry and never fill the context.
  - Loss on the rollout: per-token reverse KL (#12) or SRKL with α = 0.1 (#7, #8).
  - Mixing: keep the off-policy forward-KL loss on the same batch (DistiLLM-2's split, #8).
  - Timing: the WSD decay window.
  - The MiniLLM-style alternative is teacher-mixed sampling with α = 0.2 (#11).
- **A pre-check before building anything (CPU, about 1 h):** score the 600M student's 131 looping fast-SAFIM block generations with teacher-v1, token by token.
  - Prediction: at the loop-entry token (the first token of the first repeated line), the student's token sits outside the teacher's top-25 on most items. Inside the loop, the teacher's probability for the student's tokens rises with each repetition (#19).
  - If the teacher already ranks the entry token highly, the loop comes from the shared prompt or format, not the student, and on-policy distillation won't help.
- **Cost:**
  - Engineering: about 1–2 days. Batched KV-cache generation with the fake-quant student (the trainer runs `use_cache=False`), per-token reverse KL in the fused loss, and the veto.
  - GPU: an on-policy example costs a student prefill, up to 64 decode steps and the usual teacher forward plus student forward/backward, so about 1.5–2× an off-policy example. Only middle tokens are supervised. A 50M-token SKD phase is then about 3–4 GPU-h [INFERENCE].
  - Test design: branch from the best recipe's stable-phase mark and compare with its plain decay branch.
  - Predicted effect: loops that run to the cap on fast block fall at least by half; FIM val CE moves by less than 0.05, because teacher-forced CE is not what on-policy distillation optimises; fast SAFIM goes up.

### 3.3 Decode-time mitigations worth measuring now on the 600M checkpoint (CPU only)

**Rule for all of them:** a decoding change is a deployment setting. Score it on stock Q4\_K\_M and on the teacher too, paired, or it inflates the claimed gain (#26, #27).

| # | Measurement | Cost | Prediction |
| --- | --- | --- | --- |
| D1 | **Post-hoc loop truncation on saved generations** (DeRep-like, #22). Cut the raw output at the second occurrence of a repeated line or block, then re-run SAFIM's post-processors and ExecEval for student 300M/600M, teacher-v1, stock Q4\_K\_M and stock bf16. All raw outputs are already in `runs/safim/*/infill/*/generations.jsonl`, so nothing needs re-generating. | ExecEval only, ≈ 1 h | Student gains ≤ 3 points (E18 probes: the content is already wrong); baselines ± 1 |
| D2 | **DRY sweep** on fast SAFIM `infill`, paired student vs stock Q4\_K\_M. `samplers ["dry","top_k"]`, `top_k 1`, `dry_multiplier` {0.8, 2.0}, `dry_base` 1.75, `dry_allowed_length` {3, 6}, `dry_penalty_last_n` 128, `dry_sequence_breakers` `["none"]` so multi-line loops are caught. The prompt tail is already in DRY's history (§2.8), so suffix echo is penalised too. | ≈ 1 h per config per model | Student loops that hit the cap drop by more than half. SAFIM change uncertain (± 2). Stock gains less or loses, because code repeats legitimately. |
| D3 | `repeat_penalty` 1.05 and 1.1 (`samplers ["penalties","top_k"]`), one run each | ≈ 1 h each | Pass@1 falls for stock, as #22 found at 1.2. Run once to document it. |
| D4 | **Silence split:** own-repo-v2 in `argmax` mode (exists in `ownrepo_common.py`), then editor mode with `top_k` {40 (current), 10, 3}, plus E18 C unwanted at each setting, for the student and teacher-v1 | ≈ 1.6 h per own-repo run | Student argmax suppression ≪ 30 %. Editor `top_k 10` cuts student suppression sharply (n enters the infill rule linearly) and changes the teacher little. Unwanted rises for both. This separates "the model abstains" from "the sampler abstains for an uncertain model". |
| D5 | Latency: from D1, D2 and D4, report generated tokens per request. Loops currently burn all 128 tokens of `n_predict`. | free | A loop stop cuts the student's mean decode tokens on block by about 40 % |

---

## 4. Ranked lift list (expected impact ÷ cost)

1. **LD at τ = 1** (T1; T3 to explain it). Config only, about 4 GPU-h. Highest expected impact per hour: both LLM temperature sweeps agree, and our own LD is visibly inert.
2. **LD on all REAL positions** (T4 = E09 arm D at τ = 1). Small change to the fused loss, +25–40 % step time, about 14× more labelled positions. Expected large, especially for L2R and early in training.
3. **Re-test AD under a working LD** (T2). Config only. If AD becomes redundant, it frees about 70 % of the loss value and the Q/K/V capture, and it opens the door to cached sparse logits (#14).
4. **Decode-time measurements D1, D2, D4** on CPU. No training. They change how loops and silence are reported and give the abstention story its mechanism. Baselines must be run paired.
5. **Re-drawing FIM cut points every epoch** over the existing sources (#17). A data-pipeline change that makes 2–4B-token runs possible without building new data.
6. **SKD-style on-policy phase** in the decay window. Needs the pre-check first, then 1–2 days of engineering and about 4 GPU-h per 50M tokens. The literature's best bet for loops.
7. **Pure KD** (T5). Config only. Low expected effect.
8. **Skew KL α = 0.1** (#7) or AKL (#9), only if τ = 1 LD is unstable.
9. **DITTO, unlikelihood, self-contrastive training** (#19–#21), only if loops survive item 6.
10. **Sparse or cached logits** (#14), only after AD is dropped.

## 5. Proposed decisions (for Main / Nick; not taken here)

- **P1. Preempt the resumed E10 1B curve run and use the GPU for T1–T5 (about 11 h) first.** The 1B point measures a recipe that the literature and our own LD trace both say is mis-set (τ = 5 without τ²). It would size a scale-up of a recipe we would not scale. The run can resume from its state afterwards if the curve is still wanted.
- **P2. Pre-register the §3.1 predictions and the adoption rule:** ≥ 0.1 FIM val CE at 50M, then the 300M confirmation at ≤ 2.49.
- **P3. Run D1 (ExecEval only), D4 and D2 on the CPU now.** They need no GPU and no new training. Every decode setting goes on stock and the teacher as well.
- **P4. Run the on-policy pre-check** (teacher-scoring the loop entries) on the CPU. Build SKD only if the prediction holds.
- **P5. Defer any cloud or scale decision** until the 300M confirmation. The scale budget should be sized from the corrected recipe's curve, with data reuse (#17) instead of new data up to about 4 epochs.

## Claims I could not verify

- **Venues not shown on the arXiv page.** Busbridge et al. (ICML 2025), DistiLLM-2 (ICML 2025), SKD (ICLR 2025) and AKL (COLING 2025) are cited as such elsewhere; I tagged them [preprint]. These [peer] venues come from proceedings or anthology listings and citing pages, not from a publisher page I opened: GKD and MiniLLM (ICLR 2024), DistiLLM (ICML 2024), Muennighoff et al. (NeurIPS 2023), Holtzman et al. and Welleck et al. (ICLR 2020), SAFIM (ICML 2024) and Sparse Logit Sampling (ACL 2025; the arXiv text was read).
- **Read from the abstract only:** Guan & Huang, Welleck et al., Dong et al. (RPG) and Guigon et al. Their in-paper numbers are not cited.
- **Not opened here:** Hinton's τ² statement was checked in the PDF text, but the NIPS-workshop venue was not. Minitron's NeurIPS 2024 venue is as recorded in [ad-layer.md](ad-layer.md).
- **The gradient probe in §0** covers 12 val rows and one checkpoint. It measures the norm in logit space, not the norm after back-propagation into the hidden state. The 1/1,300 ratio is large enough that this caveat should not change the conclusion [INFERENCE].
- **The loop detector in §0** is mine, written for this report: a line of > 3 characters repeated ≥ 3 times, or a ≥ 6-character span repeated 3 times back to back, and counted only when generation hit the 128-token cap. It also flags some legitimate repeated code, which is why only cap-hitting outputs are counted. It is not a published metric.
- **"No paper distils a FIM model or a ternary code model"** is a negative result from my searches, not proof.
- **Cost estimates are mine:** T4's +25–40 % step time and the 1.5–2× per-example cost of on-policy are FLOP-level estimates, not measured on the 3090.
