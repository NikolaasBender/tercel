# Literature: the open questions

Written 2026-12-24 from four research reports. Every cited paper was opened by the agent that cites it, and the links are in the reports. The sections below summarise them, with what tercel takes from each; papers marked `[preprint]` or `[grey]` in the reports carry less weight. Each report ends with a list of claims it couldn't verify.

| Question | Report | Experiment / claim |
| --- | --- | --- |
| Which layer for attention-relation distillation? | [literature/ad-layer.md](literature/ad-layer.md) | E08, C10 |
| Loss on the FIM middle only, or on all tokens? | [literature/fim-loss.md](literature/fim-loss.md) | E09, C11 |
| Abstain share; suppression vs unwanted suggestions | [literature/abstain.md](literature/abstain.md) | E18, C20 |
| Forgetting in fine-tuning; ternary training specifics | [literature/forgetting-and-ternary.md](literature/forgetting-and-ternary.md) | E06/C19, Gate 1/Phase 5, C14, embedding |

## Attention-distillation layer (E08, C10)

- **Use a single layer, but probably not the last.** MiniLMv2's 24-layer teachers did best at layer 18–20 rather than the top. Udagawa et al. found one or two layers below the top best. BitDistill's own per-layer sweep on Qwen3-0.6B (28 layers) peaks at layers 16 and 23, and its released script uses layer 24 of 28.
- **Attention distillation may add nothing for decoder QAT.**
  - Matching every layer hurt ternary GPT-2 and OPT (TSLD).
  - Adding attention distillation to logit KD lowered LLaMA-7B from 63.1 to 61.1 (LLM-QAT).
  - Minitron finds logit-only KD enough when depth isn't reduced, which is our case.
  - BitDistill's gain from attention distillation (about 0.9) is about the size of seed noise.
- **Code-structure probing is split by depth.** Hidden states encode syntax best in the middle layers; attention lines up with the AST best in deeper layers. Nothing covers FIM.
- **For tercel:** the planned "last 3–4 layers" sweep would miss the published optima. Add a no-AD control and a mid-depth arm, and run seeds, because the expected effect is near the noise. C10 can only be stated as "a late band".

## Middle-only vs all-token loss (E09, C11)

- **No paper tests it for FIM, in training or in distillation.** Every FIM pretraining recipe uses all-token loss. Bavarian et al.'s claim rests on unreported preliminary runs.
- **Best analogue: prompt-loss weight in instruction tuning.** For short-completion data, a small non-zero prompt weight of about 0.01–0.5, most often around 0.2–0.3, beats both 0 and 1 (Huerta-Enochian, EMNLP 2024; WIT, TACL 2025; Shi et al., NeurIPS 2024). Full weight lengthens outputs.
- **Distillation papers don't compare the two either.**
  - GKD, MiniLLM, DistiLLM and BitDistill put KD on target positions and add a separate all-token LM loss for general ability. In BitDistill that is the 10B-token continued-pretraining stage, which we skip.
  - TSLD (ternary) uses all-token KD and warns that easy, confident tokens overfit when combined with CE.
- **For tercel:** E09 should be designed around two traps:
  - **Normalisation:** an all-token mean shrinks the middle's gradient, and abstain rows almost vanish. Normalise middle and context separately.
  - **Unrealistic targets:** suffix and sentinel targets don't occur at deployment. Exclude sentinels.

  Add a context-weight-0.2 arm. Expect E09 to move L2R loss more than FIM EM, because L2R rows already have all-token loss.

## Abstain share and the suppression tradeoff (E18, C20)

- **Closest precedent: PACE-SQL** (EMNLP 2026 Industry). With 20% abstain data and labels from user logs, abstention recall went from 17.1% to 95.8%. There, cursor position can't predict the label. In tercel, abstain cursors follow a construction rule (end of a complete line, or before a short closer) that ordinary cursors rarely meet. That shortcut risk is the classic one: hypothesis-only artifacts in NLI.
- **Industry reports a curve, not a point.** Copilot, CodeCompose, JetBrains and "Don't Complete It" report a curve, or a filter rate at a fixed false-negative rate.
- **For tercel** (E18 amendments, sent to AbstainCheck):
  1. **Stop-rule sweep:** sweep the infill stop-rule factor for stock and the teacher. The fine-tune's value is the gap between the two curves.
  2. **Boundary suppression test:** pre-commit Real-FIM Add sites whose cursor matches the abstain rule.
  3. **Standing baseline:** a classifier that sees only the cursor's surroundings. Report C20 on the items it gets wrong.
- **If it's an artifact:** add real completions at abstain-shaped cursors rather than removing abstain rows.

## Forgetting, schedules, warm-up and ternary specifics

- **E06 is the expected result.**
  - Forgetting grows as a power law in update steps (Kalajdzievski) and with longer code fine-tuning (Biderman et al.).
  - It is worst for heavily overtrained models (Springer; Marek). Qwen2.5-0.5B saw about 36k tokens per parameter.
  - **Remedy:** replay of 1% (Bethune) to 5–25% (Ibrahim) of old data, or a KL-to-stock term (Marek). Bavarian: 100% FIM hurts L2R loss, ≤ 90% doesn't. tercel's mix is already about 70% L2R targets.
- **Schedules.**
  - Compare only fully decayed checkpoints. E06's 100M/200M points were taken near peak LR, so they are biased low. C19 still holds, because it compares E06's decayed final against E05.
  - Decay to zero (Bergsma).
  - A WSD schedule with 20% cooldown branches (Hägele) answers "how many tokens" from one run.
- **BitDistill's warm-up** (Gate 1 / Phase 5):
  - It is 10B tokens of general web text with plain next-token loss, and the paper gives no LR, schedule or token-scaling curve.
  - At 0.6B it adds +0.13 on MNLI but +0.71 BLEU / +0.56 ROUGE-2 on summarisation, which is closer to FIM (generation).
  - tercel's Phase 5 uses code rather than web text, a deviation to log if it runs.
- **Ternary budgets and settings.**
  - Recovering general quality takes 30B (ParetoQ), 350B (BitCPM4) or 4T (BitNet 2B4T) tokens. tercel can only aim for task-specific recovery through distillation.
  - **Settings:** ternary LRs of about 5–10× the bf16 LR, weight decay 0 late, an LR re-warm after surgery (BitCPM4), and a ~100-step loss spike after surgery (Nielsen). E07's arms (1e-4 to 1e-3, against the teacher's 5e-6) are in that range.
- **Parity floor (C14) and the embedding.**
  - Quantization sensitivity grows with training in published work (Ouyang; Kumar; Chen), and activation outliers concentrate at `o_proj`/`down_proj` inputs (BitNet a4.8). No paper studies fp32-vs-fp64 parity of a QAT model, so C14 is new.
  - No paper ablates embedding precision for ternary models; a Q8\_0 / Q6\_K / F16 embedding comparison would be a contribution.
