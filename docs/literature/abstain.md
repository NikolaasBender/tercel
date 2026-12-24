# Literature: teaching FIM completion models when NOT to suggest, and measuring the suppression tradeoff

Context for tercel. C20 (provisional) says a 50M-token AST-FIM fine-tune of Qwen2.5-Coder-0.5B cut unwanted suggestions on abstain-v2 from 28.0% to 0.38% (editor mode), while suppression of wanted completions on own-repo stayed at about 4%. Training abstain examples are 7% of FIM rows. Their cursor sits at the end of a complete non-blank line (70%) or before a short closer remainder such as `)` (30%), and the target is only `<|endoftext|>`. abstain-v2 uses the same two position types (`eol` and `close`) in complete files. The editor abstains through llama.cpp's infill sampler, which returns EOG when `3·p(EOG)·n > p(text)`. Sources: `docs/data.md`, `docs/eval-sets.md` and `docs/experiments/E18-abstain-artifact-check.md` in the repo (read-only).

Tags: **[peer]** peer-reviewed venue; **[preprint]** arXiv only; **[grey]** company blog, not peer-reviewed. Every entry below was opened: the arXiv abstract page, the ACL Anthology page or PDF, or the blog itself.

---

## A. Industrial completion filtering and "when to suggest"

### A1. Productivity Assessment of Neural Code Completion
Ziegler et al., 2022. MAPS 2022 (PLDI workshop) **[peer]**. https://arxiv.org/abs/2205.06537
- **What they did:** surveyed GitHub Copilot users and correlated their perceived productivity with telemetry. The acceptance rate of shown suggestions predicted perceived productivity better than persistence-based measures. The paper reports an acceptance rate of about 27% and notes that it varies a lot across users and over time.
- **What tercel can learn:** in production, about 70% of shown suggestions are unwanted, and nearly all of those come from cursor positions where the user would have welcomed some suggestion, just not that one. Our abstain set covers only one narrow kind of unwanted suggestion: nothing is missing, and the cursor sits at a line end or before a closer. **C20 should be worded as "fewer suggestions at complete-line ends in complete files", not as "fewer unwanted suggestions".**

### A2. Don't Complete It! Preventing Unhelpful Code Completion for Productive and Sustainable Neural Code Completion Systems
Sun et al., 2022 (arXiv). Later ICSE 2023 Companion and TOSEM 2024 (venues seen in search listings; the ACM pages were not opened) **[peer]**. https://arxiv.org/abs/2209.05948
- **What they did:** two authors labelled Copilot completions as helpful or not against the ground truth. They found four "low-return prompt" patterns, each seen in this many low-return prompts: Meaningless Names (94), Vague Intention (155), Unopen Context (4), Project-specific Context (180). They then trained a pre-generation estimator (FrugalCoder) that rejects 20% of requests at 97.4% precision. Each pattern in their Fig. 2 comes with a "slightly shaped variant" that does not follow it.
- **What tercel can learn:** their low-return prompts are defined by missing information, not by "nothing to insert". Our abstain class is a different and easier class. Their paired-variant figure is effectively a contrast set: for every abstain-like prompt, an edited near-duplicate that should complete. **Report abstention as "reject X% of requests at Y% precision"**, using a mixed pool of abstain items and true completion sites, so the numbers compare with theirs.

### A3. When to Show a Suggestion? Integrating Human Feedback in AI-Assisted Programming
Mozannar et al., 2023. AAAI 2024 **[peer]**. https://arxiv.org/abs/2306.04930
- **What they did:** CDHF is a two-stage cascade trained on Copilot accept/reject telemetry from 535 programmers and 168k suggestions. It decides whether to generate a suggestion and whether to show it. The current version hides 25% of shown suggestions while guaranteeing that 95% of the hidden ones would have been rejected, and avoids generating 13%. The authors also show that using acceptance as the reward degrades suggestion quality.
- **What tercel can learn:** (1) Their operating point is a constraint on the precision of hiding (at least p that a hidden suggestion would have been rejected). Our analogue is to fix suppression (for example at 4%) and compare unwanted rates at that matched point. (2) The pitfall applies to us. A model rewarded for silence can learn to stay silent where completions are long or hard. **Break suppression down by middle length and by AST node type, not only in aggregate.**

### A4. A Transformer-Based Approach for Smart Invocation of Automatic Code Completion
de Moor et al., 2024. AIware 2024 (DOI 10.1145/3664646.3664760, per the arXiv HTML) **[peer]**. https://arxiv.org/abs/2405.14753
- **What they did:** trained invocation filters on 200k real interactions from the Code4Me plugin. The best model is a small transformer that combines code context with telemetry (JonBERTa). They deployed it with 34 developers over 2 weeks, covering 74k requests. The labels count manually invoked completions as positive even when they were rejected, and they report offline/online discrepancies once the fixed trigger-point rule was removed.
- **What tercel can learn:** timing and intent are part of the label, and a model that sees only code can't recover them. They also show that a fixed trigger-position rule shapes the data distribution. Our abstain sampler is such a rule, applied to the negatives only. **Expect offline numbers from position-rule data to drift online.**

### A5. Control Models for In-IDE Code Completion
de Moor et al., 2026. IDE '26 workshop at ICSE 2026 **[peer]**. https://arxiv.org/abs/2601.20223
- **What they did:** JetBrains uses CatBoost and transformer trigger/filter classifiers on Mellum cloud completion. Only 31% of inferences become shown completions, and only 31% of shown completions are accepted. Label imbalance is 8.7–15 negatives per positive for the trigger and about 2.3–2.5 for the filter. They evaluate at fixed false-negative rates (FNR ∈ {0.01, 0.05, 0.10, 0.20}) and save about 20% of inference requests in A/B tests while improving quality metrics. To train new models they must disable the existing ones, or the label distribution is biased.
- **What tercel can learn:** the field reports the suppression side as a fixed FNR, together with Symbols Completed / Ratio of Completed Code. **Our ~4% suppression is an FNR, and C20 should carry a curve (unwanted rate vs FNR), not one point.** Their warning about deployed filters biasing future labels applies to us too: our abstain-v2 positions come from the same rule as the training abstain cursors, so the eval is biased toward the training rule.

### A6. Full Line Code Completion: Bringing AI to Desktop
Semenkin et al., 2024. arXiv; ICSE-SEIP 2025 per the JetBrains page (not verified) **[preprint / likely peer]**. https://arxiv.org/abs/2405.08704
- **What they did:** a fully local, multi-token, syntax-checked completion engine for IntelliJ under tight time and memory budgets. Online, it produced 1.3× more Python code through completion. Companion grey literature, JetBrains' "AI Code Completion: Less Is More" blog (https://blog.jetbrains.com/ai/2025/03/ai-code-completion-less-is-more/) **[grey]**: a 2.5 MB CatBoost filter on context, typing speed and suggestion features (token scores, entropy, resolved references, repetition) raised acceptance by about 50% and cut the explicit cancel rate by about 40%, "while keeping the ratio of completed code steady".
- **What tercel can learn:** this is the closest deployment analogue: local, small model, CPU. JetBrains kept the generator and put abstention in a separate filter that uses token entropy. That is our infill-sampler rule, but learned. **The success criterion "acceptance up, cancels down, ratio of completed code flat" maps directly onto unwanted ↓ with suppression and own-repo EM flat.**

### A7. ML-Enhanced Code Completion Improves Developer Productivity
Tabachnyk & Nikolov (Google Research blog), 2022 **[grey]**. https://research.google/blog/ml-enhanced-code-completion-improves-developer-productivity/
- **What they did:** a hybrid of ML and semantic engines (SEs) for 10k+ Googlers. Training masks the rest of a line plus follow-up lines. They chose a model of about 0.5B parameters for its latency/quality tradeoff. SE checks filter 80% of uncompilable suggestions, and single-line acceptance rose 1.9× with checks against 1.3× without. Acceptance was 25% single-line and 34% multi-line, counting only suggestions visible for more than 750 ms. Coding iteration time fell 6%.
- **What tercel can learn:** (1) Google's production size choice matches ours. (2) Much of the useful abstention in production comes from validity filtering, not from the model's own silence. Our client post-processing (discard if it equals the suffix or repeats lines) is a weak version of this. **Report which share of the 28%→0.4% comes from model EOG and which from post-processing.** (3) The >750 ms visibility filter means even the denominators of acceptance rates are policy choices.

### A8. AI-assisted Code Authoring at Scale (CodeCompose)
Murali et al., 2023. FSE 2024 **[peer]**. https://arxiv.org/abs/2305.12050
- **What they did:** an InCoder-based model at Meta, with 4.5M suggestions to 16K engineers, 22% acceptance (suggestions shown ≥750 ms) and 8% of code. Its LCM training objective masks spans **only at trigger characters** (`(`, `.`, `=`, …), "characters where the model will be queried during inference".
- **What tercel can learn:** Meta matched the training cursor distribution to the inference trigger distribution for positive examples. **We did the opposite for negatives:** abstain cursors follow a rule that non-abstain cursors rarely meet, so cursor shape alone can predict the label. The fix is to draw positive and abstain cursors from the same trigger distribution, the one llama.vscode actually fires at, so position carries no label information.

### A9. Complete or Abstain? Aligning SQL Completion with User Preferences (PACE-SQL)
Hu et al., 2026. EMNLP 2026 Industry Track **[peer]**. https://aclanthology.org/2026.emnlp-industry.16.pdf
- **What they did:** this is the only paper found that trains abstention *into* a FIM model with empty-string targets. Labels are mined from Tencent IDE logs:
  - "Rejected-and-Empty" (ignored, nothing later inserted) → abstain;
  - inserted code at a trigger position → completion, including "Rejected-but-Implemented".

  The pipeline is CPT → SFT → DAPO RL on Qwen2.5-Coder-14B and DeepSeek-Coder-6.7B. The reward adds a small bonus δ for abstaining when the target is non-empty and the user did not accept. With 20% abstention data, Abstention Recall went from 17.1% to 95.8%. Online acceptance went from 5% to 29%, with displayed suggestions per user-day roughly flat. RL lowered similarity metrics on OpenSQL-FIM because the model abstained on uncertain non-empty cases. The released OpenSQL-FIM (public SQL with constructed abstention samples) is the only public FIM set with empty targets found.
- **What tercel can learn:** (1) Their abstain labels come from behaviour, not from cursor rules, and their completion labels sit at the *same* trigger positions, so position doesn't predict the label. (2) They report abstention recall on empty targets alongside EM/ES on non-empty targets, which is our pair of metrics. They also show a real cost (similarity drops) that our 4% aggregate might hide. (3) Their 20% abstain share against our 7% is a data point for a share sweep. (4) Git history can stand in for logs: "stable" positions (never inserted into) are like Rejected-and-Empty, and positions where a later commit inserted code are like Rejected-but-Implemented. **The second kind is the missing piece in our data.**

---

## B. Abstention and selective prediction (LLMs and code)

### B1. Know Your Limits: A Survey of Abstention in Large Language Models
Wen et al., 2024/2025. TACL 2025 **[peer]**. https://arxiv.org/abs/2407.18418
- **What they did:** a framework for abstention from three angles (query, model, human values) and a catalogue of methods and metrics: abstention precision, recall and F1; coverage; abstention rate; benign answering rate; over-conservativeness. Its summary of instruction tuning: "Instruction tuning on abstention-aware data improves abstention ability but can lead to over-abstention", and its datasets "tend to emphasize only a few question-response formats".
- **What tercel can learn:** our 7% abstain SFT is the method this survey flags for over-abstention, and our abstain data has a single format (two cursor rules). **Report abstention precision, recall and F1 on one mixed pool, plus over-conservativeness on look-alike positives (see B4), instead of two rates on two disjoint sets.**

### B2. Selective Question Answering under Domain Shift
Kamath et al., 2020. ACL 2020 **[peer]**. https://arxiv.org/abs/2006.09462
- **What they did:** abstention policies based on softmax probabilities fail under domain shift because models are overconfident on out-of-domain inputs. A calibrator trained on the model's behaviour, including out-of-domain data, answers 56% of questions at 80% accuracy against 48% for raw probabilities. Evaluation uses coverage at fixed accuracy on mixtures of in-domain and out-of-domain data.
- **What tercel can learn:** (1) Use their evaluation shape: fix risk, report coverage, on a *mixture*. (2) Our eval is in-domain for the abstain rule, so a shift test is missing. **Test on abstention positions the rule never produces:** mid-line after a complete expression, after a blank line, after a comment line, or after a finished statement inside an unfinished block.

### B3. Calibration and Correctness of Language Models for Code
Spiess et al., 2024. arXiv 2402.02047; later versions are cited as ICSE 2025 (venue not verified) **[preprint / likely peer]**. https://arxiv.org/abs/2402.02047
- **What they did:** a framework for calibration in function synthesis, **line-level code completion** and program repair. Generative code models are mostly not well calibrated out of the box. Platt scaling helps but needs correctness data from the same setting.
- **What tercel can learn:** the infill sampler's EOG rule treats `p(EOG)` as a calibrated "nothing to say" probability. After fine-tuning, `p(EOG)` may be confidently high for a surface reason. **Plot reliability for `p(EOG)` at the first decode step against "target is empty" on a mixed pool, for stock and teacher.** Rescaling `p(EOG)` with Platt scaling on a held-out mixed pool is a cheap alternative to more training, and it can be fitted without touching the GGUF.

### B4. XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models
Röttger et al., 2023/2024. NAACL 2024 **[peer]**. https://arxiv.org/abs/2308.01263
- **What they did:** 250 safe prompts across 10 types, chosen because they *resemble* unsafe prompts, plus 200 unsafe contrasts. Refusal training makes models refuse safe prompts that merely look unsafe.
- **What tercel can learn:** this is the right design for our cost side. Suppression measured on random own-repo completion sites says little if those sites rarely look like abstain positions. **Build a "looks like abstain, should complete" set:** cursor at a complete-line end or before a closer, where a real developer then inserted code. Real-FIM Add pre-commit files supply these naturally (C1). Pair it with the abstain set, as XSTest pairs safe and unsafe prompts.

---

## C. FIM benchmarks: empty targets, real insertion sites, hallucination negatives

### C1. Structure-Aware Fill-in-the-Middle Pretraining for Code (AST-FIM; Real-FIM-Eval)
Gong et al., 2025. arXiv **[preprint]**. https://arxiv.org/abs/2506.00204 · dataset card https://huggingface.co/datasets/gonglinyuan/real_fim_eval
- **What they did:** introduced AST-FIM (masking whole syntax nodes), which gains up to 5 points over random-character FIM on standard benchmarks at 1B/8B. They also built Real-FIM-Eval from 30k+ commits (Jan–Feb 2025, 228 repos, 12 languages). The `Add` split (17,879 items) treats code a developer *added* as the middle; `Edit` (13,922) uses a conflict-merge format. The metric is character-level perplexity of the gold middle.
- **What tercel can learn:** by construction there are no empty middles (an inference from the card: every Add item is an inserted segment). **The Add split is still the best natural contrast set for C20.** Each pre-commit file with the cursor at the insertion point is a real place where the developer wanted code. Many of those points sit at a line boundary after a complete line, exactly where our abstain rule fires. Our public abstain items already come from Real-FIM Add *post*-commit files; the matching *pre*-commit insertion points are their natural opposite, with no construction choices of ours. Filter to insertions whose cursor satisfies the abstain rule, then measure suppression there.

### C2. ExecRepoBench: Multi-level Executable Code Completion Evaluation
Yang et al., 2024. arXiv **[preprint]**. https://arxiv.org/abs/2412.11990
- **What they did:** 1.2K repository-level Python completion samples. Code is masked at AST levels (statement, expression, function) and scored by execution (Pass@1) as well as ES. They also fine-tuned Qwen2.5-Coder-Instruct-C on Repo-Instruct.
- **What tercel can learn:** every item has a non-empty target, so it can't measure abstention. It is useful for the cost side: **a model trained to abstain should not lose Pass@1 on statement-level masks**, whose cursor sits at line starts or ends. That gives an executable check that suppression isn't concentrated on whole-statement insertions.

### C3. Delulu: A Verified Multi-Lingual Benchmark for Code Hallucination Detection in FIM Tasks
Erfanian et al., 2026. arXiv **[preprint]**. https://arxiv.org/abs/2605.07024
- **What they did:** 1,951 FIM samples across 7 languages and 4 hallucination types (invented methods, invalid parameters, undefined variables, non-existent imports). A frontier LLM generates the negatives, four judges vet them, clustering mines harder ones, and Docker verifies them. A final human review "removes any remaining biased or trivially decidable samples". Models from 0.5B to 32B were evaluated, including a six-point Qwen2.5-Coder scaling slate. The best reaches 84.5% pass@1.
- **What tercel can learn:** (1) A synthetic-negative benchmark that treats "biased or trivially decidable" items as a known failure and removes them explicitly. Our abstain set has no such step. (2) It covers a different kind of unwanted suggestion (wrong but plausible) and includes Qwen2.5-Coder-0.5B. It is a cheap extra cost-side eval: **abstention training should not make hallucinations worse.**

### C4. Synthetic Hallucinations, Real Gains: Hard Negatives from Frontier Models for FIM Hallucination Mitigation
Erfanian et al., 2026. arXiv **[preprint]**. https://arxiv.org/abs/2606.03130
- **What they did:** three frontier models generate plausible-but-wrong FIM completions as hard negatives, and those negatives are contrasted with the true developer edit in SFT, with a DPO/ORPO comparison. On Qwen2.5-Coder-7B-Instruct, 100K rows add +18.8 EM on Delulu and improve every HumanEval-Infilling split and SAFIM subset. At 3B the gain is +12.8 EM with a "small, characterised general-FIM trade-off" that the authors attribute to capacity. Curation filters negatives by an LLM-judged "fool rate", a difficulty signal.
- **What tercel can learn:** (1) **Smaller models pay a measurable general-FIM cost** for negative-style training, and at 0.5B with ternary weights we should expect a larger one. That is a reason to keep SAFIM and Real-FIM in every abstain-share sweep arm. (2) Fool-rate curation means keeping only negatives a strong judge cannot trivially tell apart from positives. Our analogue: drop or rebalance abstain examples that a cursor-shape-only classifier flags with high confidence (D3).

---

## D. Shortcut learning and annotation artifacts (methodological warning)

### D1. Annotation Artifacts in Natural Language Inference Data
Gururangan et al., 2018. NAACL 2018 **[peer]**. https://aclanthology.org/N18-2017
- **What they did:** a fastText classifier that sees only the hypothesis gets 67% on SNLI and 53% on MultiNLI, against about 34–35% for the majority class. Negation words and hypothesis length predict the label. They split test sets into Easy (the hypothesis-only model is right) and Hard, and strong models score far lower on Hard. They warn that deleting Easy items creates new artifacts; a better remedy is to **balance artifacts across labels**.
- **What tercel can learn:** this is our exact risk. A "cursor-shape-only" model (character before the cursor, rest of the line, indentation of the next line, no semantics) may separate abstain from non-abstain training rows. E18 already measures this AUC. The next steps follow this paper: **(a) report unwanted and suppression on the Hard partition** (items the shape-only model gets wrong); **(b) fix the data by balancing,** adding non-abstain FIM rows whose cursor meets the abstain rule (the middle is a real inserted line or statement), not by deleting abstain rows.

### D2. Hypothesis Only Baselines in Natural Language Inference
Poliak et al., 2018. *SEM 2018 **[peer]**. https://aclanthology.org/S18-2023
- **What they did:** across 10 NLI datasets, a model that ignores the premise significantly beats the majority baseline on many. They argue that a partial-input baseline is a standard diagnostic.
- **What tercel can learn:** **make the partial-input baseline a fixed row in every abstain table.** Candidate partial inputs: the line around the cursor only; the prefix only, with the suffix removed; the suffix only. If any of these predicts the teacher's silence nearly as well as the teacher does, C20 is at least partly a shape detector.

### D3. Right for the Wrong Reasons: Diagnosing Syntactic Heuristics in NLI (HANS)
McCoy et al., 2019. ACL 2019 **[peer]**. https://arxiv.org/abs/1902.01007
- **What they did:** named three fallible heuristics (lexical overlap, subsequence, constituent) and built HANS, a controlled set where each heuristic gives the wrong answer. MNLI-trained models, BERT included, do very poorly on it.
- **What tercel can learn:** name our candidate heuristics and build a small controlled set for each, where the heuristic is wrong:
  - "line end → silent": complete line, but the next statement is missing;
  - "before `)` → silent": a closer is present, but an argument is missing;
  - "complete file → silent": the cursor is at a mid-line position.

  Then report per-heuristic failure rates. E18's probes (a) and (b) are close to this; HANS adds the discipline of one subset per heuristic.

### D4. Evaluating Models' Local Decision Boundaries via Contrast Sets
Gardner et al., 2020. Findings of EMNLP 2020 **[peer]**. https://arxiv.org/abs/2004.02709
- **What they did:** proposed that dataset authors perturb test items minimally so the gold label changes. On 10 datasets, performance on these contrast sets was up to 25% lower than on the originals.
- **What tercel can learn:** a minimal-edit pair for each abstain item. Delete a necessary token or statement right after the cursor, so that inserting it is now correct (the file no longer parses), while the cursor shape stays the same. **The paired metric "silent on the original and completes on the contrast" isolates whether the model reads completeness or reads the cursor shape.** It is cheap and deterministic: no model judge needed, and a parser can check that the edit broke completeness.

### D5. Shortcut Learning in Deep Neural Networks
Geirhos et al., 2020. Nature Machine Intelligence 2020 **[peer]**. https://arxiv.org/abs/2004.07780
- **What they did:** a perspective that unifies many deep-learning failures as shortcuts: decision rules that work on standard benchmarks and fail under harder or real-world tests. The authors recommend out-of-distribution test sets as standard practice in benchmarking and interpretation.
- **What tercel can learn:** a large, sudden drop (28% → 0.4%) after only 50M tokens with 7% abstain rows is the textbook shortcut signature when train and test share a construction rule. **Treat C20 as unproven until it holds on an abstain set built by a different procedure** (for example the git-stable positions under C1, or log-like behavioural labels as in A9).

---

## Synthesis

1. **No published work tests our exact setup.** We found nothing that trains a code FIM model with rule-constructed empty-middle examples and checks it for construction artifacts. The nearest is PACE-SQL (A9). It reports a jump similar to C20's (abstention recall 17.1% → 95.8% with 20% abstain data), but its labels are behavioural and its positives sit at the same trigger positions. Industrial work (A3–A6) uses **external filters** with telemetry, and fine-tuning the generator to abstain is rare.
2. **Industry defines "unwanted" by user behaviour, not by whether the file is complete.** About 70% of shown suggestions are rejected (Copilot 27% acceptance; JetBrains 31% of 31%). Our abstain set covers a narrow, easy sub-case. C20 should be scoped that way.
3. **The tradeoff is always a curve at fixed FNR or precision:** FrugalCoder rejects 20% at 97.4% precision; CDHF hides 25% with a 95% rejection guarantee; JetBrains reports FNR ∈ {1, 5, 10, 20}%. A single "28%→0.4% unwanted, 4% suppression" point can't be compared with this literature, or even with stock at a different EOG multiplier. **Sweep the infill sampler's EOG constant (the `3` in `3·p(EOG)·n`) for stock and teacher, and plot unwanted against suppression.** If stock with a larger constant reaches about 1% unwanted at about 4% suppression, the fine-tune adds little.
4. **The suppression denominator is the weak point.** If own-repo completion sites rarely sit at abstain-shaped cursors, 4% suppression is uninformative. XSTest-style look-alikes (B4), HANS-style per-heuristic sets (D3) and Gardner-style minimal pairs (D4) are the established fixes. **Real-FIM Add pre-commit insertion points that satisfy the abstain rule (C1) are a ready-made natural set** of places that look like abstain sites but where code is wanted.
5. **The artifact diagnostic is standard:** a partial-input, cursor-shape-only classifier (D1, D2) plus an Easy/Hard split, reporting C20 on Hard. E18's AUC is the first half; the Easy/Hard report is the second.
6. **The data fix is to balance, not delete** (D1). Add positive FIM rows whose cursor meets the abstain rule (line-end insertions of real next statements; argument insertions before `)`), so cursor shape carries no label information. CodeCompose's trigger-character masking (A8) is the positive-side precedent; PACE-SQL's same-position completion samples are the joint precedent.
7. **Expect a capacity cost at 0.5B and ternary.** Negative-style training costs general FIM at 3B (C4), and abstention-aware tuning is known to over-abstain (B1). Every abstain-share arm needs SAFIM, Real-FIM and own-repo EM, plus suppression broken down by middle length and node type (A3's pitfall).
8. **Calibration route:** abstention runs through `p(EOG)`, and code models are poorly calibrated out of the box (B3) and overconfident under shift (B2). Reliability plots of first-step `p(EOG)` on a mixed pool, plus optional Platt rescaling, cost no training.
9. **Where the literature is silent:** the right abstain share for small or quantized FIM models (PACE-SQL uses 20%; nobody sweeps it); whether abstention survives distillation into a ternary student; and any public, general-language FIM benchmark with empty targets (none found; OpenSQL-FIM covers SQL only).
10. **Suggested experiment design, ordered by cost:**
    - (i) EOG-constant sweep on stock and teacher → unwanted-vs-suppression curves;
    - (ii) cursor-shape-only classifier → Easy/Hard split of abstain-v2 and of the suppression set;
    - (iii) look-alike positives from Real-FIM Add pre-commit insertion points that meet the abstain rule, plus Gardner minimal-edit contrasts of abstain items;
    - (iv) only if (i)–(iii) show a shortcut: a 50M-token rerun with cursor-balanced positives, and abstain shares of {0, 3.5, 7, 14}% at a fixed seed, scored on all of the above plus SAFIM/Real-FIM.

## Claims I could not verify

- **de Moor et al. 2024 (A4), "34% filter rate at 3% false-negative rate":** only seen second-hand in the Control Models paper (A5); not found in the A4 HTML text I searched.
- **Mozannar et al. (A3) numbers:** A4 quotes "hide 53% … 91% rejected" from an earlier version; the current arXiv HTML says 25% / 95%, and that is what I report. Which version AAAI printed was not checked.
- **"GitHub Copilot has a logistic-regression trigger model" (Thakkar 2022):** a reverse-engineering blog cited by A5; not opened.
- **Venues not confirmed on the publisher page:** Sun et al. at ICSE-Companion 2023 / TOSEM 2024 (search listings only; ACM blocked); Semenkin et al. at ICSE-SEIP 2025 (not checked); Spiess et al. at ICSE 2025 (only seen as "Spiess et al., 2025" in citing papers).
- **"Real-FIM-Eval has no empty middles":** inferred from the dataset card's construction; the data files were not scanned.
- **"No public general-code FIM benchmark with empty targets exists":** a negative from my searches, not proof.
- **JetBrains "Less Is More" numbers (≈+50% acceptance, ≈−40% cancels):** company blog, A/B details not published.
- **Google blog numbers:** company blog, not peer-reviewed. The post itself was revised once to remove a claim that did not reach statistical significance.
- **PACE-SQL figure values other than the 17.1% → 95.8% abstention recall and 5% → 29% acceptance:** those two are stated in the text; other values came from garbled figure extraction and are not cited.
