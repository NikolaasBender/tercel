# Lambda Research Grant: draft application (tercel)

**On hold (2026-12-30, [D056](../decisions.md)).** The project is wound down and nothing has been submitted; submitting is Nick's call. The numbers below are as of 2026-12-29, and the E24 curve the ask depends on stopped at 450M stable tokens. Draft for Nick to review and submit himself; no account was created. Updated 2026-12-29 with the recipe repair (E20, D049–D054); first drafted 2026-12-26.

- **Program page:** <https://lambda.com/research> (read 2026-12-26): "qualifying researchers up to $5,000 in cloud credits to develop and showcase their work using Lambda's Instances, with select research to be featured on our website." The form's welcome screen says: "Apply to be considered for up to $5,000 in credits for Lambda's On-Demand Cloud Platform." Eligibility criteria and turnaround are not published.
- **Form:** Typeform <https://form.typeform.com/to/Wn8YWMIj> ("Lambda Research Grant Application Form").
- **Form fields verified** on 2026-12-26 from the form definition embedded in the live Typeform page: titles, descriptions, field types, required flags, order. Re-checked on 2026-12-29: same 19 fields (5 of them inside the contact group), same types and required flags. *compute-credits.md* (2026-12-24) said the questions weren't readable; they are now. **No field has a length limit** (empty `validations` apart from `required`), so the word counts below are for guidance only. Typeform's own default caps on short-text fields weren't checked; the one short-text answer is kept under 255 characters to be safe.
- **No fields are marked [UNVERIFIED FORM FIELD].** Not verified: the eligibility rules and how answers are scored.
- **Answers are plain text.** Paste the contents of each `text` block.
- Lambda's 1× H100 on-demand prices, from [lambda.com/pricing](https://lambda.com/pricing), re-checked 2026-12-29: **$3.79/h PCIe, $4.89/h SXM**. The 450 H100-hours asked for cost $1,706–2,201 there, well under the $5,000 cap.

## 1. Contact Information (group)

| Sub-field | Required | Answer |
|---|---|---|
| First name | yes | <<NICK: first name>> |
| Last name | yes | <<NICK: last name>> |
| Phone number | no | <<NICK: optional>> |
| Email | yes | <<NICK: email>> |
| Company | no | `Independent researcher` <<NICK: or leave blank>> |

## 2. Related Publications (if any) (optional, long text)

Form prompt: "Provide a link to your own relevant papers, project pages, or other supporting materials such as demos or prototypes which may have shown good results on small datasets"

```text
No papers yet; the paper is in progress. The project is an open lab notebook with every result linked to its raw logs:
- Code, notebook, decisions and experiment pages: https://github.com/NikolaasBender/tercel
- Project site: https://nikolaasbender.github.io/tercel/
- Pre-registered plan and claims ledger: https://github.com/NikolaasBender/tercel/blob/main/docs/plan.md and https://github.com/NikolaasBender/tercel/blob/main/paper/claims.md
- Small-scale result, the int8 VNNI ternary kernel for llama.cpp (2.8-3.0x faster prompt processing than Q4_K_M on a 4-thread laptop CPU, bit-identical outputs): https://github.com/NikolaasBender/tercel/blob/main/docs/experiments/E17-ternary-pp-kernels.md
- Small-scale result, a first 1B-token distillation run and why it stopped at 600M: https://github.com/NikolaasBender/tercel/blob/main/docs/experiments/E10-distill-full.md
- Small-scale result, the repaired recipe (4.5x the first recipe's SAFIM score at 300M tokens): https://github.com/NikolaasBender/tercel/blob/main/docs/experiments/E20-recipe-repair.md
- Results log: https://github.com/NikolaasBender/tercel/blob/main/docs/results-log.md
```
*Count: 103 words, 1141 characters.*

"4.5x": fast SAFIM 12.25 / 2.73 = 4.49 at 300M ([D053](../decisions.md), E20).

## 3. Research Problem (required, long text)

Form prompt: "What problem does your research address, why is it important, and what success looks like?"

```text
Code autocomplete in the editor runs on every keystroke pause, so it has to be fast, and for many developers it has to be local: private code, no server, an ordinary laptop. Today the standard local option is a small coder model quantized to 4 bits (for example Qwen2.5-Coder-0.5B at Q4_K_M in llama.cpp). Ternary (1.58-bit) weights promise a smaller file and much cheaper matrix multiplies on CPUs, but we have found no published ternary model that keeps fill-in-the-middle (FIM) quality at this size.

tercel distills Qwen2.5-Coder-0.5B into a ternary student with a BitDistill-style recipe (SubLN, logit distillation and attention-relation distillation, from a FIM-fine-tuned teacher). The research question is how the student's FIM quality scales with distillation tokens, and whether it reaches the 4-bit model's.

Success, as pre-registered: on a laptop CPU (Intel i7-1185G7), the ternary student matches or beats stock Qwen2.5-Coder-0.5B at Q4_K_M on SAFIM pass@1, exact match on a held-out own-repository FIM set and the unwanted-suggestion rate, at equal or lower median time-to-suggestion in llama.vscode. The deployment half already holds: our ternary kernel processes prompts 2.8-3.0x faster than Q4_K_M, and the file is 250 MB against 398 MB. The quality half is open. Our first recipe stalled (fast SAFIM infill 4.4 at 600M tokens; teacher 42.8). After fixing three recipe defects, the student scores 12.3 at 300M tokens on the same data. The bar is 39.5 (stock Q4_K_M, full SAFIM, same CPU backend). What we need to learn is the token-scaling curve of the repaired recipe. A well-measured negative answer (the token budget at which ternary 0.5B stops being worth it) is also a useful outcome.
```
*Count: 267 words, 1707 characters.*

Sources:
- Success criteria: [plan.md](../plan.md) (frozen 2026-12-20). Kernel: [E17](../experiments/E17-ternary-pp-kernels.md). Sizes: [C05](../../paper/claims.md#c05).
- First recipe: [D048](../decisions.md), fast SAFIM 4.40 at 600M. "Teacher 42.8" is teacher-v1's fast SAFIM on the CPU fork, 42.82.
- Repair: [D049](../decisions.md), [D053](../decisions.md), [E20](../experiments/E20-recipe-repair.md). 12.25 at 300M; the three defects are τ, supervised positions and the SubLN init.
- Bar: 39.53, stock Q4_K_M full SAFIM infill on the CPU fork ([D054](../decisions.md)). The student's 12.25 is the fast subset, so the text names the bar as "full SAFIM".

## 4. Relevance and Novelty (required, long text)

Form prompt: "What are the key related works and trends in this field, and how does your approach offer something new?"

```text
Related work and trends:
- BitNet b1.58 (https://arxiv.org/abs/2402.17764) and BitNet b1.58 2B4T (https://arxiv.org/abs/2504.12285) show ternary LLMs trained from scratch on up to 4T tokens.
- ParetoQ (https://arxiv.org/abs/2502.02631) finds that 1.58-bit quantization-aware training of a pre-trained model saturates around 30B tokens for general quality (MobileLLM-125M setting); Spectra/TriLM (https://arxiv.org/abs/2407.12327, 99M-3.9B parameters, 300B tokens) finds ternary models beat float ones per bit only above about 1B parameters.
- BitDistill (https://arxiv.org/abs/2510.13998) uses SubLN, a 10B-token continued-pretraining stage and distillation to match full-precision fine-tuning on classification (Qwen2.5-0.5B on MNLI: 79.98 vs 79.91) and also reports summarisation. It reports no token-scaling curve; its code is only in an unmerged pull request (https://github.com/microsoft/BitNet/pull/382, open when we checked on 2026-12-29).
- SAFIM (https://arxiv.org/abs/2403.04814) is the syntax-aware FIM benchmark we use.

What is new here:
1. BitDistill-style distillation applied to code FIM, a generation task scored by execution and exact match, with an open trainer.
2. Measured recipe defects and fixes: at BitDistill's temperature 5 without a temperature-squared factor, our logit-distillation gradient was about 1/1,300 of the cross-entropy gradient; SubLN inserted at scale 1 broke the starting model. Fixing both and distilling on context positions raised fast SAFIM at 300M tokens from 2.7 to 12.3.
3. A token-scaling curve for task-specific ternary distillation from warmup-stable-decay runs with cooldown branches, with pre-registered stop rules, and the finding that mean validation loss misranks these students while teacher-forced argmax accuracy orders them as SAFIM does.
4. An end-to-end deployment path: a llama.cpp fork for Qwen2 with SubLN and ternary weights, a mixed TQ2_0/Q2_0 storage scheme (TQ2_0 cannot store 896-wide rows) and an int8 VNNI ternary GEMM that is 2.8-3.0x faster than Q4_K_M on prompts.
5. Measurement findings we have not seen published: a parity noise floor for ternary models with int8 activations (PyTorch fp32 vs fp64 disagree, and the floor changes with training), and abstention behaviour of FIM models measured against the editor's stop rule.
```
*Count: 313 words, 2303 characters.*

Sources:
- **arXiv:** all six links returned HTTP 200 with the expected titles on 2026-12-26. ParetoQ's "≈30B tokens for 1.58-bit" and the Spectra settings are from [forgetting-and-ternary.md](../literature/forgetting-and-ternary.md) (B4, B5). The BitDistill pipeline and MNLI numbers are from the same file (B3) and [ad-layer.md](../literature/ad-layer.md) (§7).
- **BitDistill code:** [D049](../decisions.md) found it only in the unmerged PR microsoft/BitNet#382. The GitHub API on 2026-12-29 shows it as "feat: add BitNet Distillation (BitDistill) pipeline code", state open, not merged. The 12-26 draft's "no public training code" was wrong and is corrected here. `literature/ad-layer.md`'s dead `tree/main/bitdistill` link is someone else's file to fix, per D049.
- **Point 2:** [E20](../experiments/E20-recipe-repair.md) "Evidence". The LD gradient was 0.00045 vs CE's 0.595 (12 val rows, E10's 600M checkpoint); with SubLN at scale 1, FIM CE was 18.9.
- **Point 3:** [D052](../decisions.md) and [E22](../experiments/E22-ce-task-gap.md).
- **Points 4–5:** [C13](../../paper/claims.md#c13), [C14](../../paper/claims.md#c14), [C18](../../paper/claims.md#c18), [C20](../../paper/claims.md#c20). "Not seen published" for C14 rests on the literature review ([literature.md](../literature.md): "No paper studies fp32-vs-fp64 parity of a QAT model"), so it's [INFERENCE] from a non-exhaustive search. The τ = 5 / τ² point is checked against the literature agents' report ([distill-efficiency.md](../literature/distill-efficiency.md)). The claim is only that **our** gradient was inert, not that BitDistill's was.

## 5. Challenges (required, long text)

Form prompt: "What are the main challenges, technical and non-technical, you foresee?"

```text
Technical:
- The gap is still large. At 300M tokens the repaired student scores 12.3 on fast SAFIM infill against the teacher's 42.8 on the same CPU backend, and the bar to beat is stock Q4_K_M at 39.5 (full SAFIM). How the curve continues is unmeasured. A 1B-token curve on our own 3090 comes first, and its decayed 500M and 1B points size the request.
- Metrics: in this regime mean validation loss does not track task accuracy, so screens use teacher-forced argmax accuracy and run SAFIM at decision points. Objective changes (reverse KL, skew reverse KL, a lower temperature, more cross-entropy weight) are being tested against that metric now.
- Failure modes seen in the first recipe's student: repetition loops, and suggestions suppressed by llama.cpp's infill stop rule (30% of own-repo items, mostly the sampler). Repetition penalties, DRY and truncation did not help, so fixes have to come from training.
- Evaluation hygiene: batched llama-server serving is not deterministic, and CPU and CUDA backends give different outputs, so every comparison runs single-slot on one backend.
- Data: 1B tokens of FIM data exist; up to 9B more must be built with the same pipeline from The Stack (dedup), which is CPU work on our side.
- The H100 speedup over our RTX 3090 is assumed (2-4x), not measured; we will measure it first and resize the plan.

Non-technical:
- One person, one consumer GPU (about 53 hours per 1B tokens on the repaired recipe), so a 10B-token run would take about three weeks locally and seeds are rarely repeated. Credits remove that bottleneck.
- Keeping claims honest as results come in; we handle this with a pre-registered plan, a claims ledger and a decisions log in the repository.
```
*Count: 289 words, 1712 characters.*

Sources:
- Fast SAFIM 12.25 vs teacher 42.82 on CPU, gap −30.57 [−33.85, −27.29] ([D053](../decisions.md)).
- Metric: [D052](../decisions.md). E23's arms are from [E23](../experiments/E23-argmax-objective.md): RKL, SRKL, τ = 0.5, and CE2 (LD weight halved). It was running from 2026-12-29 13:37.
- Silence split, 6.5% model vs 25% sampler, and the decode checks: [D050](../decisions.md), on the E10 600M student.
- Backend differences: D050 (stock Q4_K_M raw outputs match on 198/300 block items, CUDA vs CPU).
- "Up to 9B more": a 10B run minus distill-v2's 1.02B.
- "About three weeks": 10B × 53.4 h = 534 h ≈ 22 days.
- **Removed:** the 12-26 draft's "two-point fit predicts a 1.2-nat gap at 10B". It described the defective recipe. No new extrapolation replaces it.

## 6. GPU Compute Needs (required, **number field**)

Form prompt: "How much GPU compute are you applying for (at the scale of 100, 1,000, or 10,000 H100 hours), and how will it support your research goals?"

```text
450
```

The field type is `number`, so it takes only a number of H100-hours, with no room for the "how will it support" part. That justification is the first paragraph of **Roadmap** (field 12).

Sizing:
- Measured: recipe CB runs at 5.22–5.24k tok/s on the RTX 3090, ≈ 53.4 h per 1B tokens.
- **Assumed:** an H100 is 2–4× faster, giving 13.4–26.7 H100-h per 1B tokens.
- Planned: 16.0B tokens, 214–427 H100-hours. The token breakdown is under "What support do you need?" in [templar.md](templar.md).
- At Lambda's on-demand prices, 450 h costs $1,706 (PCIe) to $2,201 (SXM), inside the $5,000 cap.
- A larger number (up to about 1,000 h ≈ $4,890 on SXM) would need more work in the plan, such as more seeds or a 1.5B-teacher ablation. This draft doesn't budget either.
- **Revise after E24:** if the 500M→1B step is flat, cut this number (Roadmap M0).

## 7. Notable Achievements (required, long text)

Form prompt: "Briefly describe something impressive you or your team has published or built."

```text
<<NICK: one or two sentences of personal background (role, prior work), if wanted.>>
In tercel, built <<NICK: confirm 'solo'; consider saying that AI coding assistants were used>> in under two weeks on one RTX 3090 and all public:
- An int8 VNNI GEMM for ternary weights in a llama.cpp fork: prompt processing at 1,390 and 1,309 tokens/s in two runs against 471 and 460 for Qwen2.5-Coder-0.5B Q4_K_M (pp512, Intel i7-1185G7, 4 threads), bit-identical to the reference path on 200/200 prompts.
- A FIM teacher that beats stock Qwen2.5-Coder-0.5B Q4_K_M on full SAFIM infill on the same CPU backend, 42.44 vs 39.53 (+2.90, 95% CI +1.60 to +4.20), and cuts unwanted suggestions on complete code from 28.0% to 0.38%.
- A diagnosed and repaired distillation recipe: within two days of our first long run stopping, the repaired recipe scored 12.3 on fast SAFIM at 300M tokens against the first recipe's 2.7 on the same data (paired +9.5, 95% CI +7.4 to +11.7).
- A full, reproducible pipeline: hash-verified FIM data from The Stack, a distillation trainer with bit-exact resume, direct ternary export, and eval harnesses for SAFIM, own-repo FIM, abstention and editor latency.
- Open science practice: a frozen pre-registration, a claims ledger and a daily lab notebook, which record the failed run as plainly as the successes.
```
*Count: 217 words, 1321 characters.* (including the <<NICK>> placeholders)

Sources:
- Kernel: [E17](../experiments/E17-ternary-pp-kernels.md) / [C18](../../paper/claims.md#c18). The AVX-512 laptop end-to-end logits check is still pending; bit-identity was shown on AVX2, so "bit-identical … on 200/200 prompts" is accurate as stated.
- Teacher: CPU numbers from [D054](../decisions.md), `runs/e21/backend-reruns.md` step 4. The 12-26 draft used the CUDA comparison against stock bf16 (42.64 vs 40.69). The CPU Q4_K_M comparison is the one that matches the deployment bar. Abstention: [C20](../../paper/claims.md#c20).
- Repair timing: E10's stop rule fired 2026-12-26 09:03 ([D048](../decisions.md)); the CB 300M result came on the evening of 2026-12-27 ([D053](../decisions.md)).
- Pipeline: [data.md](../data.md); `distill.py` bit-exact resume (journal 2026-12-23).
- "Under two weeks": the plan was frozen 2026-12-20.

## 8. Github Profile (optional, website)

```text
https://github.com/NikolaasBender
```
<<NICK: confirm this is the profile to show.>> It returned HTTP 200 on 2026-12-29.

## 9. Google Scholar Profile (optional, website)

<<NICK: URL, or leave blank>>

## 10. Social Media Profile (optional, website)

<<NICK: URL, or leave blank>>

## 11. Partnerships and Support (optional, **short text**)

Form prompt: "Did you or your team collaborate with other organizations in the past?"

```text
No. Independent, self-funded, no institutional affiliation. A Templar Community Grant application for this project is pending.
```
*Count: 16 words, 126 characters.* Only keep the second sentence if the Templar application is actually submitted. <<NICK: add any past organizational collaborations.>>

## 12. Roadmap (required, long text)

Form prompt: "What measurable milestones do you see as important to guide your idea forward and ensure the project stays on track?"

```text
Compute sizing (the 450 H100-hours, a ceiling): our RTX 3090 runs the repaired recipe at about 5,200 tokens/s, so 1B tokens takes about 53 hours. Assuming, unmeasured, that one H100 is 2-4x faster gives 13-27 H100-hours per 1B tokens. The plan below uses 16.0B tokens = 214-427 H100-hours.

M0 (now, our own 3090, no credits): finish the objective sweep and a 1B-token curve of the repaired recipe with decayed points at 500M and 1B. Milestone: the 500M-to-1B step in fast SAFIM and teacher-forced accuracy, which sizes everything below.
M1 (week 1, about 2 H100-hours): measure H100 throughput; reproduce the first 50M tokens of our 300M run (FIM loss 2.44 at 50M) within noise. Resize the plan to the measured rate.
M2 (weeks 1-6, 12.2B tokens): one warmup-stable-decay run to 10B tokens with cooldown branches at 2B, 3B and 6B, each scored on SAFIM, own-repo FIM and abstention. Milestone: the scaling curve; a stop rule, written before launch, ends the run early if the 3B branch is not better than the 1B point.
M3 (weeks 2-8, 3.8B tokens): a second seed to 3B (3.0B) and about 4 objective arms plus repeat seeds as 50M-token branches off the curve at 3B and 6B (0.8B). Milestone: the curve's seed spread, and whether any objective beats forward KL at scale.
M4 (weeks 8-14, no GPU): full evaluation of the best checkpoint on the laptop (SAFIM, own-repo, abstention, editor latency) against Q4_K_M (full SAFIM bar 39.5), then release and write-up.
Kill criterion: if M0 shows no gain from 500M to 1B, or M2's stop rule fires, the remaining scale-up does not run; we publish the curve and leave the remaining credits unspent.
```
*Count: 277 words, 1629 characters.*

Milestone sources:
- **M0** is D054's 3090-only plan: E23, then E24 (CB from the 250M mark to 1B, decayed at 500M and 1B; no experiment page yet). [INFERENCE] About 45 h after E23.
- **M1's reference:** E20 confirmation 50M val, FIM CE 2.442 (stable phase). The 50M arm's 1.998 was a separate cosine run, whose export was lost (D051).
- **M2's stop rule:** a proposal in this draft; it has to be pre-registered on its experiment page before launch.
- **M3's arms:** E23's candidates, or its winners if E23 has reported by then.
- **M4's bar:** 39.53 ([D054](../decisions.md)).

## 13. Publishing Plan (required, long text)

Form prompt: "How do you plan to share your research outputs (e.g., paper, open-source projects)?"

```text
- Paper (arXiv, then a workshop or conference submission) built from the claims ledger, reporting supported and refuted claims alike.
- Open source under Apache-2.0: the BitDistill trainer (as a separate repository), the llama.cpp changes (Qwen2 with SubLN and ternary weights, the int8 ternary kernel) offered upstream, the eval harnesses and the FIM data pipeline. The data shards themselves are not redistributed (The Stack's terms); the pipeline rebuilds them.
- Checkpoints and GGUF files on Hugging Face, including intermediate scaling-curve points.
- The full lab notebook, raw eval logs and decisions stay public in https://github.com/NikolaasBender/tercel as the work happens.
- A blog post with the scaling curves, the recipe-repair story and the latency comparison.
```
*Count: 114 words, 776 characters.*

Sources: the open-source outputs table in [plan.md](../plan.md#open-source-outputs) (trainer repo "creance", upstream PRs); The Stack terms in [data.md](../data.md). The `creance` repo didn't exist on 2026-12-26 (HTTP 404), so the draft says "as a separate repository" without naming it. **Hugging Face checkpoint release is not in plan.md.** It's a proposal in this draft. <<NICK: confirm or drop.>>

## 14. Are you willing to co-write a blog about your work for Lambda's research page? (required, yes/no)

```text
Yes
```
<<NICK: confirm.>> "Yes" matches the program's "select research to be featured on our website" and costs little.

## Checklist for Nick

1. Fill the <<NICK: ...>> fields: name, email, optional phone and company, Scholar and social URLs, a personal background line, the "solo" / AI-assistant wording, past collaborations, and the blog and Hugging Face decisions.
2. **Coordinate with Templar.** Both drafts ask for the same 450 H100-hours and each discloses the other application. Decide whether to send both. If both award, split the work (for example Templar for M2, the 10B curve, and Lambda for M3) and tell each program. Don't let both fund the same runs.
3. **Add the E24 points before submitting** (expected around 2027-01-02, an estimate). Put the measured 500M/1B fast SAFIM in Research Problem, Challenges and Roadmap M0, and resize the number in field 6 if the curve flattens. Add E23's verdict if it's in.
4. Lambda credits run on Lambda instances only. Before starting, check that 1× H100 instances are available in a region, and that the trainer's environment (CUDA and PyTorch versions) runs there. Neither has been tested.
5. Submit via the Typeform. No deadline is published.
