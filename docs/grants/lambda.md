# Lambda Research Grant: draft application (tercel)

Draft for Nick to review and submit himself. Nothing has been submitted and no account was created.

- **Program page:** <https://lambda.com/research> (read 2026-12-26): "qualifying researchers up to $5,000 in cloud credits to develop and showcase their work using Lambda's Instances, with select research to be featured on our website." The form's welcome screen says: "Apply to be considered for up to $5,000 in credits for Lambda's On-Demand Cloud Platform." Eligibility criteria and turnaround are not published.
- **Form:** Typeform <https://form.typeform.com/to/Wn8YWMIj> ("Lambda Research Grant Application Form").
- **Form fields verified** on 2026-12-26 from the form definition embedded in the live Typeform page: titles, descriptions, field types, required flags, order. *compute-credits.md* (2026-12-24) said the questions weren't readable; they are now. **No field has a length limit** (empty `validations` apart from `required`), so the word counts below are for guidance only. Typeform's own default caps on short-text fields weren't checked; the one short-text answer is kept under 255 characters to be safe.
- **No fields are marked [UNVERIFIED FORM FIELD].** Not verified: the eligibility rules and how answers are scored.
- **Answers are plain text.** Paste the contents of each `text` block.
- Lambda's 1× H100 on-demand prices, from [lambda.com/pricing](https://lambda.com/pricing) on 2026-12-26: **$3.79/h PCIe, $4.89/h SXM**. The 400 H100-hours asked for cost $1,516–1,956 there, well under the $5,000 cap.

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
- Small-scale result, the 1B-token distillation run and why it stopped at 600M: https://github.com/NikolaasBender/tercel/blob/main/docs/experiments/E10-distill-full.md
- Results log: https://github.com/NikolaasBender/tercel/blob/main/docs/results-log.md
```
*Count: 86 words, 952 characters.*

## 3. Research Problem (required, long text)

Form prompt: "What problem does your research address, why is it important, and what success looks like?"

```text
Code autocomplete in the editor runs on every keystroke pause, so it has to be fast, and for many developers it has to be local: private code, no server, an ordinary laptop. Today the standard local option is a small coder model quantized to 4 bits (for example Qwen2.5-Coder-0.5B at Q4_K_M in llama.cpp). Ternary (1.58-bit) weights promise a smaller file and much cheaper matrix multiplies on CPUs, but we have found no published ternary model that keeps fill-in-the-middle (FIM) quality at this size.

tercel distills Qwen2.5-Coder-0.5B into a ternary student with the BitDistill recipe (SubLN, logit distillation and attention-relation distillation, from a FIM-fine-tuned teacher). The research question is how many distillation tokens, and which recipe changes, a ternary 0.5B student needs to recover its teacher's FIM quality.

Success, as pre-registered: on a laptop CPU (Intel i7-1185G7), the ternary student matches or beats stock Qwen2.5-Coder-0.5B at Q4_K_M on SAFIM pass@1, exact match on a held-out own-repository FIM set and the unwanted-suggestion rate, at equal or lower median time-to-suggestion in llama.vscode. The deployment half already holds: our ternary kernel processes prompts 2.8-3.0x faster than Q4_K_M, and the file is 250 MB against 398 MB. The quality half is the open problem: after 600M tokens the student scores 4.4 on fast SAFIM infill against the teacher's 42.9. A well-measured negative answer (the token budget at which ternary 0.5B stops being worth it) is also a useful outcome.
```
*Count: 234 words, 1517 characters.*

Sources: success criteria from [plan.md](../plan.md) (frozen 2026-12-20); kernel [E17](../experiments/E17-ternary-pp-kernels.md); sizes [C05](../../paper/claims.md#c05); 600M point [D048](../decisions.md#d048-e10-stopped-at-600m-by-the-pre-registered-rule-gate-1-fails-on-this-recipe-main-resumed-to-1b-to-measure-the-curve-only) (fast SAFIM avg(b,c,a) 4.40 vs teacher-v1 42.92).

## 4. Relevance and Novelty (required, long text)

Form prompt: "What are the key related works and trends in this field, and how does your approach offer something new?"

```text
Related work and trends:
- BitNet b1.58 (https://arxiv.org/abs/2402.17764) and BitNet b1.58 2B4T (https://arxiv.org/abs/2504.12285) show ternary LLMs trained from scratch on up to 4T tokens.
- ParetoQ (https://arxiv.org/abs/2502.02631) finds that 1.58-bit quantization-aware training of a pre-trained model saturates around 30B tokens for general quality (MobileLLM-125M setting); Spectra/TriLM (https://arxiv.org/abs/2407.12327, 99M-3.9B parameters, 300B tokens) finds ternary models beat float ones per bit only above about 1B parameters.
- BitDistill (https://arxiv.org/abs/2510.13998) uses SubLN, a 10B-token continued-pretraining stage and distillation to match full-precision fine-tuning on classification (Qwen2.5-0.5B on MNLI: 79.98 vs 79.91) and also reports summarisation. It reports no token-scaling curve, and we found no public training code (the linked code folder returned 404 when we checked on 2026-12-26).
- SAFIM (https://arxiv.org/abs/2403.04814) is the syntax-aware FIM benchmark we use.

What is new here:
1. BitDistill applied to code FIM, a generation task scored by execution and exact match, with an open trainer.
2. A token-scaling curve for task-specific ternary distillation from a single warmup-stable-decay run with cooldown branches, plus pre-registered stop rules.
3. An end-to-end deployment path: a llama.cpp fork for Qwen2 with SubLN and ternary weights, a mixed TQ2_0/Q2_0 storage scheme (TQ2_0 cannot store 896-wide rows) and an int8 VNNI ternary GEMM that is 2.8-3.0x faster than Q4_K_M on prompts.
4. Measurement findings we have not seen published: a parity noise floor for ternary models with int8 activations (PyTorch fp32 vs fp64 disagree, and the floor changes with training), and abstention behaviour of FIM models measured against the editor's stop rule.
```
*Count: 247 words, 1801 characters.*

Sources: all six arXiv links returned the expected titles on 2026-12-26. The ParetoQ "≈30B tokens for 1.58-bit" and Spectra settings come from [forgetting-and-ternary.md](../literature/forgetting-and-ternary.md) (B4, B5). The BitDistill pipeline and MNLI numbers come from the same file (B3) and [ad-layer.md](../literature/ad-layer.md) (§7). **BitDistill code:** `docs/literature/ad-layer.md` links `github.com/microsoft/BitNet/tree/main/bitdistill`. On 2026-12-26 that URL returned HTTP 404, and the repository root (GitHub API) has no `bitdistill` folder, so the draft says "we found no public training code" and gives the check date. Novelty points 3–4: [C13](../../paper/claims.md#c13), [C14](../../paper/claims.md#c14), [C18](../../paper/claims.md#c18), [C20](../../paper/claims.md#c20). "Not seen published" for C14 rests on the literature review ([literature.md](../literature.md), "No paper studies fp32-vs-fp64 parity of a QAT model"), so it's [INFERENCE] from a non-exhaustive search.

## 5. Challenges (required, long text)

Form prompt: "What are the main challenges, technical and non-technical, you foresee?"

```text
Technical:
- The recovery gap. Our pre-registered 1B-token run stopped at 600M tokens: FIM validation loss 2.49 nats against the teacher's 0.78; fast SAFIM infill 4.4 against 42.9; own-repo exact match 2.9% against 31.3%. A two-point fit predicts a 1.2-nat gap even at 10B tokens, so more tokens on the same recipe are not enough. The compute goes first to recipe sweeps; only a recipe that beats our measured curve gets scaled.
- Failure modes: the student falls into repetition loops and stays silent too often (30% empty outputs on own-repo items). Candidate fixes from the literature (on-policy distillation, loss and temperature changes, warm-up) have to be tested one at a time.
- Interactions with the serving stack: llama.cpp's infill sampler stops when the end-of-generation probability is above about 1%, so small calibration shifts change suggestion rates; and batched serving is not deterministic, so all quality evals run on single-slot servers.
- Data: 1B tokens of FIM data exist; 3-10B more must be built with the same pipeline from The Stack (dedup), which is CPU work on our side.
- The H100 speedup over our RTX 3090 is assumed (2-4x), not measured; we will measure it first and resize the plan.

Non-technical:
- One person, one consumer GPU (about 40 hours per 1B tokens), so each scale-up run takes days to weeks locally and seeds are rarely repeated. Credits remove that bottleneck.
- Keeping claims honest as results come in; we handle this with a pre-registered plan, a claims ledger and a decisions log in the repository.
```
*Count: 257 words, 1547 characters.*

Sources: own-repo 600M EM 2.88% (strict), suppression and raw-empty 30.25%, from `runs/e10-tv1/evals/ownrepo-600M.log`; teacher 31.25% (E05). The sampler rule is from D047. Batched non-determinism is [C16](../../paper/claims.md#c16). The "1.2-nat gap at 10B" is the two-point extrapolation explained in [templar.md](templar.md): [INFERENCE]; update it with the 1B point.

## 6. GPU Compute Needs (required, **number field**)

Form prompt: "How much GPU compute are you applying for (at the scale of 100, 1,000, or 10,000 H100 hours), and how will it support your research goals?"

```text
400
```

The field type is `number`, so it takes only a number of H100-hours, with no room for the "how will it support" part. That justification is the first paragraph of **Roadmap** (field 12). Sizing: measured RTX 3090 rate about 7,000 tok/s (≈ 40 h per 1B tokens); **assumed** H100 speedup 2–4× → 10–20 H100-h per 1B tokens; 19.5B tokens planned → 195–390 H100-hours. The token breakdown is under "What support do you need?" in [templar.md](templar.md). At Lambda's on-demand prices that is $1,516 (PCIe) to $1,956 (SXM), inside the $5,000 cap. A larger number (up to about 1,000 h ≈ $4,890 on SXM) would only be justified by adding the 1.5B-teacher ablation and more seeds, which this draft does not budget.

## 7. Notable Achievements (required, long text)

Form prompt: "Briefly describe something impressive you or your team has published or built."

```text
<<NICK: one or two sentences of personal background (role, prior work), if wanted.>>
In tercel, built <<NICK: confirm 'solo'; consider saying that AI coding assistants were used>> in about a week on one RTX 3090 and all public:
- An int8 VNNI GEMM for ternary weights in a llama.cpp fork: prompt processing at 1,390 and 1,309 tokens/s in two runs against 471 and 460 for Qwen2.5-Coder-0.5B Q4_K_M (pp512, Intel i7-1185G7, 4 threads), bit-identical to the reference path on 200/200 prompts.
- A FIM teacher that beats stock Qwen2.5-Coder-0.5B on full SAFIM infill: 42.64 vs 40.69 (+1.95, 95% CI +0.95 to +2.95, 17,720 paired items), and cuts unwanted suggestions on complete code from 28.0% to 0.38%.
- A full, reproducible pipeline: hash-verified FIM data from The Stack, a BitDistill trainer with bit-exact resume, direct ternary export, and eval harnesses for SAFIM, own-repo FIM, abstention and editor latency.
- Open science practice: a frozen pre-registration, a claims ledger and a daily lab notebook, which record the failed run as plainly as the successes.
```
*Count: 171 words, 1064 characters.* (including the <<NICK>> placeholders)

Sources: [E17](../experiments/E17-ternary-pp-kernels.md) / [C18](../../paper/claims.md#c18) (the AVX-512 laptop end-to-end logits check is still pending; bit-identity was shown on AVX2, so "bit-identical … on 200/200 prompts" is accurate as stated); [C08](../../paper/claims.md#c08); [C20](../../paper/claims.md#c20); [data.md](../data.md); `distill.py` bit-exact resume (journal 2026-12-23). "About a week": the plan was frozen 2026-12-20.

## 8. Github Profile (optional, website)

```text
https://github.com/NikolaasBender
```
<<NICK: confirm this is the profile to show.>> It returned HTTP 200 on 2026-12-26.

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
Compute sizing (the 400 H100-hours): our RTX 3090 distills at about 7,000 tokens/s, so 1B tokens takes about 40 hours. Assuming, unmeasured, that one H100 is 2-4x faster gives 10-20 H100-hours per 1B tokens. The plan below uses 19.5B tokens = 195-390 H100-hours; 400 covers the pessimistic case.

M0 (week 1, about 2 H100-hours): measure H100 throughput on our trainer; reproduce our 50M-token baseline (FIM loss 4.54) within noise. Resize everything below to the measured rate.
M1 (weeks 1-4, 1.3B tokens): about 20 recipe arms at 50M tokens each, plus repeat seeds for the top 3. Milestone: at least one arm beats the baseline's FIM loss by a pre-set margin, or we report that none did.
M2 (weeks 4-6, 3.0B tokens): the top 6 arms at 300M tokens, decayed, with SAFIM, own-repo and abstention evals and 2 extra seeds for the top 2. Milestone: a winner that beats our measured 300M point (FIM loss 2.64, fast SAFIM 2.7).
M3 (weeks 6-10, 15.2B tokens, only if M2 has a winner): one warmup-stable-decay run to 10B tokens with cooldown branches at 1B, 3B and 6B (12B tokens) and a 3B run of the runner-up. Milestone: a token-scaling curve for each, with a stop rule written down before launch.
M4 (weeks 10-14, no GPU): full evaluation of the best checkpoint on the laptop (SAFIM, own-repo, abstention, editor latency) against Q4_K_M, then release and write-up.
Kill criterion: if M1 and M2 find nothing that beats the baseline curve, M3 does not run and we publish the negative result and leave the remaining credits unspent.
```
*Count: 260 words, 1523 characters.*

Baselines in the milestones: 50M FIM val CE 4.544 (E07, lr 1e-4); 300M decayed FIM val CE 2.644 and fast SAFIM 2.73 (E10 b250). The M1 "pre-set margin" has to be fixed before M1 runs. Suggestion: reuse D044's 0.1-nat switch bar [INFERENCE: a margin, not a measured noise level].

## 13. Publishing Plan (required, long text)

Form prompt: "How do you plan to share your research outputs (e.g., paper, open-source projects)?"

```text
- Paper (arXiv, then a workshop or conference submission) built from the claims ledger, reporting supported and refuted claims alike.
- Open source under Apache-2.0: the BitDistill trainer (as a separate repository), the llama.cpp changes (Qwen2 with SubLN and ternary weights, the int8 ternary kernel) offered upstream, the eval harnesses and the FIM data pipeline. The data shards themselves are not redistributed (The Stack's terms); the pipeline rebuilds them.
- Checkpoints and GGUF files on Hugging Face, including intermediate scaling-curve points.
- The full lab notebook, raw eval logs and decisions stay public in https://github.com/NikolaasBender/tercel as the work happens.
- A blog post with the scaling curves and the latency comparison.
```
*Count: 111 words, 751 characters.*

Sources: the open-source outputs table in [plan.md](../plan.md#open-source-outputs) (trainer repo "creance", upstream PRs); The Stack terms in [data.md](../data.md). The `creance` repo doesn't exist yet (HTTP 404 on 2026-12-26), so the draft says "as a separate repository" without naming it. **Hugging Face checkpoint release is not in plan.md.** It's a proposal in this draft. <<NICK: confirm or drop.>>

## 14. Are you willing to co-write a blog about your work for Lambda's research page? (required, yes/no)

```text
Yes
```
<<NICK: confirm.>> "Yes" matches the program's "select research to be featured on our website" and costs little.

## Checklist for Nick

1. Fill the <<NICK: ...>> fields: name, email, optional phone and company, Scholar and social URLs, a personal background line, the "solo" / AI-assistant wording, past collaborations, and the blog and Hugging Face decisions.
2. **Coordinate with Templar.** Both drafts ask for the same 400 H100-hours and each discloses the other application. Decide whether to send both. If both award, split the work (for example Lambda for the M1–M2 sweeps, Templar for M3) and tell each program. Don't let both fund the same runs.
3. **Update the numbers with the E10 1B point** if it's measured before submission. Change "a two-point fit predicts a 1.2-nat gap at 10B" in Challenges, and the milestone baselines if needed.
4. Lambda credits run on Lambda instances only. Before starting, check that 1× H100 instances are available in a region, and that the trainer's environment (CUDA and PyTorch versions) runs there. Neither has been tested.
5. Submit via the Typeform. No deadline is published.
