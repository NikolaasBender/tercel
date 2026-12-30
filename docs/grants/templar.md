# Templar Community Grant: draft application (tercel)

**On hold (2026-12-30, [D056](../decisions.md)).** The project is wound down and nothing has been submitted; submitting is Nick's call. The numbers below are as of 2026-12-29, and the E24 curve the ask depends on stopped at 450M stable tokens. Draft for Nick to review and submit himself; no account was created. Updated 2026-12-29 with the recipe repair (E20, D049–D054); first drafted 2026-12-26.

- **Program page:** <https://www.tplr.ai/grants> (read 2026-12-26). Up to $20,000 in Templar Compute credits ("H100 and A100 rentals and serverless endpoints, billed by the minute"), early access to Templar Training, team support for closely aligned projects.
- **Form:** <https://www.tplr.ai/grants/apply>. Submitting emails the application to grants@tplr.ai. Rolling review **until 2027-01-15**.
- **Form fields verified** on 2026-12-26 from the live form's server-rendered HTML and its JavaScript bundle: labels, order, required flags, character limits (`maxLength`), select options. Re-checked on 2026-12-29: same 15 fields, same limits, same deadline. The browser enforces a 300-word limit on the description ("Please keep the description to 300 words or fewer."). The bundle also has a `description_too_long` message for a server rejection, so the server probably checks it too [INFERENCE]. Words are counted as `value.trim().split(/\s+/).length`, i.e. whitespace-separated tokens; the counts below use the same rule.
- **No fields are marked [UNVERIFIED FORM FIELD]:** every field below was read on the live form. Not verified: anything the reviewers see beyond the form, and Templar's own H100/A100 credit rates (credits are $1 each per [docs.tplr.ai](https://docs.tplr.ai/introduction/concepts); per-GPU rates were not found on public pages).
- **Answers are plain text.** Paste the contents of each `text` block. The form doesn't render Markdown.

Program fit, from the program page: "independent researchers, academics, and small teams"; "this exact project is not already funded"; "share your findings openly within a few months"; "A useful negative result counts too". Research area **General research** ("Other topics in LLM training and inference"). The FAQ says to pick it for topics outside the four named areas.

## Step 1: Your details

| Field | Required | Limit | Answer |
|---|---|---|---|
| Full name | yes | 120 chars | <<NICK: full name>> |
| Email address | yes | 254 chars | <<NICK: email>> |
| Institution or affiliation | optional | 200 chars (placeholder: "University, lab, or independent researcher") | `Independent researcher` <<NICK: confirm>> |
| Country or region | yes | 100 chars | <<NICK: country>> |
| Twitter / X handle | optional | 100 chars | <<NICK: handle, or leave blank>> |

(The form also has a hidden `website` input with `tabindex=-1`. It is a spam trap and must stay empty; browsers don't show it.)

## Step 2: Your research

### Project title (required, 200 characters)

```text
tercel: how many tokens does a ternary (1.58-bit) 0.5B code-completion model need to match its teacher on a laptop CPU?
```
*Count: 20 words, 119 characters.*

### Research area (required, select)

Options on the form: Low-bandwidth pre-training · Distributed post-training · Fault tolerance · Tools of freedom · General research.

```text
General research
```

"Tools of freedom" ("Tools for open, private, and censorship-resistant access to AI") also fits the private, local-autocomplete angle, but the work itself is LLM training and inference, which is what General research names. The description's last paragraph gives the fit, as the form's hint asks.

### What would you like to investigate? (required, **max 300 words**, 12,000 characters; hint: "Describe the question, your approach, and what you plan to share openly. For General research, explain how it fits the program. Aim for 200–300 words.")

```text
Question: how does the fill-in-the-middle (FIM) quality of a ternary (1.58-bit) 0.5B code model scale with distillation tokens, and can it beat the 4-bit model it would replace on a laptop CPU?

tercel distills Qwen2.5-Coder-0.5B into a BitNet b1.58 student with BitDistill-style distillation on one RTX 3090. Deployment works: our int8 VNNI ternary kernel for llama.cpp processes prompts 2.8-3.0x faster than the stock model at Q4_K_M on a 4-thread laptop CPU, bit-identical to the reference path in our tests, in a 250 MB file (Q4_K_M: 398 MB).

Quality is open. Our first 1B-token run hit its pre-registered stop rule at 600M tokens (fast SAFIM infill 4.4; teacher 42.8). We traced that to recipe defects: a distillation temperature that left the logit loss nearly inert, only 7% of positions supervised, and a SubLN init that broke the starting model. The repaired recipe, on the same data and schedule, scores 12.3 at 300M tokens (first recipe: 2.7; paired +9.5, 95% CI +7.4 to +11.7). Stock Q4_K_M scores 39.5 on full SAFIM. The recipe now learns; how far tokens carry it is the question.

Approach: (1) before spending credits, measure a 1B-token curve on our own GPU; its decayed 500M and 1B points size the request; (2) one warmup-stable-decay run to 10B tokens with cooldown branches at 2B, 3B and 6B, so one run yields the scaling curve, plus a second seed to 3B; (3) test objective changes (e.g. reverse KL) as short branches off that curve. Every point is scored on SAFIM, own-repo FIM and abstention, with stop rules written before each run.

Sharing: already open (Apache-2.0, daily lab notebook, pre-registered claims). We release the trainer, curves, checkpoints and a paper, including negative results.

Fit (General research): LLM training on one GPU, inference on a laptop: private code completion, no server.
```
*Count: 299 words, 1829 characters.* **At the 300-word cap**: any added text needs an equal cut.

Sources for each number:
- **Kernel:** [E17](../experiments/E17-ternary-pp-kernels.md). pp512 1,390 / 1,309 vs 471 / 460 tok/s, i7-1185G7, 4 threads, bit-identical to the per-row path on 200/200 prompts on AVX2. The laptop AVX-512 end-to-end logits check is still pending, hence "in our tests". File sizes: [C05](../../paper/claims.md#c05).
- **First run's stop:** [D048](../decisions.md) and `runs/e10-tv1/evals/stop-600M.json`: fast SAFIM avg(b,c,a) 4.40 at 600M. "Teacher 42.8" is teacher-v1's fast SAFIM on the CPU fork, 42.82 (`runs/e21/backend-reruns.md`, step 2a). On CUDA it scored 42.92, the number the 12-26 draft used.
- **Diagnosis:** [D049](../decisions.md) and [E20](../experiments/E20-recipe-repair.md). At τ = 5 with no τ² factor, the logit-distillation (LD) gradient was about 1/1,300 of CE's. 7.2% of tokens carried a loss. SubLN at scale 1 raised the FP student's FIM CE to 18.9, against 3.2 with a calibrated scale.
- **Repaired recipe "CB":** [D053](../decisions.md), E20 300M confirmation. Recipe: τ = 1, LD on context positions separately normalised, calibrated SubLN. Fast SAFIM avg(b,c,a) 12.25 vs E10's 2.73 at 300M on the same data and WSD path, paired +9.52 [+7.36, +11.68]. FIM val CE 1.622 vs 2.644; the teacher is at 0.778. Both students were run on the CPU fork.
- **Bar:** stock Q4_K_M **full** SAFIM infill on the CPU fork, 39.53 ([D054](../decisions.md), `runs/e21/backend-reruns.md` step 3). The student's 12.25 is on the **fast** subset (910 items). The bar is the full set; the student's full-SAFIM run comes at E12. The wording "Stock Q4_K_M scores 39.5 on full SAFIM" keeps the two apart.
- **The 1B curve:** E24 (no experiment page yet; defined in [D054](../decisions.md)): recipe CB continued from the confirmation's 250M mark to 1B, with decayed points at 500M and 1B. **On 2026-12-29 it has not started.** E23 has been running since 13:37 that day, and the curve follows. [INFERENCE] About 45 h after E23, i.e. around 2027-01-01 to 01-02 plus evals. That is why the text says "before spending credits, measure", not "we have measured".
- **Removed:** the 12-26 draft's two-point fit ("1.2-nat gap at 10B; scale alone won't close it"). It described the defective recipe. No new extrapolation is given; E24's points replace it.

### What support do you need? (required, 3,000 characters; hint: "Include estimated compute needs and timing. It's fine if you're still working this out.")

```text
Compute: up to about 450 H100-hours of single-GPU jobs (the 0.5B student plus its online teacher fits in 14-16 GB), roughly $2,250 in credits if an H100-hour costs about $5. Single A100 80GB instances also work, at more hours. This is a ceiling: a 1B-token curve we are measuring on our own GPU sizes the final number, and we will ask for less if that curve flattens.

How we sized it. Measured: our RTX 3090 runs the repaired recipe at about 5,200 tokens/s, so 1B tokens takes about 53 hours. Assumed, not measured: one H100 is 2-4x faster, i.e. 13-27 H100-hours per 1B tokens. We will measure the real rate in the first hour and resize the plan to it.

- Scaling curve: one warmup-stable-decay run to 10B tokens with cooldown branches at 2B, 3B and 6B (12.2B tokens).
- Seed check: a second seed of that run to 3B (3.0B).
- Objective arms: about 4 loss variants plus repeat seeds, as 50M-token decay branches off the curve at 3B and 6B (0.8B).
- Total 16.0B tokens = 214-427 H100-hours; 450 covers the pessimistic 2x case.

Before any credit is spent, our 3090 finishes the 1B-token curve (decayed points at 500M and 1B) and a short objective sweep. If 500M to 1B shows no gain in SAFIM or teacher-forced accuracy, the 10B run does not go ahead and the credits stay unspent.

Evaluation (SAFIM, own-repo FIM, abstention, latency) runs on our own workstation and laptop CPU, not on credits. Data: 1B tokens of FIM data are built; the rest comes from the same pipeline over The Stack (dedup), already downloaded.

Timing: start within a week of the award; scaling runs January-March 2027; write-up, release and paper by the end of April 2027.

Also welcome: advice on low-precision training, and early access to Templar Training if it supports single-node QAT runs.
```
*Count: 310 words, 1765 characters.*

Sizing arithmetic:
- **Measured throughput:** recipe CB runs at 5.22–5.24k tok/s on the 3090 (`runs/e20/confirm`, `tok_per_s` in the last val rows; E20 table: "about 5.0–5.3k"). That is slower than E10's 6.9–7.0k, because LD on context positions costs step time. 1B tokens ≈ 53.4 h.
- **The H100 speedup (2–4×) is an assumption:** 13.4–26.7 H100-h per 1B tokens.
- **Token plan:**
  - 10B-token run, plus 20% cooldown branches at 2B, 3B and 6B (0.4 + 0.6 + 1.2 = 2.2B): 12.2B.
  - Second seed to 3B: 3.0B.
  - Objective arms: 4 arms × 2 marks × 50M = 0.4B, plus 2 extra seeds × 2 arms (control and best) × 2 marks × 50M = 0.4B: 0.8B.
  - Total 16.0B tokens × 53.4 h/B ÷ (2 to 4) = 214–427 H100-hours.
- **Why branches off the curve:** D054 tests objective winners on the curve's decayed checkpoints rather than folding them in mid-curve, which would confound the scaling curve. The cloud plan does the same.
- **The dollar figure assumes about $5 per H100-hour.** Templar's rate isn't public. Single-H100 on-demand rates on [Lambda's pricing page](https://lambda.com/pricing), re-checked 2026-12-29, are $3.79 (PCIe) and $4.89 (SXM). If Templar's rate is higher, scale the dollar ask and keep the hours.
- **Data:** a 10B run needs about 9B new FIM tokens. distill-v2 holds 1.02B ([D054](../decisions.md)); [data.md](../data.md) describes the pipeline over the downloaded Stack subsets. [INFERENCE] Whether those subsets yield 9B more tokens after the filters has not been measured.

### Existing funding for this project (required, 300 characters; placeholder: "None, or describe any existing support")

```text
None. Self-funded on one personal RTX 3090; no cloud spend so far. A Lambda Research Grant application (cloud credits) for this project is pending; I will tell you if it is awarded and would use the two awards for separate parts of the plan.
```
*Count: 44 words, 241 characters.*

Only true if the Lambda application goes in first. If Nick skips Lambda, cut the second sentence. The program requires "this exact project is not already funded", so a pending application should be disclosed.

### Other project members (optional, 2,000 characters; placeholder: "Names and affiliations")

```text
<<NICK: "None (solo project)" or the names of collaborators. Decide whether to mention that the engineering is done with AI coding assistants.>>
```

### Relevant links (optional, 3,000 characters; placeholder: "Papers, GitHub, Google Scholar, or your website")

```text
Code and open lab notebook: https://github.com/NikolaasBender/tercel
Project site: https://nikolaasbender.github.io/tercel/
Pre-registered plan: https://github.com/NikolaasBender/tercel/blob/main/docs/plan.md
Claims ledger (hypotheses written before measuring): https://github.com/NikolaasBender/tercel/blob/main/paper/claims.md
Decisions log, including the 600M stop (D048), its diagnosis (D049) and the repaired recipe (D053): https://github.com/NikolaasBender/tercel/blob/main/docs/decisions.md
First 1B-token run and its stop rule (E10): https://github.com/NikolaasBender/tercel/blob/main/docs/experiments/E10-distill-full.md
Recipe repair and 300M confirmation (E20): https://github.com/NikolaasBender/tercel/blob/main/docs/experiments/E20-recipe-repair.md
Validation loss vs task accuracy (E22): https://github.com/NikolaasBender/tercel/blob/main/docs/experiments/E22-ce-task-gap.md
Objective arms (E23): https://github.com/NikolaasBender/tercel/blob/main/docs/experiments/E23-argmax-objective.md
Ternary int8 VNNI kernel benchmark (E17): https://github.com/NikolaasBender/tercel/blob/main/docs/experiments/E17-ternary-pp-kernels.md
Results log: https://github.com/NikolaasBender/tercel/blob/main/docs/results-log.md
Method we build on (BitDistill): https://arxiv.org/abs/2510.13998
```
*Count: 78 words, 1288 characters.* Every link returned HTTP 200 on 2026-12-29, per-file links included (`main` pushed at `ec8fbd9`). <<NICK: add Google Scholar or a personal site if any.>>

### Supporting PDF (optional, PDF up to 3 MB; hint: "Plots, derivations, or a longer write-up")

Not drafted. Suggested contents if Nick wants one:
1. FIM val CE against tokens for E10 (stable 100M–500M, decayed 300M/600M) and recipe CB (50M–300M, then the E24 500M/1B points), with the teacher line at 0.778.
2. Fast SAFIM at the decayed points (E10 2.73 / 4.40; CB 12.25), with the stock Q4_K_M full-SAFIM bar at 39.53.
3. The E17 pp512 table.
4. The sizing table above.

<<NICK: optional>>

### Anything else? (optional, 3,000 characters)

```text
Other measured results from the project so far, all in the repository:
- Teacher: a 50M-token FIM fine-tune of Qwen2.5-Coder-0.5B beats stock Qwen2.5-Coder-0.5B Q4_K_M on full SAFIM infill on the same CPU backend, 42.44 vs 39.53 (+2.90, 95% CI +1.60 to +4.20). Longer fine-tuning (500M tokens) forgets and loses the gain.
- Metric finding: in this regime the students' mean validation loss does not track SAFIM (a 50M-token arm with lower loss than our 600M-token student scored 1.7 on fast SAFIM against its 4.4), while teacher-forced argmax accuracy orders them as SAFIM does. Our sweeps screen on that accuracy and run SAFIM at decision points.
- Abstention: the fine-tune cuts unwanted suggestions on complete code from 28.0% to 0.38%, with a measured cost: it also waits at just-finished line ends. The first-recipe student copied this behaviour by 300M tokens.
- Decoding: repetition penalties, DRY and truncation did not help the first-recipe student; its loops have to be fixed in training.
- Export parity: on an early checkpoint, llama.cpp's ternary path matched the PyTorch model to a mean KL of 0.0027 over 50 prompts, 1.78x PyTorch's own fp32-vs-fp64 disagreement. On later checkpoints the KL stays near 0.003 but the ratio rises to 2.5x and 3.4x (20-prompt screens), because the fp32-vs-fp64 floor shrinks with training.
- Engineering findings for anyone doing this: llama.cpp's TQ2_0 cannot store Qwen2.5-0.5B's 896-wide rows; a bf16 cast at export silently reverts small ternary updates; llama-server's batched mode is not deterministic under greedy decoding, and CPU and CUDA backends differ, so all comparisons run single-slot on one backend.

Everything is pre-registered and recorded as it happens, including the failed run and its diagnosis. A negative answer (ternary 0.5B cannot recover FIM quality within about 10B tokens) would be published the same way.
```
*Count: 294 words, 1879 characters.*

Sources:
- **Teacher:** CPU fork, full SAFIM infill, teacher-v1 42.44 vs stock Q4_K_M 39.53, +2.90 [+1.60, +4.20] ([D054](../decisions.md), `runs/e21/backend-reruns.md` step 4). Forgetting: [C19](../../paper/claims.md#c19).
- **Metric finding:** [D052](../decisions.md) and [E22](../experiments/E22-ce-task-gap.md). SI at 50M had FIM val CE 2.332 and fast SAFIM 1.66, against E10 600M's 2.491 and 4.40 ([D051](../decisions.md)).
- **Abstention:** [C20](../../paper/claims.md#c20). Unwanted 0.38% is abstain-v2 in editor mode, from the [results log](../results-log.md); the line-end cost is E18. The student's copy of this behaviour is from the E18 probes on the E10 student at 300M/600M.
- **Decoding:** [D050](../decisions.md) and [E21](../experiments/E21-decode-checks.md).
- **Parity:** [C06](../../paper/claims.md#c06); the Gate 0 confirmation on 50 prompts gave 0.00268 = 1.78×. The E10 screens gave 2.53× at 300M and 3.38× at 600M (over D035's 3× bound). The repaired recipe's parity floor has not been measured: E20 has only a 5-prompt smoke test, KL 0.0087 with no floor. So the text says "later checkpoints" of the first recipe and makes no parity claim for CB.
- **Engineering findings:** [C13](../../paper/claims.md#c13), [C12](../../paper/claims.md#c12), [C16](../../paper/claims.md#c16). Backend differences: D050.

## Checklist for Nick

1. Fill the <<NICK: ...>> fields: name, email, country, affiliation wording, X handle, other project members.
2. **Decide the order with Lambda.** If both are submitted, keep the pending-application sentence in "Existing funding" and tell the program that answers second if the first awards. Suggested split if both award: Templar funds M2 (the 10B curve), Lambda the seed check and objective arms (M3).
3. **Add the E24 points before submitting** (expected around 2027-01-02, an estimate). Replace "before spending credits, measure a 1B-token curve" with the measured 500M/1B fast-SAFIM numbers. Resize the ask if the curve flattens (the support field promises that), and keep the description at 300 words or fewer. Add E23's verdict if it's in.
4. Check the dollar ask against Templar's real H100 rate, if visible after sign-in. The draft assumes about $5/H100-hour.
5. If any linked file moves or is renamed before submission, re-check the links.
6. Optional: attach the PDF (≤ 3 MB).
7. Submit before **2027-01-15** (rolling review, so earlier is better). The confirmation screen says "Your application is on its way to grants@tplr.ai."
