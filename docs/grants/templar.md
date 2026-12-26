# Templar Community Grant: draft application (tercel)

Draft for Nick to review and submit himself. Nothing has been submitted and no account was created.

- **Program page:** <https://www.tplr.ai/grants> (read 2026-12-26). Up to $20,000 in Templar Compute credits ("H100 and A100 rentals and serverless endpoints, billed by the minute"), early access to Templar Training, team support for closely aligned projects.
- **Form:** <https://www.tplr.ai/grants/apply>. Submitting emails the application to grants@tplr.ai. Rolling review **until 2027-01-15**.
- **Form fields verified** on 2026-12-26 from the live form's server-rendered HTML and its JavaScript bundle: labels, order, required flags, character limits (`maxLength`), select options. The browser enforces a 300-word limit on the description ("Please keep the description to 300 words or fewer."). The bundle also has a `description_too_long` message for a server rejection, so the server probably checks it too [INFERENCE]. Words are counted as `value.trim().split(/\s+/).length`, i.e. whitespace-separated tokens; the counts below use the same rule.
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
Question: how many distillation tokens, and which recipe, does a ternary (1.58-bit) 0.5B code model need to recover fill-in-the-middle (FIM) quality from its full-precision teacher, and can it then beat the 4-bit model it would replace on a laptop CPU?

tercel distills Qwen2.5-Coder-0.5B into a BitNet b1.58 student with the BitDistill recipe (SubLN, logit and attention-relation distillation) on one RTX 3090. Deployment already works: our int8 VNNI ternary kernel for llama.cpp processes prompts 2.8-3.0x faster than the stock model at Q4_K_M on a 4-thread laptop CPU, bit-identical to the reference path in our tests, in a 250 MB file (Q4_K_M: 398 MB).

Quality does not, yet. Our 1B-token run hit its pre-registered stop rule at 600M tokens: FIM loss 2.49 nats against the teacher's 0.78, fast SAFIM infill 4.4 against 42.9. Distillation beats plain cross-entropy per token in our ablations, so tokens are a limit, but a two-point fit of our curve still predicts a 1.2-nat gap at 10B tokens. Scale alone will not close it on this recipe.

Approach: (1) 50M-300M-token sweeps of recipe changes taken from the literature (loss design, on-policy distillation, anti-repetition, warm-up, data mix), each judged against our measured baseline curve; (2) scale only a winner, with one warmup-stable-decay run to 10B tokens and cooldown branches at 1B/3B/6B, so a single run yields the token-scaling curve; (3) evaluate every point on SAFIM, own-repo FIM, abstention and laptop latency. Stop rules are written down before each run.

Sharing: the project is already open (Apache-2.0 code, daily lab notebook, pre-registered claims ledger). We will release the trainer, curves, checkpoints and a paper, including a clean negative result if a ternary 0.5B cannot recover.

Fit (General research): LLM training on a single GPU and inference on an ordinary laptop, giving private code completion with no server.
```
*Count: 297 words, 1902 characters.* **Close to the 300-word cap**: any added text needs an equal cut.

Sources for each number: the kernel is [E17](../experiments/E17-ternary-pp-kernels.md) (pp512 1,390 / 1,309 vs 471 / 460 tok/s, i7-1185G7, 4 threads, bit-identical to the per-row path on 200/200 prompts on AVX2; the laptop AVX-512 end-to-end logits check is still pending, hence "in our tests"). File sizes: [C05](../../paper/claims.md#c05). The stop: [D048](../decisions.md#d048-e10-stopped-at-600m-by-the-pre-registered-rule-gate-1-fails-on-this-recipe-main-resumed-to-1b-to-measure-the-curve-only) and `runs/e10-tv1/evals/stop-600M.json` (decayed FIM val CE 2.491 vs teacher 0.778; fast SAFIM avg(b,c,a) 4.40 vs teacher 42.92). CE-only vs distillation: [D042](../decisions.md) (FIM val CE 5.217 vs 4.544 at 50M). The "1.2-nat gap at 10B" is my extrapolation, not a recorded result: the stop rule's own fit `gap(D) = a·D^-α` through the 300M and 600M points (α = 0.123) gives 1.61 at 1B, 1.41 at 3B and 1.21 at 10B, and reaching a 0.5-nat gap would take about 13T tokens. That's two points, so treat it as [INFERENCE]. Update it with the 1B point before submitting (see the checklist).

### What support do you need? (required, 3,000 characters; hint: "Include estimated compute needs and timing. It's fine if you're still working this out.")

```text
Compute: about 400 H100-hours of single-GPU jobs (a 0.5B student plus its online teacher fits in 14-16 GB), so roughly $2,000 in credits if an H100-hour costs about $5. Single A100 80GB instances would also work at more hours.

How we sized it (measured on our side): our RTX 3090 distills at about 7,000 tokens/s, so 1B tokens takes about 40 hours. Assumed, not measured: one H100 is 2-4x faster than the 3090, i.e. 10-20 H100-hours per 1B tokens. We will measure the real rate in the first hour and resize the plan to it.

- Recipe sweeps: about 20 arms x 50M tokens plus repeat seeds for the top 3 (1.3B tokens), then about 6 arms x 300M tokens plus 2 extra seeds for the top 2 (3.0B). Total 4.3B tokens = 43-86 H100-hours.
- Scale-up, only if a sweep arm beats our baseline curve: one warmup-stable-decay run to 10B tokens with cooldown branches at 1B, 3B and 6B (12.0B tokens), plus a 3B run of the runner-up (3.2B). Total 15.2B tokens = 152-304 H100-hours.
- All together 19.5B tokens = 195-390 H100-hours. 400 hours covers the pessimistic 2x case; at 4x it leaves room for reruns.

Evaluation (SAFIM, own-repo FIM, abstention, latency) runs on our own workstation and laptop CPU, not on credits. Training data: 1B tokens of FIM data are built; more comes from the same pipeline over The Stack (dedup), which is already downloaded.

Timing: start within a week of the award. Sweeps in late January-February 2027, scale-up in February-March, write-up, release and paper by the end of April 2027.

Also welcome: advice from your team on low-precision training and early access to Templar Training if it supports this kind of single-node QAT run.
```
*Count: 288 words, 1649 characters.*

Sizing arithmetic: measured 3090 rate 6.9–7.0k tok/s in E10 ([journal 2026-12-22](../journal/2026-12-22.md), "6.98k tok/s" on the 1B resume), so 1B tokens ≈ 40.0 h. **The H100 speedup (2–4×) is an assumption**; [compute-credits.md](../compute-credits.md#cost-if-paid) used 3–4×, and this draft widens it to 2× for the worst case. Token plan: 20 × 50M + 3 × 2 × 50M = 1.3B; 6 × 300M + 2 × 2 × 300M = 3.0B; 10B + 20% cooldown branches at 1B/3B/6B (0.2 + 0.6 + 1.2 = 2.0B) = 12.0B; 3B + a 1B branch (0.2B) = 3.2B. Total 19.5B tokens × 40 h/B ÷ (2 to 4) = 195–390 H100-hours. **The dollar figure assumes about $5 per H100-hour.** Templar's rate isn't public. Single-H100 on-demand rates checked on [Lambda's pricing page](https://lambda.com/pricing) on 2026-12-26 were $3.79 (PCIe) and $4.89 (SXM). If Templar's rate is higher, scale the dollar ask and keep the 400 hours.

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
Decisions log, including the 600M stop (D048): https://github.com/NikolaasBender/tercel/blob/main/docs/decisions.md
The 1B-token run and its stop rule (E10): https://github.com/NikolaasBender/tercel/blob/main/docs/experiments/E10-distill-full.md
Ternary int8 VNNI kernel benchmark (E17): https://github.com/NikolaasBender/tercel/blob/main/docs/experiments/E17-ternary-pp-kernels.md
Results log: https://github.com/NikolaasBender/tercel/blob/main/docs/results-log.md
Method we build on (BitDistill): https://arxiv.org/abs/2510.13998
```
*Count: 52 words, 860 characters.* Every link returned HTTP 200 on 2026-12-26, per-file links included (`main` was pushed at `f6f3896`). <<NICK: add Google Scholar or a personal site if any.>>

### Supporting PDF (optional, PDF up to 3 MB; hint: "Plots, derivations, or a longer write-up")

Not drafted. Suggested contents if Nick wants one: (1) the E10 FIM val-CE curve (stable 100M–500M, decayed 300M/600M, then the 1B point once measured) with the teacher line at 0.778; (2) the E17 pp512 table; (3) the sizing table above. <<NICK: optional>>

### Anything else? (optional, 3,000 characters)

```text
Other measured results from the project so far, all in the repository:
- Teacher: a 50M-token FIM fine-tune of Qwen2.5-Coder-0.5B scores 42.64 on full SAFIM infill against 40.69 for the stock model (+1.95, 95% CI +0.95 to +2.95, 17,720 paired items). Longer fine-tuning (500M tokens) forgets and loses that gain.
- Abstention: the fine-tune cuts unwanted suggestions on complete code from 28.0% to 0.38%, with a measured cost: it also waits at just-finished line ends. The distilled student copies this behaviour already at 300M tokens.
- Export parity: on an early checkpoint, llama.cpp's ternary path matched the PyTorch model to a mean KL of 0.0027 over 50 prompts, 1.78x PyTorch's own fp32-vs-fp64 disagreement. On the 300M and 600M checkpoints the KL stays near 0.003 but the ratio rises to 2.5x and 3.4x (20-prompt screens), because the fp32-vs-fp64 floor shrinks with training.
- Several engineering findings for anyone doing this: llama.cpp's TQ2_0 cannot store Qwen2.5-0.5B's 896-wide rows; a bf16 cast at export silently reverts small ternary updates; llama-server's batched mode is not deterministic under greedy decoding.

Everything is pre-registered and recorded as it happens, including the failed run. A negative answer (ternary 0.5B cannot recover FIM quality within about 10B tokens) would be published the same way.
```
*Count: 206 words, 1334 characters.*

Sources: teacher [D040](../decisions.md) / [C08](../../paper/claims.md#c08) and [C19](../../paper/claims.md#c19); abstention [C20](../../paper/claims.md#c20) (unwanted 0.38% is abstain-v2, editor mode, from the [results log](../results-log.md); the line-end cost is E18); the student's abstain copy is the E18 probes at 300M/600M (C-set unwanted 0.0 vs 0.3). Parity: [C06](../../paper/claims.md#c06), Gate 0 confirmation on 50 prompts (0.00268 = 1.78×); E10 screens 2.53× (300M) and **3.38× (600M, over D035's 3× bound)** from the journal. The draft states the 600M ratio because the task brief's "within 2.5×" no longer holds there. Engineering findings: [C13](../../paper/claims.md#c13), [C12](../../paper/claims.md#c12), [C16](../../paper/claims.md#c16).

## Checklist for Nick

1. Fill the <<NICK: ...>> fields: name, email, country, affiliation wording, X handle, other project members.
2. **Decide the order with Lambda.** If both are submitted, keep the pending-application sentence in "Existing funding" and tell the program that answers second if the first awards. Suggested split if both award: Templar funds M3 (the scale-up), Lambda the sweeps. A second award should go to extra seeds or a 1.5B-teacher ablation rather than repeat work (that ablation's throughput is unmeasured).
3. **Update the numbers with the E10 1B point** if it lands before submission (the main run resumed at 09:15 on 12-26 at 6.98k tok/s from 539M; [INFERENCE] about 18 h to 1B, plus evals). Replace the two-point "1.2-nat gap at 10B" with the three-point fit, and keep the description ≤ 300 words.
4. Check the dollar ask against Templar's real H100 rate, if visible after sign-in. The draft assumes about $5/H100-hour.
5. If any linked file moves or is renamed before submission, re-check the links.
6. Optional: attach the PDF (≤ 3 MB).
7. Submit before **2027-01-15** (rolling review, so earlier is better). The confirmation screen says "Your application is on its way to grants@tplr.ai."
