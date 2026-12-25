# GPU compute credits and grants: candidates for review (checked 2026-12-24)

Every program below was read on its official page on **2026-12-24**. Amounts and rules are quoted from those pages. Anything not stated on a page is marked *not stated*. My own judgment is marked [inference]. Eligibility is judged for Nick as an **individual, unaffiliated, probably US-based researcher with no company**.

Workload assumed throughout: single-GPU PyTorch distillation of a 0.5B model, 14–16 GB peak memory, multi-hour jobs. Next runs are 1–3B tokens each, plus several 50M-token sweeps.

## Summary

| # | Program | What | Eligible as an independent? | Trains on 1× A100/H100? | Rec. |
|---|---|---|---|---|---|
| 1 | [Templar Community Grants](https://www.tplr.ai/grants) | Up to $20,000 compute credits (H100/A100) | **Yes**: "independent researchers, academics, and small teams" | Yes | **Apply by 2027-01-15** |
| 2 | [Lambda Research Grant](https://lambda.com/research) | Up to $5,000 Lambda cloud credits | Probably: "qualifying researchers", criteria not stated | Yes (1× H100 instances) | **Apply** |
| 3 | [fal Research Grants](https://fal.ai/grants) | Free compute; $50k average grant | **Yes**: "anyone…no formal degree required"; must be open source | Not stated (ask) | **Apply** |
| 4 | [Google TPU Research Cloud](https://sites.research.google/trc/about/) | Free Cloud TPU quota, temporary | **Yes**: "anyone can express interest" | TPUs only; needs a JAX or PyTorch/XLA port | **Apply** (low effort) |
| 5 | [Modal Starter plan](https://modal.com/pricing) | $30/month free compute, no application | Yes | Yes (H100, A100 80GB) | **Use now** (sweeps) |
| 6 | [Hugging Face community GPU grant / ZeroGPU](https://huggingface.co/docs/hub/spaces-gpus) | Free GPU for a Space demo | Yes | **No** (demo hosting only) | **Apply** (demo only) |
| 7 | [Prime Intellect RL Residency](https://www.primeintellect.ai/blog/rl-residency-retrospective) | Compute grants + mentorship | Yes (independent residents shown) | Not stated | Maybe |
| 8 | [AMD Developer Cloud](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html) | $100 credit on MI300X, 30-day expiry | Yes: "independent developers and open-source project contributors" | ROCm only, no CUDA kernels | Maybe |
| 9 | [Oracle Research Cloud Starter Award](https://go.oracle.com/LP=134938) | $1,000 OCI credits | Not stated | Not stated | Maybe |
| 10 | [RunPod for Academic Research](https://www.runpod.io/academic-research) | Academic pricing or billing; credits not stated | Solo researchers "case-by-case" | Yes | Maybe |
| 11 | [Lightning AI free plan](https://lightning.ai/pricing) | Free monthly credits | Yes | Free plan caps A100/H100 sessions at 4 h | Maybe (short sweeps) |
| 12 | [EleutherAI community support](https://eleuther.ai/community) | Partnerships: compute, grants, fiscal sponsorship | Aimed at organizations and communities | Not stated | Maybe (collaboration) |
| 13 | [Vast.ai GPUs for EDUs](https://vast.ai/education) | "EDU pricing and credits"; amount not stated | Not stated (EDU framing) | Yes | Maybe (low odds) |
| 14 | [AWS Activate Founders](https://aws.amazon.com/startups/credits/) | $1,000, up to $5,000 | **Needs a startup** (company website or profile) | Yes [inference] | Maybe, if he incorporates |
| 15 | [Microsoft for Startups](https://learn.microsoft.com/en-us/startups/microsoft-for-startups/application) | $200 → $5,000 → up to $150,000 Azure credits | **Needs a for-profit company** | Not stated | Maybe, if he incorporates |
| 16 | [RunPod Startup Program](https://www.runpod.io/startup-program) | $1,000 (Starter) | **Needs a company** (company email, website, LinkedIn) | Yes | Maybe, if he incorporates |
| 17 | [NVIDIA Inception](https://www.nvidia.com/en-us/startups/faq.md) | Partner cloud credits (amount not stated), DLI credits | **Needs an incorporated company** | n/a | Not eligible now |
| 18 | [NAIRR Pilot](https://nairrpilot.org/faq) | Up to 2,000 GPU-hours (Start-Up); 12-month allocations | **No**: needs a US institution and institutional email | Yes | Not eligible |
| 19 | [NSF ACCESS](https://allocations.access-ci.org/allocations-policy) | Explore tier: 400,000 ACCESS Credits | **No**: "self-employed, or otherwise unaffiliated" are ineligible | Yes | Not eligible |
| 20 | [Google Cloud research credits](https://support.google.com/google-cloud-higher-ed/answer/10324705?hl=en) | Credits (PhD students up to $1,000) | **No**: faculty, PhD students or postdocs only | Yes | Not eligible |
| 21 | [AWS Cloud Credit for Research](https://aws.amazon.com/government-education/research-and-technical-computing/cloud-credit-for-research/) | Promotional credit (students up to $5,000) | **No**: faculty, staff or grad students at accredited institutions | Yes | Not eligible |
| 22 | [Azure Research Credits](https://www.microsoft.com/en-us/azure-academic-research/) | Credits; amount not stated | Academic framing; no eligibility or application on the page | Not stated | Not eligible [inference] |
| 23 | [NVIDIA Academic Grant Program](https://www.nvidia.com/en-us/industries/higher-education-research/academic-grant-program/) | Up to 30,000 H100 hours | **No**: full-time faculty only; **not accepting applications** | Yes | Not eligible / closed |
| 24 | [Modal for Academics](https://modal.com/academics) / [Startups](https://modal.com/startups) | Up to $20k (academics); "thousands" (startups) | **No**: academic labs, or VC-backed startups | Yes | Not eligible |
| 25 | [Nebius research grants](https://nebius.com/nebius-research-grants) | Credits sized per proposal | **No**: accredited academic or non-profit researchers | Yes | Not eligible |
| 26 | [Nebius AI Builder Program](https://dev.nebius.com/builders-compute-grants) | Compute grants | Builders "across Europe" | Yes | Not eligible (US) [inference] |
| 27 | [Together AI research credits](https://www.together.ai/research-credits-program-request) / [accelerator](https://www.together.ai/startup-accelerator) | A few hundred $ (invite-only); $15k+ (startups) | Students only (invite-only); startups by funds raised | Fine-tuning and instant clusters | Not eligible |

Closed or paused: Cohere Labs Catalyst Grants, DigitalOcean Startups (formerly Hatch, includes Paperspace), Fireworks for Startups, the CoreWeave Accelerator, and Prime Intellect Fast Compute Grants. See the [last section](#looked-for-but-not-verified-or-closed).

## Program details

### Apply

#### Templar Community Grants: apply first
- **What and how much:** up to **$20,000 in Templar Compute credits**, "H100 and A100 rentals and serverless endpoints, billed by the minute". Also early access to Templar Training and team support for closely aligned projects. Usage and expiry terms come with each award.
- **Eligibility:** "Do I need a university affiliation? No." It is for people who work "independently or in a small group" on a project that "is not already funded". No country restriction is stated. Research areas: low-bandwidth pre-training, distributed post-training, fault tolerance, "tools of freedom", and **"General research: other topics in LLM training and inference"** (tercel fits here).
- **Application:** a short proposal (question, approach, compute needed, team, timing) through a web form that emails grants@tplr.ai. Rolling review **until 2027-01-15**. Awardees are listed publicly. Findings must be shared openly "within a few months"; negative results count.
- **Fit:** yes. Single A100/H100 rentals are named explicitly.
- **Recommendation: apply now.** The deadline is 3 weeks away. $20k covers the whole planned program many times over (see the cost table).

#### Lambda Research Grant
- **What and how much:** "qualifying researchers [can receive] up to **$5,000 in cloud credits** to develop and showcase their work using Lambda's Instances, with select research to be featured on our website."
- **Eligibility:** criteria are not published. The page says only "qualifying researchers", and the Typeform's questions were not readable. Funded examples include academic labs and independent teams (SAEBench, NeoBERT).
- **Application:** a [Typeform](https://form.typeform.com/to/Wn8YWMIj). Turnaround not stated.
- **Fit:** yes. Lambda rents 1× H100 instances (PCIe $3.79/h, SXM $4.89/h).
- **Recommendation: apply.** It is low effort, and $5,000 is about 95–130 1B-token runs at Lambda's 1× H100 PCIe price (estimate).

#### fal Research Grants
- **What and how much:** free compute on fal. The page states "**$50k average grant check**, $2m total grants, 12 companies incubated".
- **Eligibility:** "open to anyone passionate about advancing AI through open source projects… No formal degree is required." No country rule is stated. The project must be open source.
- **Application:** an email to grants@fal.ai with a project description, goals, fit with open-source AI, and GitHub links. Turnaround not stated.
- **Fit:** not stated. fal is a generative-media inference platform. A grantee testimonial (Moondream) mentions training, but the page does not say whether multi-hour single-GPU PyTorch jobs are supported. **Ask in the email.**
- **Recommendation: apply.** Low effort and a potentially large award. Fit is uncertain.

#### Google TPU Research Cloud (TRC)
- **What and how much:** free Cloud TPU quota, granted "on a temporary basis", from "a cluster of more than 1,000 Cloud TPU devices". Other GCP services (driver VMs, GCS) are billed; the FAQ calls these "generally minimal". Duration is not stated.
- **Eligibility:** "Anyone can express interest." Requirements: share results publicly (papers, open source, blogs), give Google feedback, and follow the AI Principles. No affiliation rule.
- **Application:** an expression-of-interest form ([forms.gle/uwWjUewyxZ5okL3W7](https://forms.gle/uwWjUewyxZ5okL3W7)). Invitations go out on a rolling basis "if placement becomes possible", and status updates are not provided.
- **Fit:** TPUs, not GPUs. The PyTorch/CUDA distillation loop would need porting to PyTorch/XLA or JAX. Custom CUDA kernels would not run [inference]. The quota is not usable from Vertex AI.
- **Recommendation: apply.** The form takes minutes. Treat any award as a bonus and only take it up if the porting cost is acceptable.

#### Modal Starter plan (free tier, no application)
- **What and how much:** "$0 + **$30/m compute credits**", up to 10 concurrent GPUs. Rates: H100 $0.001192/s ($4.29/h), A100 80GB $0.000747/s ($2.69/h). Choosing a region multiplies prices by 1.15–1.75×.
- **Eligibility:** anyone who signs up.
- **Fit:** yes for short jobs. $30 is about 7 H100-hours a month, or about 10 50M-token sweeps at the 3–4× assumption (estimate). The pricing page does not cover function time limits for multi-hour jobs; check before relying on it for 1B-token runs.
- **Recommendation: use now** for sweeps.

#### Hugging Face community GPU grants and ZeroGPU (demo only)
- **What and how much:** a community GPU grant pays for upgraded Space hardware. It is requested from the Space's settings, under "sleep time settings". ZeroGPU gives Spaces dynamically allocated half or full NVIDIA RTX Pro 6000 Blackwell GPUs. A free account (verified email, older than 30 days) can host 2 ZeroGPU Spaces. Daily quota: 5 minutes (free account), 40 minutes (PRO).
- **Eligibility:** grants are for "an awesome Space"; ZeroGPU is open to any account in good standing.
- **Fit for training: no.** ZeroGPU is Gradio-only, has a 60 s default per-call duration, and runs on minutes-per-day quotas. The community grant covers hosting for a Space.
- **Recommendation: apply for the tercel demo only.** It does not replace training compute.

### Maybe

#### Prime Intellect RL Residency
- **What:** "compute grants and personal mentorship" to build "evals, training environments, and other research". Amount not stated. "We accept a limited number of residents."
- **Eligibility:** residents include independent researchers. No affiliation or country rule is stated. The 2026 cohort included an int8 tensor-core NVFP4 quantization project benchmarked on an RTX 3090 (HINT4), so kernel and quantization work has been accepted.
- **Application:** a [Typeform](https://form.typeform.com/to/ibQawo5e). Turnaround not stated.
- **Fit:** the program centres on RL environments and evals. One tercel-shaped angle is to package the FIM eval harnesses (SAFIM, Real-FIM, own-repo, abstain) as an open environment [inference].
- **Recommendation: maybe.** Apply if Nick is willing to frame part of the work as an eval or environment.

#### AMD Developer Cloud
- **What:** "$100 complimentary cloud credit" for AMD AI Developer Program members, on MI300X: 1× GPU with 192 GB, or 8×. Credits expire 30 days after deposit and are deposited within 3 business days of approval.
- **Eligibility:** "intended for independent developers and open-source project contributors". Credits are awarded based on use case and a description.
- **Fit:** ROCm, not CUDA. The PyTorch training loop may port, but the CUDA/llama.cpp ternary kernels would not run [inference]. $100 is about one 1B-token run if throughput matched the H100 [inference].
- **Recommendation: maybe.** Small, but easy to get.

#### Oracle for Research: Research Cloud Starter Award
- **What:** "$1,000 worth of credits… with Oracle Cloud Infrastructure (OCI) for small or short-scale computational challenges."
- **Eligibility:** not stated. The form is behind an emailed link. Oracle's research docs address "Researchers, scientists, and university-associated innovators".
- **Fit:** OCI offers GPU shapes; GPU eligibility under the award is not stated.
- **Recommendation: maybe.** Submit the email form and read the actual terms.

#### RunPod for Academic Research
- **What:** lab-level billing and academic pricing. Free credits are not stated.
- **Eligibility:** "We prioritize lab and department-level projects… if you're an educator or student with a clear use case… we evaluate access on a case-by-case basis."
- **Application:** a contact form. Follow-up "within 7–10 business days".
- **Recommendation: maybe.** Low odds as a non-student solo researcher.

#### Lightning AI free plan
- **What:** the Free plan ("Built for students and hobbyists") includes free monthly credits. The academia docs say "every student gets 30 free credits to start (up to 80 GPU hours)". Up to 2 concurrent GPUs, single-GPU Studios.
- **Fit:** the Free plan has an **A100/H100 session limit of 4 hours**. That is enough for 50M-token sweeps but not for a 1B-token run.
- **Recommendation: maybe**, for sweeps.

#### EleutherAI
- **What:** EleutherAI partners "with organizations around the world… [providing] fiscal sponsorship, grants, computing resources, and technical support" (contact@eleuther.ai). It also runs SOAR, a 5-week online research internship.
- **Eligibility:** no open application for compute. Partnerships are aimed at research communities.
- **Recommendation: maybe.** It is a collaboration route (contact, or the Discord), not a grant.

#### Vast.ai
- **GPUs for EDUs:** an "Apply for EDU Pricing and Credits" form. No eligibility or amount is stated, and the framing is universities and labs.
- **Startup Program:** dollar-for-dollar credit matching on verified spend, "for companies that are shipping".
- **Recommendation: maybe (low odds).**

#### Company-gated programs (only if Nick incorporates)
- **AWS Activate Founders:** "Start with $1,000 USD… select participants may qualify for additional credits up to $5,000". Requirements: pre-Series B, founded in the last 10 years, an AWS account on the Paid Tier plan, a company website or profile.
- **Microsoft for Startups:** without an investor code, $200 for 90 days, then $4,800 for 180 days after business verification, then milestones up to $150,000. The company must "develop a software-based product or service that your company owns", be "privately held and for-profit", and not be an educational institution. Review takes "about three business days"; a credit card and personal LinkedIn verification are required.
- **RunPod Startup Program (Starter):** $1,000, for companies that "raised under $1M". Applicants need a company-domain email, website and LinkedIn, and "a real GPU workload". Credits expire after 1 year; existing RunPod customers are ineligible for Starter.
- **NVIDIA Inception:** "employ at least one developer, maintain a working website, be officially incorporated, and be less than 10 years old". Benefits include "free cloud credits" (amount not stated) and DLI credits.
- **Recommendation:** not eligible today. If Nick forms an LLC around tercel, AWS Activate Founders and Microsoft for Startups are the easiest wins. All of these programs frame themselves around products, so a pure research project may be judged a poor fit [inference].

### Not eligible

- **NAIRR Pilot.** Open to "US-based researchers and educators from US-based institutions including academic institutions…, non-profits, federal agencies…, startups and small businesses with federal grants". It requires an institutional email ("@gmail.com… will not be considered").
  - **Start-Up projects:** up to 2,000 GPU-hours on one resource (Bridges-2, Anvil AI, Expanse AI, Vista and others) for 3 months; a decision within 2–3 weeks.
  - **Research projects:** 12 months; submissions by the 15th are decided within three months.
  - **Path to eligibility:** an unpaid or adjunct affiliation with a US university or non-profit, or a co-PI who has one [inference].
- **NSF ACCESS.** "If you're retired, self-employed, or otherwise unaffiliated, even if you are located in the U.S., you are not eligible." It also requires an organizational email matching the stated affiliation.
  - Small businesses "with strong R&D capabilities" or SBIR/STTR grants *may* be eligible.
  - Explore projects get 400,000 ACCESS Credits and are reviewed within two weeks.
- **Google Cloud research credits.** For "faculty, a PhD student or a Postdoctoral researcher at a regionally accredited academic institution or nonprofit research institution". PhD students get up to $1,000. "We do not support for-profit institutions."
- **AWS Cloud Credit for Research.** For full-time faculty or research staff, or graduate/PhD students, at an accredited research institution. Review takes 90–120 days; student awards are capped at $5,000. Covers EC2 on-demand and spot.
- **Azure Research Credits.** The page describes credits to "create a proof of concept, migrate existing research workloads… or build tools". It gives no eligibility, amount or application link, and it is framed for academic research.
- **NVIDIA Academic Grant Program.** "currently not accepting new applications". When open, it requires a "full-time faculty member at an accredited academic institution that awards research degrees to PhD students". The calls offered up to 30,000 H100 80GB hours.
- **Modal for Academics.** For "Graduate students, postdocs, and professors in academic labs who are working on submissions to select conferences". Credits last until conference results. The academics page says up to $20k; the pricing page says up to $10k.
- **Modal for Startups.** Requires VC funding from a partner fund, or more than $1M from any fund.
- **Nebius research grants.** For postgraduates, PhD students, postdocs, faculty, or researchers "from accredited academic institutions or non-profit research organizations". Monthly review cycle. Only one application per person.
- **Nebius AI Builder Program.** For "independent developers, open-source builders, researchers, and small teams across Europe". A US applicant could ask, but the page targets Europe.
- **Together AI.** The research credits program is "invite-only" and "offers small grants to students… a few hundred dollars". The Startup Accelerator tiers by funds raised: up to $5M raised gets up to $15K. Credits exclude Reserved GPU Clusters.

## Cost if paid

**These figures are estimates.** Prices are each provider's official on-demand rate for one GPU, checked 2026-12-24, excluding tax, storage and egress. Throughput comes from the measured 3090 rate (6.7k tok/s, so 1B tokens takes 41.5 h) and the assumed **3–4× single-H100 speedup**, which gives **10.4–13.8 H100-hours per 1B tokens**. The A100 row uses an extra assumption of **1.5–2× over the 3090** (20.7–27.6 h per 1B tokens). That figure is not measured and was not given, so treat it as a rough guess. The 3–4× assumption is not tied to a form factor; PCIe H100s will probably land at its slow end [inference].

| Provider | GPU | $/GPU-h | 1B tokens: hours | 1B tokens: cost | 3B tokens: cost |
|---|---|---|---|---|---|
| [RunPod](https://www.runpod.io/pricing) | H100 PCIe 80GB | 2.89 | 10.4–13.8 | **$30–40** | $90–120 |
| [Prime Intellect](https://www.primeintellect.ai/compute) | H100 (form factor not stated) | 3.50 | 10.4–13.8 | $36–48 | $109–145 |
| [Lambda](https://lambda.com/pricing) | H100 PCIe (1×) | 3.79 | 10.4–13.8 | $39–52 | $118–157 |
| [Modal](https://modal.com/pricing) | H100 SXM5 | 4.29 | 10.4–13.8 | $44–59 | $133–178 |
| [RunPod](https://www.runpod.io/pricing) | H100 SXM | 4.39 | 10.4–13.8 | $45–61 | $136–182 |
| [Nebius](https://nebius.com/prices) | HGX H100 | 4.50 | 10.4–13.8 | $47–62 | $140–187 |
| [RunPod](https://www.runpod.io/pricing) | A100 PCIe 80GB | 2.09 | 20.7–27.6 | $43–58 | $130–173 |
| [RunPod](https://www.runpod.io/pricing) | A100 SXM 80GB | 2.19 | 20.7–27.6 | $45–60 | $136–181 |
| [Modal](https://modal.com/pricing) | A100 80GB | 2.69 | 20.7–27.6 | $56–74 | $167–223 |
| [Lambda](https://lambda.com/pricing) | A100 80GB (8× node only) | 3.19 | 20.7–27.6 | $66–88 per GPU | n/a for 1 GPU |

Other estimates:
- **Sweeps:** one 50M-token sweep is 0.5–0.7 H100-hours, about $1.50–2.00 on RunPod H100 PCIe.
- **Request sizing:** three 3B-token runs plus ten 50M-token sweeps is about 9.5B tokens, or **~100–130 H100-hours**: about $285–380 on RunPod H100 PCIe, or $375–500 on Lambda H100 PCIe. This figure fits every application form above.
- **Takeaway:** at these prices, paid compute is cheap enough that grants mainly matter for many runs or bigger teachers.

Not in the table: Vast.ai prices are live marketplace rates that did not render. Hyperbolic publishes prices only in its console. Lightning AI's H100 listing ($5.82/h) is above the cheapest five.

## Draft pitch (adapt per program)

> tercel is an open-source research project ([github.com/NikolaasBender/tercel](https://github.com/NikolaasBender/tercel)) that distills Qwen2.5-Coder-0.5B into a ternary-weight model for fill-in-the-middle code completion on laptop CPUs. We have measured SAFIM infill baselines for the teacher, and we built open evaluation harnesses and an open FIM data pipeline. For deployment, we wrote an int8 × ternary GEMM for a llama.cpp fork whose outputs are bit-identical to the reference path; on a 4-core laptop CPU it processes 512-token prompts 2.95× faster than the stock 0.5B model at Q4_K_M. So far all training has run on a single RTX 3090 at about 6.7k tokens/s, so one 1B-token distillation run takes about 41 hours. We are requesting compute for 1–3B-token distillation runs and a set of 50M-token sweeps, which we estimate at roughly 100–130 H100-hours. Code, data pipeline and results are public, and a paper is in preparation.

Before sending, check each claim against the source:
- The 2.95× figure is pp512 at 4 threads on an i7-1185G7, measured with an early student checkpoint ([E17](experiments/E17-ternary-pp-kernels.md)).
- The SAFIM numbers are in the [results log](results-log.md).
- For Templar, add which research area tercel fits. For fal and Prime Intellect, name the open artifact the compute would produce.

## Looked for but not verified, or closed

| Program | Status on 2026-12-24 | Link |
|---|---|---|
| Cohere Labs Catalyst Grants | "At this time, Catalyst Grant applications are not being accepted." It gave Cohere API access only, no GPUs. | [cohere.com/research/grants](https://cohere.com/research/grants) |
| Cohere Labs Scholars Program | The URL redirects to the internships page (for currently enrolled students and recent grads). No compute program was found. | [cohere.com/research/scholars-program](https://cohere.com/research/scholars-program) |
| Cohere Labs EU Research Grants | Found in search; EU academic partners only. Not read. | [cohere.com/research/grants-eu](https://cohere.com/research/grants-eu) |
| DigitalOcean Startups (formerly Hatch; includes Paperspace) | "Applications for our current cohort are temporarily paused", with a relaunch "early 2027". Credits exclude GPU Droplets, H100 Kubernetes, bare-metal GPUs and Paperspace. | [digitalocean.com/startups](https://www.digitalocean.com/startups) |
| Fireworks for Startups | `/startups` now redirects to a general startup marketing page with no credit offer or application. Treated as closed. | [fireworks.ai/startups](https://fireworks.ai/startups) |
| CoreWeave Accelerator | The program URL redirects to the sales contact page. CoreWeave ARENA (14 days free, by application) is an enterprise workload evaluation, not a research grant. | [coreweave.com/coreweave-arena](https://www.coreweave.com/coreweave-arena) |
| Prime Intellect Fast Compute Grants | The 2024 announcement returns HTTP 404. The RL Residency (above) is the current route. | primeintellect.ai/blog/fast-compute-grants |
| Hyperbolic | No research or startup grant page was found. The docs describe pay-as-you-go funding (minimum $5). Third-party sites mention free new-user credit; the official docs do not. | [hyperbolic.ai/docs](https://hyperbolic.ai/docs/on-demand/overview) |
| Lightning AI Research Partner Program | The page did not load (a 2023-era URL). Not verified. | lightning.ai/partners/research-partners |
| Lambda grant eligibility details | The application Typeform's questions were not readable. Criteria are unknown beyond "qualifying researchers". | [Typeform](https://form.typeform.com/to/Wn8YWMIj) |
| Thinking Machines Tinker grants | Found in search: safety-research credits for the Tinker fine-tuning API. Not read; the topic and API-only access are a poor fit. | thinkingmachines.ai/news/safety-research-grants |
| SeaCloud research grants | Found in search; the official page returns HTTP 404. | cloud.seaart.ai/research-grants |
