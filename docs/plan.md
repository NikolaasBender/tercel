# Plan of record, v1 (frozen 2026-12-20)

This is the project brief as written on 2026-12-20, before any work started. It acts as the pre-registration for the paper: the success criteria, gates and hypotheses below were fixed before anything was measured.

**Don't edit this file.** Changes to the plan go in [decisions.md](decisions.md) as a new decision that names the section it overrides. Two things changed when the brief was copied in. The phase diagram, which the brief only had as a caption, was redrawn in Mermaid. The loss formula's code fence was switched from `latex` to `math` so GitHub renders it. The project name came later ([D001](decisions.md#d001-project-name-tercel)).

---

# Local BitDistill plan: ternary Qwen2.5-Coder-0.5B for FIM

Dec 20, 2026 · @Nick

## Scope and targets

The goal is a ternary Qwen2.5-Coder-0.5B that beats Q4\_K\_M 0.5B on FIM quality at equal or better latency on the XPS 13's CPU. Everything trains on the 3090 workstation; nothing is rented.

| Item | Choice |
| --- | --- |
| Student | [Qwen2.5-Coder-0.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B/blob/main/config.json) base: 24 layers, hidden size 896, 151,936-token vocab, tied embeddings, 32k context |
| Ternarized | \~358M linear-layer parameters; the \~136M embedding table stays high precision |
| Teacher | The same model fine-tuned in bf16 on the FIM data (Phase 2); a 1.5B teacher as a later ablation |
| Training box | RTX 3090, 24 GB |
| Target device | XPS 13 7390, CPU only, llama-server + llama.vscode |
| Expected size | \~200 MB, against \~400 MB for Q4\_K\_M (estimate) |

Out of scope: rented compute, GRPO, the INT4 QAT track, a 1.5B student, and reworking BitNet 2B4T.

### Success criteria

All measured on the XPS against Qwen2.5-Coder-0.5B at Q4\_K\_M:

- SAFIM pass@1, averaged over block, control and api: equal or higher
- Exact match on the own-repo FIM set: equal or higher
- Unwanted-suggestion rate on the abstain set: equal or lower
- Median time to suggestion in llama.vscode: equal or lower

Prove deployment before training; let Gate 1 decide the warm-up (BitDistill run · 7 phases, 2 gates):

```mermaid
flowchart LR
  P0["Phase 0<br/>prove the pipeline"] --> G0{"Gate 0<br/>/infill on XPS + parity"}
  P1["Phase 1<br/>data"] --> P2
  G0 --> P2["Phase 2<br/>teacher"]
  P2 --> P3["Phase 3<br/>student surgery"]
  P3 --> P4["Phase 4<br/>distillation"]
  P4 --> G1{"Gate 1<br/>within ~2 SAFIM pts<br/>of teacher"}
  G1 -- pass --> P6["Phase 6<br/>ship on XPS, decide"]
  G1 -- fail --> P5["Phase 5<br/>warm-up"]
  P5 --> P4
```

Phases 0 and 1 run in parallel in week 1. A failed Gate 1 sends the run through the warm-up and back into distillation.

## Open-source outputs

The plan can produce two new repos, six upstream contributions and three releases. The biggest gap is the trainer: Microsoft never published BitDistill's training code, and no open implementation turned up.

| Output | Type | Where | Phase | What others get |
| --- | --- | --- | --- | --- |
| llama-server and OpenAI-compatible backend, current dependencies | Upstream PR | [gonglinyuan/safim](https://github.com/gonglinyuan/safim) | 0 | SAFIM scores for any local GGUF model without the 2024 Python stack |
| `/infill` eval harness: SAFIM, Real-FIM-Eval, abstain set, latency | New repo | New | 0 | Editor-realistic comparison of local autocomplete models |
| Qwen2 with SubLN and ternary weights: converter and graph | Upstream PR | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | 0 | Any BitDistill-style Qwen model in llama-server, `/infill` included |
| `/infill`-format output and abstain examples | Upstream PR | [gonglinyuan/ast\_fim](https://github.com/gonglinyuan/ast_fim) | 1 | FIM training data shaped like real editor requests |
| Teacher: Qwen2.5-Coder-0.5B with an AST-FIM fine-tune | Release | Hugging Face | 2 | A stronger tiny FIM model, usable as-is at Q8 |
| Conversion of any HF model with SubLN; direct ternary export | Upstream PR | [tiiuae/onebitllms](https://github.com/tiiuae/onebitllms) | 3 | Ternary fine-tuning beyond Falcon-E, without the bf16-cast loss |
| Open BitDistill trainer: surgery, both distillation losses, chunked losses, flip-rate logging, sweep configs | New repo | New | 3–4 | The training code the paper never shipped |
| Warm-up result on code at 0.5B | Release | Write-up and logs | 5 | Whether code distillation makes the 10B-token warm-up unnecessary |
| Ternary student: safetensors, GGUF, model card with evals | Release | Hugging Face | 6 | A \~200 MB CPU autocomplete model |
| Qwen BitDistill support in bitnet.cpp | Upstream PR | [microsoft/BitNet](https://github.com/microsoft/BitNet) | 6 | Fast CPU kernels for distilled Qwen models |
| Preset for the student, only if it beats Q4\_K\_M | Upstream PR | [ggml-org/llama.vscode](https://github.com/ggml-org/llama.vscode) | 6 | One-click ternary autocomplete |

- **Naming:** the trainer needs its own name, since [BitDistiller](https://github.com/DD-DuDa/BitDistiller) is an unrelated sub-4-bit project.
- **llama.cpp:** open a design discussion before the PR: a new architecture, or optional sub-norm tensors on `qwen2`.
- **Licenses:** Qwen2.5-Coder-0.5B is Apache-2.0, so the teacher and student can ship under it; SAFIM is MIT.
- **Before publishing:** check your employer's policy on outside open-source work, and keep the own-repo eval set private unless it is built from public repos.

## Phase 0: prove the pipeline (week 1)

Nothing trains until an untrained ternary student runs in llama-server with `/infill` and matches PyTorch. No runtime supports Qwen with SubLN today: the [BitNet repo](https://github.com/microsoft/BitNet) has no BitDistill training code and lists no Qwen models.

- [ ] Eval harness: SAFIM (block, control, api, block\_v2), Real-FIM-Eval, own-repo FIM set, abstain set
- [ ] Fast-eval subset for sweeps: \~1,000 SAFIM items plus the own-repo set
- [ ] Baselines: Qwen2.5-Coder-0.5B at bf16, Q8\_0 and Q4\_K\_M; 1.5B at Q4\_K\_M
- [ ] Latency baseline on the XPS: median time to suggestion in llama.vscode for each baseline
- [ ] Throughput benchmark on the 3090: a 30-minute student-plus-teacher run, tokens per second recorded
- [ ] Inference spike: llama.cpp converter and graph for Qwen2 with SubLN and ternary linear weights
- [ ] Parity test: PyTorch fake-quant logits against GGUF logits on 200 fixed prompts

**SAFIM harness.** The [SAFIM repo](https://github.com/gonglinyuan/safim) pins Python 3.8, torch 1.13 and transformers 4.36. Write a `ModelWrapper` that calls llama-server instead, and run ExecEval in Docker on port 5000.

**Inference spike.** llama.cpp already has ternary types TQ1\_0 and TQ2\_0 ([PR #8151](https://github.com/ggml-org/llama.cpp/pull/8151)). Add a Qwen2 variant with an RMSNorm before `o_proj` and `down_proj`. Keep the q/k/v biases and SubLN weights in F32 and the tied embedding at Q6\_K or Q8\_0; bitnet.cpp's 2B4T graph shows how SubLN is wired.

**Parity tolerance.** Training quantizes activations per token; llama.cpp quantizes them per block, so small gaps are expected. Starting thresholds: top-1 token agreement of at least 99% and mean KL below 0.01.

**Gate 0:** the dummy student serves `/infill` on the XPS and passes parity.

**Open source:** send the llama-server backend to SAFIM as a PR, and package the harness as its own repo. Open the llama.cpp design discussion now; the PR follows once parity passes, with the parity script included.

## Phase 1: data (week 1, alongside Phase 0)

Build about 1.5B tokens of AST-masked FIM code, formatted exactly like llama-server's `/infill` prompts, with 5–10% abstain examples.

- [ ] Pick a permissive code corpus, weighted toward the languages you write
- [ ] Exclude Codeforces-derived code and dedupe against every eval set
- [ ] Keep your own repos as held-out eval data only
- [ ] AST-FIM masking with tree-sitter: blocks, statements, expressions, calls, function bodies
- [ ] Mix in about 30% random character spans to cover mid-token cursor positions
- [ ] Both prefix-suffix-middle and suffix-prefix-middle orderings, FIM rate 0.5–0.9
- [ ] Capture one real llama.vscode request to llama-server (verbose log) and mirror its structure
- [ ] Abstain examples: empty middle, target is end-of-text
- [ ] Sequence length 2–4k tokens, documents packed
- [ ] Shards: \~500M tokens for the teacher, \~1B for distillation, 1–2B extra code for a possible warm-up

**Why AST masking.** It beat random-span FIM by up to 5 points at 1B and 8B parameters ([AST-FIM](https://arxiv.org/abs/2506.00204)). The 30% random-span mix is a starting guess, not from the paper.

**Why mirror the request.** The repo name, file separators, extra-context chunks and prefix/suffix truncation should match what llama.vscode actually sends. A format mismatch costs points without any visible error.

**Why exclude Codeforces.** SAFIM is built from Codeforces submissions dated April 2022 to January 2023, so training on them would inflate the main metric.

**Open source:** build on [ast\_fim](https://github.com/gonglinyuan/ast_fim) instead of starting over, and upstream the `/infill` formatter and abstain sampler. Publish the pipeline rather than the shards unless the corpus terms allow redistribution.

## Phase 2: teacher (about 1 day)

The teacher is Qwen2.5-Coder-0.5B fine-tuned in bf16 on the FIM data, as BitDistill prescribes. Keep it only if it beats the stock model on SAFIM; otherwise use the stock model.

- [ ] Learning-rate sweep on 50M-token runs: 1e-5, 2e-5, 5e-5
- [ ] Full bf16 fine-tune on 300–500M FIM tokens with the best rate
- [ ] Fast eval against stock 0.5B during training; full SAFIM at the end
- [ ] Save as `teacher-0.5b-sft`
- [ ] Later ablation: a 1.5B teacher trained the same way (about 3 GB in bf16, runs live)

BitDistill's teacher is the full-precision model fine-tuned on the target task ([BitDistill](https://arxiv.org/abs/2510.13998)). The authors report that a larger teacher let a 0.6B ternary student surpass same-size FP16 models. The learning rates above are starting points; the paper publishes none.

**Open source:** if it beats the stock model, release `teacher-0.5b-sft` on Hugging Face under Apache-2.0 with its SAFIM and Real-FIM-Eval scores.

## Phase 3: student surgery (part of week 2)

Every attention and MLP linear layer becomes a ternary BitLinear, each layer gains two SubLN norms, and everything else stays full precision.

- [ ] BitLinear for `q`, `k`, `v`, `o`, `gate`, `up`, `down`: per-tensor absmean ternary weights, 8-bit per-token activations, straight-through estimator
- [ ] RMSNorm (SubLN) before `o_proj` and `down_proj` in all 24 layers, weights initialized to 1
- [ ] Keep in full precision: tied embedding and LM head, q/k/v biases, input norms, SubLN weights
- [ ] Initialize the student from `teacher-0.5b-sft`
- [ ] Unit tests: weights only in {−1, 0, +1}; quantize → pack → unpack round trip is exact
- [ ] Flip-rate logger: share of ternary weights that change value each step
- [ ] Export writes the trained ternary codes directly, never through a bf16 cast

**Quantizer.** Weights are scaled by their mean absolute value, then rounded and clipped to {−1, 0, +1}; activations use 8-bit absmax ([BitDistill](https://arxiv.org/abs/2510.13998)). The paper does not state the SubLN initialization or the student's starting weights; both choices above are mine.

**Tooling.** Axolotl's [ternary training write-up](https://huggingface.co/blog/axolotl-ai-co/finetuning-ternary-llms-tii-axolotl) and TII's onebitllms are starting points. TII's exporter casts weights to bf16 before ternarizing, which can revert low-learning-rate updates ([Lost in the bf16 cast](https://arxiv.org/abs/2610.07853)), so patch the export.

**Open source:** this code is the core of the new trainer repo. Upstream two pieces to [onebitllms](https://github.com/tiiuae/onebitllms): SubLN conversion for any Hugging Face model, and direct ternary-code export.

## Phase 4: distillation (week 2–3)

Distill without a warm-up first: about a day of short sweeps, then a 0.5–1B-token run of 1–2.5 days on the 3090.

The loss is next-token cross-entropy plus logit distillation plus attention-relation distillation at one layer:

```math
L = L_{CE} + \lambda L_{LD} + \gamma L_{AD}, \quad \lambda = 1,\ \gamma = 10^{3},\ \tau = 5.0
```

Those are the paper's summarization settings, chosen because FIM is also a generation task.

- [ ] Fused, chunked cross-entropy and KL losses, so full logits are never materialized
- [ ] Attention-relation loss over a 1k-token window around the middle span
- [ ] Learning-rate sweep at the last layer, 50M tokens each (\~3 h): 5e-5, 1e-4, 3e-4
- [ ] Layer sweep at the best rate: each of the last 3–4 of the 24 layers
- [ ] One run comparing loss on all tokens with loss on the middle span only
- [ ] Full run: 0.5–1B tokens, checkpoint every 50M tokens, fast eval at each checkpoint
- [ ] Watch the flip rate; near zero means the deployed model is not changing
- [ ] Full SAFIM, own-repo and abstain evals on the final checkpoint

**What the paper leaves open.** It publishes no optimizer, learning rate, schedule or step count; those came from a greedy search. It trained at sequence length 512 and batch size 32, and found later layers distill better without naming one ([BitDistill](https://arxiv.org/abs/2510.13998)).

**Memory traps.** With a 151,936-token vocabulary, one 4k-token sequence produces about 2.5 GB of fp32 logits per model. Relation matrices at 4k tokens cost about 2.8 GB per sequence per model; the 1k window cuts that to about 0.2 GB.

**Gate 1:** the student is within about 2 SAFIM points of `teacher-0.5b-sft`. Pass: skip to Phase 6. Fail: run Phase 5.

**Open source:** the distillation losses and flip-rate logger complete the trainer. Publish the sweep configs and logs so others can skip the greedy search the paper relied on.

## Phase 5: warm-up fallback (only if Gate 1 fails)

Run 1–2B tokens of plain next-token training on code, then repeat Phase 4 from the warmed-up checkpoint.

- [ ] Next-token loss with the FIM transform on, ternary quantization active, no teacher
- [ ] First 1B tokens (about 2 days), then eval
- [ ] A second 1B tokens only if the first still improved SAFIM
- [ ] Rerun Phase 4 from the warmed-up checkpoint
- [ ] Still failing Gate 1 after 2B tokens: stop here, since the paper's full 10B-token warm-up needs rented GPUs

**Why it might help.** The warm-up shifts weights toward the distribution of a BitNet trained from scratch, putting more of them near the boundary between 0 and ±1. Small updates can then flip their ternary values ([BitDistill](https://arxiv.org/abs/2510.13998)).

**Why it is optional.** In the paper's only ablation (0.6B, MNLI), the warm-up added 10.4 points without distillation but just 0.13 with it. Distilling on code may already do the warm-up's job for this domain; Gate 1 tests that.

**Open source:** publish the Gate 1 outcome either way. A pass shows code distillation makes the warm-up unnecessary at 0.5B; a fail plus warm-up results shows how much of it is needed.

## Phase 6: ship on the XPS and decide (week 4)

The student is judged on the full benchmark suite plus a week of real use in llama.vscode on the XPS.

- [ ] Export with direct ternary-code writes; convert to GGUF as TQ2\_0, and try TQ1\_0
- [ ] Rerun the parity test on the trained weights
- [ ] Run llama-server on the XPS and point [llama.vscode](https://github.com/ggml-org/llama.vscode) at it
- [ ] Full eval: SAFIM (all splits plus block\_v2), Real-FIM-Eval, own-repo set, abstain set
- [ ] Latency: median time to suggestion against the Q4\_K\_M baseline
- [ ] One week of daily use, with a rough tally of accepted and rejected suggestions

| Result against Q4\_K\_M 0.5B | Next step |
| --- | --- |
| Wins on quality and latency | Keep it; GRPO is the next project |
| Close on quality, wins on size or latency | Try the 1.5B teacher ablation |
| Clearly worse | Stop; the INT4 QAT track becomes the product |

**Open source:** release the student with its evals, and send bitnet.cpp a PR so it can run it. Send the llama.vscode preset only if the student beats Q4\_K\_M.

## 3090 budget

Distillation fits in about 12–17 GB of the 3090's 24 GB, as long as logits and relation matrices are never materialized whole. All figures are estimates until the Phase 0 benchmark replaces them.

| Phase 4 item | VRAM (GB, est.) | Basis |
| --- | --- | --- |
| Student weights, gradients, AdamW state | \~8 | \~16 bytes per parameter × 494M |
| Teacher 0.5B, bf16, frozen | \~1 | \~3 for a 1.5B teacher |
| Logits with fused, chunked losses | <1 | \~2.5 per sequence per model if materialized |
| Attention relations, 1k window | \~0.2 | \~2.8 per sequence per model at 4k |
| Activations, gradient checkpointing | \~2–6 | Depends on micro-batch size |

| Phase | Compute per token | Tokens per day (est.) |
| --- | --- | --- |
| Teacher fine-tune | 6 × 494M FLOPs | \~580M |
| Distillation | 8 × 494M FLOPs (student + teacher) | \~430M |
| Warm-up | 6 × 494M FLOPs | \~580M |

The tokens-per-day figures assume about 20 TFLOPS effective, roughly 28% of the 3090's 71 TFLOPS bf16 dense peak, with ternary quantization overhead included.

## Risks and open questions

The biggest risk is the custom inference build, which is why Phase 0 comes before any training.

| Risk | Mitigation |
| --- | --- |
| No runtime supports Qwen with SubLN and ternary weights | Phase 0 spike and Gate 0 before training |
| BitDistill hyperparameters are unpublished | 50M-token sweeps in Phases 2 and 4 |
| A bf16 cast at export reverts small updates | Direct ternary-code export; parity rerun in Phase 6 |
| The embedding table (\~28% of parameters) caps gains at 0.5B | Judge at equal latency; 1.5B is the follow-up project |
| Activation quantization differs between training and llama.cpp | Parity tolerance set in Phase 0 |
| The warm-up evidence is one 0.6B classification ablation | Gate 1 decides from measured results |
| SAFIM's 2022–23 Codeforces code may be in pretraining data | Report block\_v2; exclude Codeforces from training |

Open questions:

- Which of the last few layers distills best for FIM?
- Does loss on the middle span alone beat loss on all tokens?
- Does the abstain share need tuning to avoid suppressing good suggestions?

## References

- [BitNet Distillation (BitDistill), arXiv 2510.13998](https://arxiv.org/abs/2510.13998)
- [microsoft/BitNet (bitnet.cpp)](https://github.com/microsoft/BitNet)
- [Qwen2.5-Coder-0.5B config](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B/blob/main/config.json)
- [SAFIM code](https://github.com/gonglinyuan/safim) and [dataset](https://huggingface.co/datasets/gonglinyuan/safim)
- [AST-FIM: structure-aware FIM pretraining, arXiv 2506.00204](https://arxiv.org/abs/2506.00204)
- [Lost in the bf16 cast, arXiv 2610.07853](https://arxiv.org/abs/2610.07853)
- [llama.cpp PR #8151: TQ1\_0 and TQ2\_0 ternary types](https://github.com/ggml-org/llama.cpp/pull/8151)
- [llama.vscode](https://github.com/ggml-org/llama.vscode)
- [Training ternary models with Axolotl](https://huggingface.co/blog/axolotl-ai-co/finetuning-ternary-llms-tii-axolotl)
- [NVIDIA GA102 (RTX 3090) architecture whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf)
