<p align="center"><img src="brand/glyph.svg" width="120" alt="tercel glyph"></p>

<h1 align="center">tercel</h1>

<p align="center">Ternary fill-in-the-middle for CPU code autocomplete.<br>
Qwen2.5-Coder-0.5B, distilled to weights in {−1, 0, +1} on a single RTX 3090.</p>

<p align="center"><a href="https://nikolaasbender.github.io/tercel/">Website</a> · <a href="docs/plan.md">Plan</a> · <a href="docs/index.md">Notebook</a> · <a href="paper/claims.md">Claims</a></p>

---

**Goal.** Build a ternary Qwen2.5-Coder-0.5B that beats the stock model at Q4\_K\_M on FIM quality, at equal or lower latency, on a laptop CPU (XPS 13 9310, i7-1185G7, llama-server + llama.vscode). The method is [BitNet Distillation](https://arxiv.org/abs/2510.13998): BitLinear layers with SubLN, initialized from a bf16 FIM-tuned teacher, trained with cross-entropy, logit distillation and attention-relation distillation. A ternary student GGUF measures 249.6 MB, against 397.8 MB for Q4\_K\_M.

**Status: wound down (2026-12-30, [D056](docs/decisions.md)). The goal was not reached.**

- **Best student:** fast SAFIM 12.25 at 300M tokens ([E20](docs/experiments/E20-recipe-repair.md)), against stock Q4\_K\_M 39.53 and the teacher 42.82 (all on the CPU backend). The first full run stopped at 600M by its pre-registered rule ([E10](docs/experiments/E10-distill-full.md)). Repairing three recipe defects gave 4.5× its SAFIM at 300M ([C21](paper/claims.md#c21)).
- **Null result:** reverse KL, skew reverse KL, τ = 0.5 and a lower distillation weight left task accuracy unchanged within ±0.012 ([E23](docs/experiments/E23-argmax-objective.md)). Published ternary conversions reach near-parity at 10–30B tokens; this project ran ≤ 0.6B ([literature](docs/literature/ternary-convergence.md)).
- **What worked:**
  - An AST-FIM teacher beats stock Qwen2.5-Coder-0.5B on SAFIM and stays silent on finished code ([C08](paper/claims.md#c08), [C20](paper/claims.md#c20)).
  - A bit-exact ternary VNNI GEMM processes prompts 2.8–3.0× faster than Q4\_K\_M on the laptop ([C18](paper/claims.md#c18)).
  - Ternary codes are exported directly into a llama.cpp fork for Qwen2 with SubLN ([C12](paper/claims.md#c12), [C13](paper/claims.md#c13)).
  - Methodology findings: single-slot determinism ([C16](paper/claims.md#c16)), single-backend pairs ([C24](paper/claims.md#c24)), and argmax accuracy rather than CE as the screening metric ([C22](paper/claims.md#c22)).
- **Write-up:** [paper/report.md](paper/report.md) (technical report, in progress).

**Open notebook.** This is a research project, and everything gets recorded for the paper:

- [docs/plan.md](docs/plan.md): the frozen plan of record (the pre-registration)
- [docs/decisions.md](docs/decisions.md): every decision and every deviation from the plan
- [docs/journal/](docs/journal/): a daily lab notebook
- [docs/experiments/](docs/experiments/experiments-index.md): the experiment queue and results
- [paper/claims.md](paper/claims.md): claims, written down before the evidence exists

The open BitDistill trainer will live in a separate repo, **creance**.

## License

Apache-2.0, the same license as Qwen2.5-Coder.
