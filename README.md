<p align="center"><img src="brand/glyph.svg" width="120" alt="tercel glyph"></p>

<h1 align="center">tercel</h1>

<p align="center">Ternary fill-in-the-middle for CPU code autocomplete.<br>
Qwen2.5-Coder-0.5B, distilled to weights in {−1, 0, +1} on a single RTX 3090.</p>

<p align="center"><a href="https://nikolaasbender.github.io/tercel/">Website</a> · <a href="docs/plan.md">Plan</a> · <a href="docs/index.md">Notebook</a> · <a href="paper/claims.md">Claims</a></p>

---

**Goal.** Build a ternary Qwen2.5-Coder-0.5B that beats the stock model at Q4\_K\_M on FIM quality, at equal or lower latency, on a laptop CPU (XPS 13 7390, llama-server + llama.vscode). The method is [BitNet Distillation](https://arxiv.org/abs/2510.13998): BitLinear layers with SubLN, initialized from a bf16 FIM-tuned teacher, trained with cross-entropy, logit distillation and attention-relation distillation. Target size is about 200 MB, against about 400 MB for Q4\_K\_M (estimate).

**Status (2026-12-20).** Project set up; nothing measured yet. Next: Phase 0 (eval harness, baselines, llama.cpp inference for Qwen2 with SubLN and ternary weights, parity test) and Phase 1 (AST-FIM data).

**Open notebook.** This is a research project, and everything gets recorded for the paper:

- [docs/plan.md](docs/plan.md): the frozen plan of record (the pre-registration)
- [docs/decisions.md](docs/decisions.md): every decision and every deviation from the plan
- [docs/journal/](docs/journal/): a daily lab notebook
- [docs/experiments/](docs/experiments/experiments-index.md): the experiment queue and results
- [paper/claims.md](paper/claims.md): claims, written down before the evidence exists

The open BitDistill trainer will live in a separate repo, **creance**.

## License

Apache-2.0, the same license as Qwen2.5-Coder.
