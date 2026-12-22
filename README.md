<p align="center"><img src="brand/glyph.svg" width="120" alt="tercel glyph"></p>

<h1 align="center">tercel</h1>

<p align="center">Ternary fill-in-the-middle for CPU code autocomplete.<br>
Qwen2.5-Coder-0.5B, distilled to weights in {−1, 0, +1} on a single RTX 3090.</p>

<p align="center"><a href="https://nikolaasbender.github.io/tercel/">Website</a> · <a href="docs/plan.md">Plan</a> · <a href="docs/index.md">Notebook</a> · <a href="paper/claims.md">Claims</a></p>

---

**Goal.** Build a ternary Qwen2.5-Coder-0.5B that beats the stock model at Q4\_K\_M on FIM quality, at equal or lower latency, on a laptop CPU (XPS 13 9310, i7-1185G7, llama-server + llama.vscode). The method is [BitNet Distillation](https://arxiv.org/abs/2510.13998): BitLinear layers with SubLN, initialized from a bf16 FIM-tuned teacher, trained with cross-entropy, logit distillation and attention-relation distillation. A ternary student GGUF measures 249.6 MB, against 397.8 MB for Q4\_K\_M.

**Status (2026-12-22).**

- **Phase 0 and 1 code:** built and tested. It covers the eval harnesses (SAFIM via `/infill`, Real-FIM-Eval, own-repo, abstain, latency replay), the student surgery and direct ternary export, a llama.cpp fork for Qwen2 with SubLN and ternary weights, and the FIM data pipeline.
- **Workstation RAM fault:** found (one bad 32 GB DIMM) and fixed. Everything from before the fix is being regenerated ([D022](docs/decisions.md#d022-the-bad-dimm-one-teamgroup-ud4-3200-32-gb-stick-pending-a-swap-check), [D023](docs/decisions.md#d023-hardware-cleared-48-gb-without-the-bad-stick-d012-restrictions-lifted)).
- **Measured on the fixed hardware:**
  - BitDistill distillation fits in 14 GiB on the 3090, at 474M tokens/day.
  - A bf16 cast at export reverts every small update, so the trainer exports ternary codes directly.
  - llama-server's batched serving is not deterministic under greedy decoding, so evals run on single-slot servers.
- **Gate 0:** serving passed on the laptop; the parity numbers on a briefly trained student are running.
- **Laptop latency baseline:** 2.57 s median time to suggestion for Q4\_K\_M ([E02](docs/experiments/E02-latency.md)). The SAFIM baselines are running.

**Open notebook.** This is a research project, and everything gets recorded for the paper:

- [docs/plan.md](docs/plan.md): the frozen plan of record (the pre-registration)
- [docs/decisions.md](docs/decisions.md): every decision and every deviation from the plan
- [docs/journal/](docs/journal/): a daily lab notebook
- [docs/experiments/](docs/experiments/experiments-index.md): the experiment queue and results
- [paper/claims.md](paper/claims.md): claims, written down before the evidence exists

The open BitDistill trainer will live in a separate repo, **creance**.

## License

Apache-2.0, the same license as Qwen2.5-Coder.
