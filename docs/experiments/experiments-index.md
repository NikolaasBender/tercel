# Experiments

Planned from [plan.md](../plan.md) on 2026-12-20. To start one, copy [_template.md](_template.md) to `EXX-<slug>.md`, fix its protocol, and link it here. New experiments take the next free ID. Status values: `planned`, `running`, `done`, `blocked: <why>`, `skipped: <why>` (for example E11 if Gate 1 passes).

| ID | Phase | Experiment | Decides | Status |
| --- | --- | --- | --- | --- |
| [E01](E01-baselines.md) | 0 | Baselines: Qwen2.5-Coder-0.5B at bf16, Q8\_0 and Q4\_K\_M; 1.5B at Q4\_K\_M; SAFIM, Real-FIM-Eval, own-repo, abstain | The bar the student must clear | **done** (2026-12-23 08:44 UTC). SAFIM avg(b,c,a) `infill`: bf16 40.69, Q8\_0 40.77, **Q4\_K\_M 39.00**, 1.5B Q4\_K\_M 52.86. Own-repo EM 27.50 / 27.12 / **24.00** / 36.38. Unwanted suggestions 28.0 / 28.8 / **29.6** / 17.8% |
| [E02](E02-latency.md) | 0 | Latency baseline on the laptop: median time to suggestion in llama.vscode | Latency criterion | **done**. Reference at the tercel preset (8 chunks): Q4\_K\_M **2.05 s**, Q8\_0 2.09 s, bf16 2.23 s, 1.5B 3.38 s median. As shipped (16 chunks): 2.57 / 2.70 / 3.02 / 4.03 s |
| [E03](E03-throughput.md) | 0 | 3090 throughput: student + teacher, tokens/s and VRAM | Replaces the budget estimates | **done** (post-fix 2026-12-22): distillation 5,490 tok/s (474M/day) over 30 min, 13.99 GiB reserved; fine-tune 10,246 tok/s (885M/day). Student exported for E04 (sha `ebc34d86…`) |
| [E04](E04-parity.md) | 0 | Parity: PyTorch fake-quant against GGUF logits, 200 fixed prompts (top-1 ≥ 99%, mean KL < 0.01) | **Gate 0** | serving passed. Parity **not decidable on the 608-step student**: PyTorch fp32 vs fp64 is itself 0.884 / 0.0148. The graph is exact without activation quantization (0.999994). The row-scaled activation fix (Kernel) reaches the noise floor with an F32 embedding. A longer student is next (E16) |
| E05 | 2 | Teacher LR sweep, 50M tokens each: 1e-5, 2e-5, 5e-5 | Teacher LR | planned |
| E06 | 2 | Teacher full fine-tune, 300–500M tokens; compared with stock on SAFIM | Keep `teacher-0.5b-sft` or the stock model | planned |
| E07 | 4 | Distillation LR sweep at the last layer, 50M tokens each: 5e-5, 1e-4, 3e-4 | Student LR | planned |
| E08 | 4 | Attention-distillation layer sweep over the last 3–4 layers | AD layer | planned |
| E09 | 4 | Loss on all tokens against loss on the middle span only | Loss mask | planned |
| E10 | 4 | Full distillation run, 0.5–1B tokens, with flip-rate tracking | **Gate 1** | planned |
| E11 | 5 | Warm-up, 1–2B tokens, then rerun Phase 4 (only if Gate 1 fails) | Whether a warm-up is needed | planned |
| E12 | 6 | Ship: TQ2\_0 / TQ1\_0 export, parity rerun, full eval, latency on the XPS | Success criteria | planned |
| E13 | 6 | One week of daily use in llama.vscode; accept/reject tally | Real-use verdict | planned |
| E14 | later | 1.5B teacher ablation | Whether a bigger teacher helps | planned |
| [E15](E15-ring-chunks.md) | 0/6 | llama.vscode ring size 4 / 8 / 16: latency against own-repo quality | Whether the preset's 8 chunks (D021) is a good trade | **done for Q4\_K\_M**. Median 1.67 / 2.05 / 2.57 s and EM 24.38 / 24.00 / 26.00 at 4 / 8 / 16 chunks: ring 4 is faster at no measurable cost. Student arms in Phase 6 |
| E16 | 0 | Parity noise floor vs student training (fp32 vs fp64 PyTorch on exported checkpoints) | Which student can decide Gate 0's parity half (D026) | planned; starts when E01 frees the GPU |
