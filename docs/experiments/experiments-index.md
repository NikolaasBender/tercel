# Experiments

Planned from [plan.md](../plan.md) on 2026-12-20. To start one, copy [_template.md](_template.md) to `EXX-<slug>.md`, fix its protocol, and link it here. New experiments take the next free ID. Status values: `planned`, `running`, `done`, `blocked: <why>`, `skipped: <why>` (for example E11 if Gate 1 passes).

| ID | Phase | Experiment | Decides | Status |
| --- | --- | --- | --- | --- |
| [E01](E01-baselines.md) | 0 | Baselines: Qwen2.5-Coder-0.5B at bf16, Q8\_0 and Q4\_K\_M; 1.5B at Q4\_K\_M; SAFIM, Real-FIM-Eval, own-repo, abstain | The bar the student must clear | **running** (post-fix): the GPU slot check comes first (on CPU, 1 slot was repeatable 24/24 and 4 slots weren't, 17–19/24), then the queue in `runs/e01-20261222/`. ETA: 0.5B Q4\_K\_M about 23:00 EST, all four about midday 2026-12-23 (estimate) |
| [E02](E02-latency.md) | 0 | Latency baseline on the laptop: median time to suggestion in llama.vscode | Latency criterion | ring-8 reference (D021) running on the laptop since 2026-12-23 04:01 UTC; ring 16 as shipped: Q4\_K\_M 2.57 s, Q8\_0 2.70 s, bf16 3.02 s, 1.5B 4.03 s median |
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
| [E15](E15-ring-chunks.md) | 0/6 | llama.vscode ring size 4 / 8 / 16: latency against own-repo quality | Whether the preset's 8 chunks (D021) is a good trade | quality done for Q4\_K\_M (EM 24.38 / 24.00 / 26.00 at 4 / 8 / 16); latency ring 8/4 running on the laptop |
| E16 | 0 | Parity noise floor vs student training (fp32 vs fp64 PyTorch on exported checkpoints) | Which student can decide Gate 0's parity half (D026) | planned; starts when E01 frees the GPU |
