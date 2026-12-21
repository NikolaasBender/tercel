# Experiments

Planned from [plan.md](../plan.md) on 2026-12-20. To start one, copy [_template.md](_template.md) to `EXX-<slug>.md`, fix its protocol, and link it here. New experiments take the next free ID. Status values: `planned`, `running`, `done`, `blocked: <why>`, `skipped: <why>` (for example E11 if Gate 1 passes).

| ID | Phase | Experiment | Decides | Status |
| --- | --- | --- | --- | --- |
| E01 | 0 | Baselines: Qwen2.5-Coder-0.5B at bf16, Q8\_0 and Q4\_K\_M; 1.5B at Q4\_K\_M; SAFIM, Real-FIM-Eval, own-repo, abstain | The bar the student must clear | planned |
| E02 | 0 | Latency baseline on the XPS: median time to suggestion in llama.vscode | Latency criterion | planned |
| E03 | 0 | 3090 throughput: 30-min student + teacher run, tokens/s and VRAM | Replaces the budget estimates | planned |
| E04 | 0 | Parity: PyTorch fake-quant against GGUF logits, 200 fixed prompts (top-1 ≥ 99%, mean KL < 0.01) | **Gate 0** | planned |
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
