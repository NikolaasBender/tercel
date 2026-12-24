# Experiments

Planned from [plan.md](../plan.md) on 2026-12-20. To start one, copy [_template.md](_template.md) to `EXX-<slug>.md`, fix its protocol, and link it here. New experiments take the next free ID. Status values: `planned`, `running`, `done`, `blocked: <why>`, `skipped: <why>` (for example E11 if Gate 1 passes).

| ID | Phase | Experiment | Decides | Status |
| --- | --- | --- | --- | --- |
| [E01](E01-baselines.md) | 0 | Baselines: Qwen2.5-Coder-0.5B at bf16, Q8\_0 and Q4\_K\_M; 1.5B at Q4\_K\_M; SAFIM, Real-FIM-Eval, own-repo, abstain | The bar the student must clear | **done** (2026-12-23 08:44 UTC). SAFIM avg(b,c,a) `infill`: bf16 40.69, Q8\_0 40.77, **Q4\_K\_M 39.00**, 1.5B Q4\_K\_M 52.86. Own-repo EM 27.50 / 27.12 / **24.00** / 36.38. Unwanted suggestions 28.0 / 28.8 / **29.6** / 17.8% |
| [E02](E02-latency.md) | 0 | Latency baseline on the laptop: median time to suggestion in llama.vscode | Latency criterion | **done**. Reference at the tercel preset (8 chunks): Q4\_K\_M **2.05 s**, Q8\_0 2.09 s, bf16 2.23 s, 1.5B 3.38 s median. As shipped (16 chunks): 2.57 / 2.70 / 3.02 / 4.03 s |
| [E03](E03-throughput.md) | 0 | 3090 throughput: student + teacher, tokens/s and VRAM | Replaces the budget estimates | **done** (post-fix 2026-12-22): distillation 5,490 tok/s (474M/day) over 30 min, 13.99 GiB reserved; fine-tune 10,246 tok/s (885M/day). Student exported for E04 (sha `ebc34d86…`) |
| [E04](E04-parity.md) | 0 | Parity: PyTorch fake-quant against GGUF logits (D033 relative KL: mean KL < 0.01 and ≤ 3× the fp32-vs-fp64 floor) | **Gate 0** | **passed** (2026-12-23): deployment GGUF at KL 0.00266 = 1.78× the floor (E16 one-hour student, 20 prompts); serving passed on both machines |
| [E05](E05-teacher-lr-sweep.md) | 2 | Teacher LR sweep, 50M tokens each: 5e-6 (added), 1e-5, 2e-5, 5e-5 | Teacher LR | **done**: **5e-6** (D037). Fast SAFIM +3.39 [+1.41, +5.37] vs stock, own-repo EM +3.75; lower LR is better on every metric |
| [E06](E06-teacher-finetune.md) | 2 | Teacher full fine-tune, 500M tokens at lr 5e-6; compared with stock on full SAFIM, Real-FIM, own-repo, abstain | Keep `teacher-0.5b-sft` or the stock model | **done**: not kept. Full SAFIM infill +0.62 [−0.69, +1.93] vs stock and −1.33 vs E05@50M (forgetting, C19). By D039/D040 the teacher is **E05's 5e-6 run**: +1.95 [+0.95, +2.95] vs stock |
| [E07](E07-distill-lr-sweep.md) | 4 | Distillation LR sweep at the last layer, 50M tokens each: 5e-5 (edge), 1e-4, 3e-4, 1e-3 (D038; the plan had 5e-5 / 1e-4 / 3e-4) | Student LR | **done**: **1e-4** (D042; 5e-5 ties at 4.549 vs 4.544 FIM val CE). Every arm is about 0 on fast SAFIM and own-repo at 50M. Diagnostics: no-AD is 5.13 (AD helps); ce-only is running |
| E08 | 4 | Attention-distillation layer sweep: layers 23 / 21 / 19 / 14 plus a no-AD control (D041) | AD layer | no-AD control run early (D042): FIM val CE 5.13 vs 4.544 with AD at layer 23 |
| E09 | 4 | Loss on all tokens against loss on the middle span only | Loss mask | planned |
| E10 | 4 | Full distillation run, 0.5–1B tokens, with flip-rate tracking | **Gate 1** | planned |
| E11 | 5 | Warm-up, 1–2B tokens, then rerun Phase 4 (only if Gate 1 fails) | Whether a warm-up is needed | planned |
| E12 | 6 | Ship: TQ2\_0 / TQ1\_0 export, parity rerun, full eval, latency on the XPS | Success criteria | planned |
| E13 | 6 | One week of daily use in llama.vscode; accept/reject tally | Real-use verdict | planned |
| E14 | later | 1.5B teacher ablation | Whether a bigger teacher helps | planned |
| [E15](E15-ring-chunks.md) | 0/6 | llama.vscode ring size 4 / 8 / 16: latency against own-repo quality | Whether the preset's 8 chunks (D021) is a good trade | **done for Q4\_K\_M**. Median 1.67 / 2.05 / 2.57 s and EM 24.38 / 24.00 / 26.00 at 4 / 8 / 16 chunks: ring 4 is faster at no measurable cost. Student arms in Phase 6 |
| [E16](E16-parity-noise-floor.md) | 0 | Parity noise floor vs student training (fp32 vs fp64 PyTorch on exported checkpoints) | Which student can decide Gate 0's parity half (D026) | **done**: top-1 0.97–0.977 at every trained export; KL grows with tokens (0.0005 → 0.0030 at 0.4M → 42M), see D035 |
| [E17](E17-ternary-pp-kernels.md) | 0 | Ternary prompt-processing kernels: int8 VNNI GEMM for batched activations | Whether the student can beat Q4\_K\_M on prompt processing (D030) | **done**: pp512 2.8–3.0× Q4\_K\_M at 4 threads, bit-identical (D036). Laptop AVX-512 logits comparison pending (laptop offline) |
