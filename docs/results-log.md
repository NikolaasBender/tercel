# Results log

Add one line per finished run, newest at the bottom. Keep it short; the details go on the experiment page.

Format: `YYYY-MM-DD · EXX · commit · machine · result in one line · link`

- 2026-12-20 · E03 · f099604-dirty · workstation (**faulty RAM, pre-fix**) · distillation best 5,759 tok/s (498M tok/day) at 2048×8, 14.0 GiB reserved; fine-tune best 11,024 tok/s (952M/day) at 2048×2 without checkpointing, 15.2 GiB · [E03](experiments/E03-throughput.md)
- 2026-12-20 · E04 · f099604-dirty · laptop · dummy ternary student (TQ2\_0+Q2\_0, 249.6 MB) serves `/infill`, HTTP 200, 89.5 tok/s decode · [E04](experiments/E04-parity.md)
- 2026-12-21 · E02 · f099604-dirty · laptop · median time to suggestion: 0.5B Q4\_K\_M 2,800 ms, Q8\_0 2,952 ms, bf16 2,998 ms; 1.5B Q4\_K\_M invalid (server OOM-killed) · [E02](experiments/E02-latency.md)
- 2026-12-22 · E02 run 2 (reference) · d12e73f (harness code unchanged since f099604) · laptop, ollama stopped · median time to suggestion: 0.5B Q4\_K\_M **2,570 ms**, Q8\_0 2,697 ms, bf16 3,017 ms, 1.5B Q4\_K\_M 4,031 ms (swap full) · [E02](experiments/E02-latency.md)
- 2026-12-22 · E03 (post-fix, supersedes 2026-12-20) · 156318f-dirty · workstation 48 GB · distillation 5,366 tok/s (2048×8 sweep) and 5,490 tok/s (474M/day, 30 min), 13.99 GiB reserved; fine-tune 10,246 tok/s (885M/day). bf16-cast study: a cast reverts 100% of code flips for steps·lr ≤ 1e-5 · [E03](experiments/E03-throughput.md), [student.md](student.md)
- 2026-12-23 · Phase 1 full build · e0eb9b1-dirty · workstation (48 GB, 12 GB cgroup) · shards: teacher 501M / distill 1.00B / warmup 2.00B / val 9.1M tokens; mix matches D010 within 0.02 pt; validation 300/300 per split · [data.md](data.md)
- 2026-12-23 · E01 (post-fix) · e0eb9b1-dirty · workstation, CUDA `6a72ead8`, 4 × 1-slot servers · SAFIM avg(b,c,a) infill: 0.5B bf16 40.69, Q8\_0 40.77, **Q4\_K\_M 39.00 ± 1.91**, 1.5B Q4\_K\_M 52.86. Own-repo-v2 EM (editor) 27.50 / 27.12 / 24.00 / 36.38. Abstain unwanted (editor) 28.0 / 28.8 / 29.6 / 17.8%. Real-FIM add ppl 1.350 / 1.351 / 1.358 / 1.297 · [E01](experiments/E01-baselines.md)
- 2026-12-23 · E02 run 3 (reference, 8 chunks) · src synced 2026-12-23 · laptop, ollama stopped · median time to suggestion: 0.5B Q4\_K\_M **2,050 ms**, Q8\_0 2,086, bf16 2,232, 1.5B 3,377 · [E02](experiments/E02-latency.md)
- 2026-12-23 · E15 (0.5B Q4\_K\_M) · laptop + workstation · ring 4 / 8 / 16: median 1,667 / 2,050 / 2,570 ms; own-repo EM 24.38 / 24.00 / 26.00 · [E15](experiments/E15-ring-chunks.md)
- 2026-12-23 · E04 Gate 0 (D033) · fork `10a613c56` · workstation CPU · E16 one-hour student, 20 prompts: deployment GGUF mean KL 0.00266 = 1.78× the PyTorch floor (0.00150) → **PASS**; F32 embedding 1.28× · [E04](experiments/E04-parity.md)
- 2026-12-23 · E04 Gate 0 confirmation (D035, 50 prompts, 34,265 positions) · fork `10a613c56` · workstation CPU · deployment GGUF KL 0.00268 = **1.78×** floor (0.00151); F32 embedding 1.27× → PASS confirmed · [E04](experiments/E04-parity.md)
- 2026-12-23 · E17 · fork `5920ed90d` (patch 0007) · laptop i7-1185G7, 4 threads · student pp512 **1,390 / 1,309** vs Q4\_K\_M 471 / 460 tok/s (2.8–3.0×); old ternary path 271 / 263; bit-identical to the row path on 200/200 prompts (AVX2) · [E17](experiments/E17-ternary-pp-kernels.md)
- 2026-12-23 · E05 · teacher full fine-tune, 50M tokens/arm · workstation 3090 · fast SAFIM avg(b,c,a) vs stock 39.53: 5e-6 **42.92** (+3.39 [+1.41, +5.37]), 1e-5 41.84, 2e-5 40.20, 5e-5 35.75; own-repo EM 31.25 / 30.88 / 29.62 / 23.88 (stock 27.50) · [E05](experiments/E05-teacher-lr-sweep.md)
- 2026-12-23 · E06 / teacher selection (D039) · workstation 3090, bf16 GGUF, 1-slot servers · full SAFIM infill avg(b,c,a): stock 40.69, **E05-5e-6 42.64** (+1.95 [+0.95, +2.95]), E06@500M 41.30 (+0.62 n.s.). Own-repo EM 27.50 / 31.25 / 32.62. Abstain unwanted 28.00 / **0.38** / 0.12%. Teacher = E05-5e-6 (D040) · [E06](experiments/E06-teacher-finetune.md)
