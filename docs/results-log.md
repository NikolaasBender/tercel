# Results log

Add one line per finished run, newest at the bottom. Keep it short; the details go on the experiment page.

Format: `YYYY-MM-DD · EXX · commit · machine · result in one line · link`

- 2026-12-20 · E03 · f099604-dirty · workstation (**faulty RAM, pre-fix**) · distillation best 5,759 tok/s (498M tok/day) at 2048×8, 14.0 GiB reserved; fine-tune best 11,024 tok/s (952M/day) at 2048×2 without checkpointing, 15.2 GiB · [E03](experiments/E03-throughput.md)
- 2026-12-20 · E04 · f099604-dirty · laptop · dummy ternary student (TQ2\_0+Q2\_0, 249.6 MB) serves `/infill`, HTTP 200, 89.5 tok/s decode · [E04](experiments/E04-parity.md)
- 2026-12-21 · E02 · f099604-dirty · laptop · median time to suggestion: 0.5B Q4\_K\_M 2,800 ms, Q8\_0 2,952 ms, bf16 2,998 ms; 1.5B Q4\_K\_M invalid (server OOM-killed) · [E02](experiments/E02-latency.md)
- 2026-12-22 · E02 run 2 (reference) · d12e73f (harness code unchanged since f099604) · laptop, ollama stopped · median time to suggestion: 0.5B Q4\_K\_M **2,570 ms**, Q8\_0 2,697 ms, bf16 3,017 ms, 1.5B Q4\_K\_M 4,031 ms (swap full) · [E02](experiments/E02-latency.md)
- 2026-12-22 · E03 (post-fix, supersedes 2026-12-20) · 156318f-dirty · workstation 48 GB · distillation 5,366 tok/s (2048×8 sweep) and 5,490 tok/s (474M/day, 30 min), 13.99 GiB reserved; fine-tune 10,246 tok/s (885M/day). bf16-cast study: a cast reverts 100% of code flips for steps·lr ≤ 1e-5 · [E03](experiments/E03-throughput.md), [student.md](student.md)
- 2026-12-23 · Phase 1 full build · e0eb9b1-dirty · workstation (48 GB, 12 GB cgroup) · shards: teacher 501M / distill 1.00B / warmup 2.00B / val 9.1M tokens; mix matches D010 within 0.02 pt; validation 300/300 per split · [data.md](data.md)
