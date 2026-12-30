# Paper outline

**Working title:** *Tercel: BitNet distillation of a 0.5B code model for CPU fill-in-the-middle, on one consumer GPU*

Each section lists where its material comes from, so that writing the paper means assembling existing records rather than reconstructing them from memory.

**Superseded on 2026-12-30 ([D056](../docs/decisions.md)):** the project was wound down before E11–E14 and the ship evals ran, so sections 5 and 7 below have no data. The written result is the technical report [report.md](report.md). This outline is kept as planned.

| Section | Content | Sources |
| --- | --- | --- |
| Abstract | Result against Q4\_K\_M on quality, latency and size | [claims](claims.md) C01–C05 |
| 1 Introduction | Local autocomplete on laptops; ternary weights as an alternative to 4-bit quantization; no open BitDistill code | [plan](../docs/plan.md) scope |
| 2 Related work | BitNet b1.58 and 2B4T, BitDistill, AST-FIM, SAFIM, TQ1\_0/TQ2\_0, onebitllms, the bf16-cast problem | plan references |
| 3 Method | Student surgery (BitLinear, SubLN), losses, chunked KL/CE, relation window, FIM data with abstain examples, export | Phase 3–4 experiment pages, [decisions](../docs/decisions.md) |
| 4 Setup | Hardware (one RTX 3090; XPS 13 7390 CPU), data, baselines, metrics, parity protocol | E01–E04 |
| 5 Results | Main table against bf16, Q8\_0 and Q4\_K\_M; latency; size | E12, E01, E02 |
| 6 Ablations | Teacher fine-tune, AD layer, loss mask, warm-up (Gate 1), 1.5B teacher, export path | E05–E11, E14 |
| 7 Real use | A week in llama.vscode: accept/reject tally | E13 |
| 8 Deviations and negative results | Every change from the pre-registered plan, and every refuted claim | [decisions](../docs/decisions.md), [claims](claims.md) |
| 9 Limitations | 0.5B ceiling with the embedding table at ~28% of parameters; possible SAFIM contamination; a single target CPU | plan risks |
| Artifacts | Trainer (creance), eval harness, upstream PRs, released weights | plan, open-source outputs |
