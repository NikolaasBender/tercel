# tercel notebook

Start here.

| Page | What it holds |
| --- | --- |
| [plan.md](plan.md) | The frozen plan of record, v1 (2026-12-20). Treat it as the pre-registration. |
| [decisions.md](decisions.md) | Every decision and every deviation from the plan, numbered D001… |
| [journal/](journal/) | One file per working day; sub-agent work logs are in [journal/worklogs/](journal/worklogs/). |
| [experiments/experiments-index.md](experiments/experiments-index.md) | Experiment queue E01…, with status. |
| [results-log.md](results-log.md) | One line per finished run. |
| [after-ram-fix.md](after-ram-fix.md) | Everything to regenerate once the workstation RAM is fixed. |
| [../paper/claims.md](../paper/claims.md) | Claims the paper might make, each with its evidence and status. |
| [../paper/outline.md](../paper/outline.md) | Paper sections and where each one's material comes from. |

## Subsystems

| Page | Subsystem |
| --- | --- |
| [runbook.md](runbook.md) | llama.cpp builds on both machines; `scripts/llama.sh` |
| [llama-cpp-design.md](llama-cpp-design.md) | Qwen2 + SubLN + ternary in llama.cpp: design options for upstream |
| [student.md](student.md) | BitLinear, SubLN surgery, ternary-v1 export, losses |
| [infill-format.md](infill-format.md) | What llama.vscode sends and what llama-server builds from it |
| [data.md](data.md) | Data card: corpus, filters, FIM settings, shards |
| [eval-safim.md](eval-safim.md) | SAFIM on llama-server |
| [eval-sets.md](eval-sets.md) | Real-FIM-Eval, own-repo, abstain, latency replay |

## Where things stand

- **2026-12-20:** project set up; nothing measured yet. Next: Phase 0 (eval harness, baselines, inference spike, parity) and Phase 1 (data), in parallel.
- **2026-12-21:**
  - Phase 0 and 1 code is built and tested.
  - The laptop serves a ternary Qwen2 + SubLN student through `/infill` (249.6 MB, 89.5 tok/s decode), which is the serving half of Gate 0.
  - Laptop latency baselines (E02, run 2 with ollama stopped): 2.57 s median for 0.5B Q4\_K\_M, 2.70 s for Q8\_0, 3.02 s for bf16, 4.03 s for 1.5B Q4\_K\_M.
  - **The workstation's RAM is faulty** ([D012](decisions.md#d012-artifact-integrity-checks-after-silent-bit-flips-on-the-workstation)), so SAFIM baselines, parity, the full data build and training all wait for the fix ([after-ram-fix.md](after-ram-fix.md)).
- **2026-12-22:**
  - **The bad DIMM is found and removed** (D022, D023); the workstation now has 48 GB.
  - Regeneration of every pre-fix result is under way, following [after-ram-fix.md](after-ram-fix.md).
  - **E03 is done:** distillation fits in 13.99 GiB and runs at 474M tokens/day. Claims C07 and C12 are supported.
  - **New findings:**
    - Batched llama-server serving isn't deterministic under greedy decoding (D027, C16).
    - The HF tokenizer's NFC normalization doesn't match llama.cpp (D024).
  - **Still running:** the Gate 0 parity runs (an early smoke test points to a fail; see D026), the E01 baselines, and the full data build.
