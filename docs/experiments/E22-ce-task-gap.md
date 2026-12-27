# E22: Why lower val CE didn't raise SAFIM (teacher-forced breakdown)

- **Status:** done (2026-12-27; agent CETaskGap; CPU only)
- **Phase:** 4; [D051](../decisions.md), [D052](../decisions.md)
- **Paper:** evaluation-methodology section (which training-time metric predicts FIM task accuracy for a capacity-limited ternary student)

## Question

Why did E20's SI arm improve FIM val CE (2.33 vs E10 600M 2.49) while its fast SAFIM fell (1.66 vs 4.40)? Which cheap metric predicts SAFIM?

## Protocol

- **Code:** `src/tercel/eval/ce_breakdown.py` (tests `tests/test_ce_breakdown.py`). Outputs in `runs/e22/` (`report.md`, `tables.md`, `summary.json`, `screen.jsonl`).
- **Item sets:**
  - `val`: 160 seeded FIM rows from `data/shards/val` (LOSS targets).
  - `safim`: 450 fast-SAFIM infill items (150 each of block/control/api). The exact llama-server `/infill` prompt was checked against the server's `tokens_evaluated` on all 450, with the gold middle + EOT teacher-forced.
- **Models** (PyTorch fake-quant exports and the teacher, fp32 CPU): teacher-v1, E10 300M/600M, E20 SI 50M, LR 50M, CB 25M, and the E20 confirmation exports at 50/100/150M.
- **Metrics:**
  - Per position: CE, argmax = gold, p(EOG), entropy, KL(T‖S) (teacher top-512 + tail).
  - Split by teacher-confidence bin, token class (regex lexer) and position.
  - Proxies: TF top1, first-token / first-content-token top1, prefix run, first-line exact.
- **Validity check:** greedy llama.cpp generations start with the TF-correct gold prefix on 99.1–99.6% of items. Empty outputs agree with "first argmax ∈ EOG" on 99.8%.

## Results

| Model | val CE | val top1 | SAFIM-TF top1 | First-content-token top1 (SAFIM) | Measured fast SAFIM |
| --- | --- | --- | --- | --- | --- |
| teacher-v1 | 0.747 | 0.821 | — | 0.716 | 42.82 (CPU) |
| E10 300M | 2.725 | 0.574 | 0.510 | — | 2.73 |
| E10 600M | 2.581 | 0.612 | 0.553 | 0.327 | 4.40 |
| E20 SI 50M | 2.410 | 0.564 | 0.482 | 0.167 | 1.66 |
| E20 LR 50M | 3.758 | 0.376 | 0.333 | — | — (first argmax is EOG on 57% of items) |
| E20 CB 25M | 2.541 | 0.536 | 0.449 | — | — |
| E20 confirmation 50M / 100M / 150M | — | — | 0.477 / 0.530 / 0.552 | — | — |

- **Where SI's CE gain went:** SI is wrong more often (43.6% vs 38.8% of val positions) but by about 1 nat less per miss (CE when wrong: 5.01 vs 5.96).
  - The gain sits in tokens the teacher itself finds hard (p < 0.5): literals and identifiers.
  - top1 is lower in every class; the largest drops are the end token, keywords and the first token.
  - Mean CE and argmax accuracy move in opposite directions.
- **Which proxy predicts SAFIM:** every argmax-based teacher-forced proxy orders the three measured students correctly (SI < E10 300M < E10 600M). Mean CE, KL and entropy order them wrongly. With three points this is descriptive.
- **Confirmation run:** at 150M it ties E10 600M on SAFIM-TF top1 (−0.001 [−0.010, +0.009]), on the same data and schedule. That is about **4× token efficiency in argmax terms**, against about 12× in CE terms.
  - At 50M, 88 of 97 first-token misses on block are indentation width only.

## Takeaways

- **Screening metric:** select checkpoints and recipes by TF top1, not val CE.
- **Recipe changes:** E20's τ = 1 forward-KL recipe mostly made the student better hedged on hard tokens, not more often right. The objective, not only the token budget, should now be tuned for argmax accuracy (E23).
- **Caveat:** SI and E10 differ in data and schedule. The confirmation-vs-E10 comparison is the controlled one.
