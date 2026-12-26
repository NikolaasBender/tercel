# E21: Decode-time checks on the E10 600M student

- **Status:** done (2026-12-26, about 11:00–14:50, CPU only; agent DecodeChecks)
- **Phase:** 4 ([plan](../plan.md)); motivated by [distill-efficiency.md](../literature/distill-efficiency.md) answers 2 and 3; [D049](../decisions.md), [D050](../decisions.md)
- **Paper:** failure analysis of the E10 student; the deployment-sampler discussion (C20 neighbourhood)

## Question

Can decoding settings fix the E10 student's loops or silence at no cost? Would teacher-vetoed on-policy distillation (SKD) target the loops?

## Protocol

- **Models:**
  - Student: `runs/e10-tv1/b500/gguf/e10tv1-b500-step36622-600M-tq2_0.gguf` (600M, decayed).
  - Teacher-v1 GGUF.
  - Stock Qwen2.5-Coder-0.5B Q4_K_M.
- **Backend:** CPU, tercel fork `build-cpu`.
  - Greedy baselines were re-run on CPU, because saved CUDA runs don't reproduce there: stock Q4_K_M raw outputs match on only 198/300 block and 242/310 api, the teacher on 287/300 and 301/310.
- **Checks:**
  1. Truncate saved outputs at the first repeated line or 16-token n-gram, then re-score.
  2. DRY at multiplier 0.4 and 0.8 on fast-SAFIM block and api.
  3. Repeat penalty 1.1.
  4. Editor mode at top_k 40 / 10 / 3 and argmax on own-repo, to split model silence from sampler silence. Abstain set C (150 items) measures unwanted suggestions.
  5. On-policy pre-check: the teacher's rank for the student's loop-entry token.
- **Deviations** (the host was shared, load 25–40):
  - Check 4 used 200 own-repo-v2 items, the first 200 of a seeded 400 draw, not all 800.
  - Variants of one item share the prompt prefill (`cache_prompt`). At top_k 40 they reproduce the saved runs: student 198/200 and 150/150, teacher 193/200.
- **Code:** `src/tercel/eval/decode_checks.py` (`truncate`, `safim`, `editor`, `onpolicy`, `tables`). Outputs in `runs/e21/`, report `runs/e21/report.md`.

## Results

| Check | Student 600M | Teacher-v1 | Stock Q4_K_M |
| --- | --- | --- | --- |
| 1. Truncate at first repeated line: fast-SAFIM avg Δ | −0.11 [−0.33, +0.11] | 0 | 0 |
| 1. Truncate at first repeated 16-token n-gram | +0.11 [−0.11, +0.33] | 0 | 0 |
| 2. DRY 0.8, block: Δ pass@1 | +0.33 [0, +1.00] (loops 131 → 62) | −1.00 [−2.67, +0.67] | −1.33 [−3.33, +0.67] |
| 2. DRY 0.8, api: Δ pass@1 | 0 (loops 48 → 18) | −1.29 [−2.58, −0.32] | −2.26 [−4.52, 0] |
| 3. Repeat penalty 1.1, block / api | −0.33 / −0.32 | −2.67 / −3.23 | −4.00 / −3.55 |
| 4. Own-repo suppression, top_k 40 → 10 → 3 → argmax | 31.5 → 16.5 → 10.0 → 7.5% | 4.0 → 3.5 → 1.5 → 0.5% | — |
| 4. Own-repo EM, same settings | 2.5 → 2.5 → 3.0 → 2.5% | 30.0 → 30.0 → 32.0 → 33.5% | — |
| 5. Loop-entry token outside the teacher's top 25 | 1/128 (0.8%, Wilson [0.1, 4.3]) | — | — |

## Reading

- **Truncation:** SAFIM's post-processors already cut most loops: for 88–93 of the 131 student block loops, the scored text is unchanged. Where a cut does change it, the code before the loop is already wrong.
- **DRY and repeat penalty:** they turn loops into other runaway text. Under DRY 0.8, 121/300 student block outputs still hit the 128-token cap, against 136 before. Both settings hurt teacher and stock, so the deployed sampler stays as it is.
- **Silence:** of the student's 63 silent items out of 200, argmax is empty on only 13.
  - The other 50 come from the infill sampler's `3·p_eog·n > p_txt` rule acting on a flat distribution.
  - Lower top_k shows text on 30–49 of those 50, but none is an exact match and one has a correct first line.
  - So own-repo suppression of about 30% splits into **about 6.5% model silence and about 25% sampler silence**. The suggestions it suppresses are wrong anyway.
- **On-policy:**
  - The teacher endorses the student's loop entries: the loop-entry token is the teacher's top-1 on 77/128 items, and the teacher's probability for the loop tokens rises with each copy (0.52 → 0.91). Teacher-v1 decoding the same 131 items loops on only 3.
  - The student leaves the teacher's top-1 at token 1 (median), long before the loop starts at token 25 (median).
  - So a top-25 veto would fire at the loop entry on 1/128 items and earlier on 50/128. **SKD would not target the loops.** The error is early drift, which is what the off-policy recipe fixes in E20 aim at.
