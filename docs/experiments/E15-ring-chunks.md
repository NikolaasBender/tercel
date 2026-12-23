# E15: llama.vscode ring size (4 / 8 / 16 chunks): latency against quality

- **Status:** ready to run. The latency arms need the laptop, which has been offline on Tailscale since about 09:00 EST on 2026-12-22. Quality arms: sets built and verified (2026-12-22); the runs are queued in `runs/e01-20261222/queue.sh` right after 0.5B Q4_K_M's E01 runs (progress: `runs/e01-20261222/progress.txt`; tables: `uv run python -m tercel.eval.e01_report e15`).
- **Phase:** 0 (latency), then 6 (student)
- **Paper:** [C15](../../paper/claims.md#c15), [D021](../decisions.md#d021-tercel-editor-preset-8-ring-chunks-4096-token-training-sequences)

## Question

How much latency does a smaller llama.vscode ring buffer (`ring_n_chunks`) save, and how much FIM quality does it cost? The answer decides whether tercel's preset of 8 chunks (D021) is a good trade, and whether 4 would be better.

## Protocol (fixed 2026-12-22, before running)

- **Hypothesis:** latency falls as the ring shrinks, because prompt processing dominates (E02). Quality on own-repo items, which carry cross-file context, falls a little from 16 to 8 and more at 4. SAFIM doesn't use extra context and isn't affected.
- **Models:**
  - Latency: 0.5B Q4\_K\_M at 4, 8 and 16 chunks; all four baselines at 8 (that run is the E02 reference).
  - Quality: 0.5B Q4\_K\_M on the own-repo set and the abstain set at 4, 8 and 16 chunks. Later, the student at 8 and 16.
- **Latency setup:**
  - The E02 replay protocol, unchanged except `--ring-n-chunks N`.
  - Sessions `latency-sessions-v1.json` (sha `7ec067cd…`). Each session's starting ring is trimmed to its newest N chunks.
  - Run directories: laptop `~/tercel/runs/latency/ring<N>/<model>/`. Ring 16 is E02 run 2 (2026-12-22 01:44–03:21 UTC).
  - A memory and load sampler writes `~/tercel/runs/latency/memlog-e02e15.txt`.
- **Quality setup:** own-repo and abstain items rebuilt with `ring_chunks` 4, 8 and 16 from the same seed, so the cursors match and only the extra context differs. Workstation only, after the RAM fix.
  - Sets (built 2026-12-22, each twice with identical sha256; [Evals2 worklog](../journal/worklogs/2026-12-22-Evals2.md)): `ownrepo-v2-ring4.jsonl` `a9c97eb3…`, `ownrepo-v2.jsonl` (ring 8) `aedbe25a…`, `ownrepo-v2-ring16.jsonl` `45d3b50f…` (= v1); `abstain-v2-ring4.jsonl` `6b3f4182…`, `abstain-v2.jsonl` `ca26bd05…`, `abstain-v2-ring16.jsonl` `8a532de2…` (= v1). The 400 public abstain items have no extra context and are the same in every arm.
  - Every non-chunk field is identical across the three arms, item by item. Each ring of size N holds N − 2 chunks from other files plus 0–2 from the same file, so the realized size is smaller: own-repo means 2.31 / 6.31 / 14.31 chunks (median 2.9k / 8.3k / 18.9k characters of extra context).
  - The other-file chunks are nested: for all 800 own-repo items, ring 4's are the first 2 of ring 8's 6, which are the first 6 of ring 16's 14 (same per-item RNG). The 0–2 same-file chunks are drawn after them, so they can differ between arms: identical in all three arms for 670 of 800 items (including items without any).
  - Commands: `uv run python -m tercel.eval.ownrepo run --model data/gguf/qwen2.5-coder-0.5b-q4_k_m.gguf --name qwen2.5-coder-0.5b-q4_k_m --ring-chunks N` (and `tercel.eval.abstain`); ring 8 is the E01 run. Tables: `uv run python -m tercel.eval.e01_report e15`.
- **Metric:** median time to suggestion with a session-bootstrap CI; own-repo exact match (editor mode); unwanted-suggestion rate.
- **Budget:** latency about 25 min per model and setting. Quality about 3 × 800 + 3 × 800 items per model.

## Environment

| Field | Value |
| --- | --- |
| Date started | 2026-12-22 (latency) |
| Git commit | uncommitted at launch; recorded in each run's `meta.json` (`vscode_cfg`) |
| Machine | laptop XPS 13 9310; workstation for quality, after the fix |
| llama.cpp commit | `6a72ead8`, laptop native build |

## Results

### Quality (workstation, 2026-12-22/23)

0.5B Q4\_K\_M (`64866e4e…`), CUDA build `6a72ead81` b13559, `-np 1` (D015), `editor` decoding (argmax EM in brackets); 800 own-repo items, 800 abstain items (400 own with the ring, 400 public without). Runs: `runs/{ownrepo,abstain}/qwen2.5-coder-0.5b-q4_k_m-ring{4,16}-full/` (2026-12-22 23:40–00:02 UTC) and `…-full/` for ring 8 (2026-12-23 01:24–01:38 UTC). Table: `uv run python -m tercel.eval.e01_report e15`. 95% Wilson intervals.

| Ring | Own-repo EM strict | EM normalized | Suppression | Unwanted, abstain own | Unwanted, abstain all | median prompt tokens (own-repo) |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 24.38 [21.5, 27.5] (23.75) | 24.38 [21.5, 27.5] | 5.25 [3.9, 7.0] | 29.75 [25.5, 34.4] | 28.38 [25.4, 31.6] | 1,412 |
| 8 | 24.00 [21.2, 27.1] (24.25) | 24.00 [21.2, 27.1] | 5.62 [4.2, 7.4] | 32.25 [27.9, 37.0] | 29.62 [26.6, 32.9] | 2,918 |
| 16 | 26.00 [23.1, 29.1] (25.25) | 26.00 [23.1, 29.1] | 4.75 [3.5, 6.5] | 30.00 [25.7, 34.7] | 28.50 [25.5, 31.7] | 5,902 |

Paired differences against ring 8 (same items; points with a paired-SE 95% interval; discordant items):

| Ring | Δ own-repo EM strict | Δ unwanted (abstain own) |
| --- | --- | --- |
| 4 − 8 | +0.38 [−1.03, +1.78], 33 discordant | −2.50 [−5.18, +0.18], 30 discordant |
| 16 − 8 | +2.00 [+0.31, +3.69], 48 discordant | −2.25 [−5.14, +0.64], 35 discordant |

The public abstain items carry no ring, so the "abstain all" differences come only from the own half.

### Latency

Not run (laptop offline).

## Deviations from protocol

- Quality runs use 1 server slot (D015 measurement in E01) and, for ring 8, `-c 16384 --cache-ram 0` (E01's OOM restart); ring 4 and 16 ran earlier with `-c 65536` and the default host cache. A re-run of ring 16 with the new flags reproduced all 800 own-repo outputs in both modes, so the arms are comparable.
- Realized ring sizes are smaller than nominal (mean 2.31 / 6.31 / 14.31 chunks; see Protocol).

## Takeaways

- **Quality (0.5B Q4\_K\_M only; the student is still to come):** going from 16 to 8 chunks costs 2.0 points of own-repo exact match (95% CI 0.3–3.7, 48 discordant of 800). Going from 8 to 4 costs nothing measurable (+0.4, CI −1.0 to +1.8). Unwanted suggestions on abstain positions don't change detectably with ring size (−2.5 and −2.3 points, both CIs include 0). So the quality price of D021's 8-chunk preset is about 2 points of EM against the default 16, and on this evidence 4 chunks would cost no more than 8; the latency arms decide whether 4 is worth it.
- The ring roughly doubles the median prompt at each step (1.4k → 2.9k → 5.9k tokens), which is the cost the latency arms measure.

## Launch (laptop)

Sync `src/tercel` to the laptop first. Then move the as-shipped E02 run 2 directories under `ring16/`, and run:

```bash
rsync -a --exclude __pycache__ src/tercel/ nick@100.100.56.103:tercel/src/tercel/
ssh nick@100.100.56.103 'cd ~/tercel/runs/latency && mkdir -p ring16 && mv qwen2.5-coder-* memlog.txt run_all.log ring16/'
ssh -f nick@100.100.56.103 'nohup bash -c "RING=8 bash ~/tercel/src/tercel/eval/latency_run_all.sh && RING=4 MODELS=qwen2.5-coder-0.5b-q4_k_m bash ~/tercel/src/tercel/eval/latency_run_all.sh" > ~/tercel/runs/latency/run_all-e02e15.log 2>&1 < /dev/null &'
```
