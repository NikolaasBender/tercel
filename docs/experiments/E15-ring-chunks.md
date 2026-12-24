# E15: llama.vscode ring size (4 / 8 / 16 chunks): latency against quality

- **Status:** done for 0.5B Q4\_K\_M at rings 4 / 8 / 16 (latency and quality) and at rings 2 / 32 (quality, CPU backend; D032). Laptop latency at 2 and 32 is pending: those runs were on the laptop when it went offline on 2026-12-23. The student arms come in Phase 6.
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
  - **Extension to 2 and 32 chunks (D032, 2026-12-23, fixed before running):** `ownrepo-v2-ring2.jsonl` `bb791752…`, `ownrepo-v2-ring32.jsonl` `bcdba199…`, `abstain-v2-ring2.jsonl` `1db51f79…`, `abstain-v2-ring32.jsonl` `2d4f9a21…` (each built twice, identical; same cursors as v2, checked item by item; logs `runs/evalsets-20261223-ring2-32/`). Realized sizes: ring 2 has no other-file chunks (N − 2 = 0), only the 0–2 same-file chunks, so 574 of 800 own-repo items (216 of 400 abstain own) carry no extra context at all; ring 32 holds 30.31 chunks on average (median 39k characters, up to 18,077 tokens of extra context).
  - These arms run on the **CPU** build (the GPU is reserved for Phase 2): 0.5B Q4\_K\_M, 1 slot, 8 threads, `--cache-ram 0`, `editor` mode only (argmax is secondary and would double the ~13 h of CPU time), inside `systemd-run --user --scope -p MemoryMax=8G`. Ring 32 uses `-c 24576`: at `-c 16384` /infill keeps only 15,104 tokens of extra context, which would truncate 117 own-repo and 96 abstain items. Ring 8 is re-run on the CPU as the same-backend reference; the differences are paired against that CPU ring-8 run. Script `runs/e15b-20261223/run.sh`; table `uv run python -m tercel.eval.e01_report e15 --model qwen2.5-coder-0.5b-q4_k_m-cpu --rings 2 8 32`.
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

**Rings 2 and 32 (D032), CPU backend** (upstream `build-cpu`, 1 slot, `--cache-ram 0`, 8 threads, editor mode; ring 32 at `-c 24576`, since its extra context reaches 18,077 tokens). Run by Evals2 (`runs/e15b-20261223/run.sh`), with a same-backend ring-8 reference; analysis by the parent. CPU and GPU ring 8 agree on 605/800 own-repo outputs (EM 24.25 vs 24.00), so each ring is compared only with ring 8 on the same backend.

| Ring | median prompt tokens | own-repo EM | Δ EM vs 8 [95% CI] | suppression | unwanted, abstain own | Δ unwanted own vs 8 [CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 626 | 24.62 | +0.38 [−1.48, +2.23] | 6.00 | 28.50 | −2.50 [−5.75, +0.75] |
| 8 (CPU) | 2,918 | 24.25 | – | 5.38 | 31.00 | – |
| 32 | 12,006 | 25.38 | +1.12 [−0.82, +3.07] | 5.12 | 30.00 | −1.00 [−3.69, +1.69] |

No ring from 2 to 32 differs measurably from 8 on CPU. Ring 16's +2.00 (GPU) is the only interval that excludes 0. Training covers rings 0–8 only (D021), so the student's numbers at 16 and 32 will be extrapolation.

### Latency (laptop, 2026-12-23)

Laptop XPS 13 9310, llama.cpp `6a72ead8` native build, the E02 replay protocol (9 sessions, 3,436 keystrokes, the extension's shipped server flags), with `--ring-n-chunks N`. Ring 8 and ring 4 ran 04:01–05:48 UTC with `ollama` stopped; ring 16 is E02 run 2 (2026-12-22 01:44–03:21 UTC, same laptop state). Summaries come from `python3 -m tercel.eval.latency summarize` on the laptop (parent, about 08:55 UTC); medians with a session-bootstrap 95% CI. The memory sampler (`memlog-e02e15.txt`) gives per-run windows.

| Ring | Model | Main requests | Median time to suggestion (ms) [95% CI] | p90 (ms) | warm / cold median (ms) | Suggestions shown | MemAvailable min / median (MB); load1 median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 0.5B Q4\_K\_M | 272 | **1,667** [1,443, 1,797] | 4,524 | 1,491 / 4,349 | 43 | 6,204 / 7,139; 3.05 |
| 8 | 0.5B Q4\_K\_M | 213 | **2,050** [1,687, 2,410] | 6,206 | 1,707 / 5,670 | 28 | 4,033 / 5,390; 3.17 |
| 16 | 0.5B Q4\_K\_M | 211 | **2,570** [1,789, 3,044] | 7,670 | 2,190 / 6,446 | 27 | 3,579 / 5,011; 3.60 |

The other ring-8 baselines (the E02 reference) are on the E02 page. Each request processes about the same number of new prompt tokens (median 254–256) in every arm, so the savings come from the ring-buffer updates and cache-miss requests, not from the typed suffix. The per-arm memory figures show the laptop had more headroom in the ring-4 run (MemAvailable median 7.1 GB, against 5.0–5.4 GB in the other two). That may account for part of its gain.

## Deviations from protocol

- Quality runs use 1 server slot (D015 measurement in E01) and, for ring 8, `-c 16384 --cache-ram 0` (E01's OOM restart); ring 4 and 16 ran earlier with `-c 65536` and the default host cache. A re-run of ring 16 with the new flags reproduced all 800 own-repo outputs in both modes, so the arms are comparable.
- Realized ring sizes are smaller than nominal (mean 2.31 / 6.31 / 14.31 chunks; see Protocol).

## Takeaways

- **Quality (0.5B Q4\_K\_M only; the student is still to come):** going from 16 to 8 chunks costs 2.0 points of own-repo exact match (95% CI 0.3–3.7, 48 discordant of 800). Going from 8 to 4 costs nothing measurable (+0.4, CI −1.0 to +1.8). Unwanted suggestions on abstain positions don't change detectably with ring size (−2.5 and −2.3 points, both CIs include 0). So the quality price of D021's 8-chunk preset is about 2 points of EM against the default 16, and on this evidence 4 chunks would cost no more than 8; the latency arms decide whether 4 is worth it.
- **Latency (0.5B Q4\_K\_M):** median time to suggestion 2,570 → 2,050 → 1,667 ms for 16 → 8 → 4 chunks (−20%, then a further −19%). p90 falls from 7.7 to 6.2 to 4.5 s. Ring 4 also showed 43 suggestions, against 28 and 27, because fewer requests were cancelled by the next keystroke.
- **The trade:** going from 16 to 8 chunks buys 0.5 s at the median for 2.0 EM points. Going from 8 to 4 buys another 0.38 s at no measurable quality cost on this model (EM +0.4, CI −1.0 to +1.8; unwanted −2.5, CI −5.2 to +0.2). On this evidence **ring 4 is a better preset than ring 8 for the 0.5B baseline**. It isn't yet known for the student, and the ring-4 run had more free memory on the laptop. Whether to change the D021 preset is a decision for Nick; the student arms (Phase 6) re-test it.
- The ring roughly doubles the median prompt at each step (1.4k → 2.9k → 5.9k tokens), which is the cost the latency arms measure.

## Launch (laptop)

Sync `src/tercel` to the laptop first. Then move the as-shipped E02 run 2 directories under `ring16/`, and run:

```bash
rsync -a --exclude __pycache__ src/tercel/ nick@100.100.56.103:tercel/src/tercel/
ssh nick@100.100.56.103 'cd ~/tercel/runs/latency && mkdir -p ring16 && mv qwen2.5-coder-* memlog.txt run_all.log ring16/'
ssh -f nick@100.100.56.103 'nohup bash -c "RING=8 bash ~/tercel/src/tercel/eval/latency_run_all.sh && RING=4 MODELS=qwen2.5-coder-0.5b-q4_k_m bash ~/tercel/src/tercel/eval/latency_run_all.sh" > ~/tercel/runs/latency/run_all-e02e15.log 2>&1 < /dev/null &'
```
