# E02: Laptop latency baseline (time to suggestion in llama.vscode)

- **Status:** done. Run 3, with the tercel preset of 8 ring chunks (D021), is the reference. Runs 2 (16 chunks, as shipped) and 1 are kept below. Still open: checking the replay against the real capture's trigger behaviour.
- **Phase:** 0 ([plan](../plan.md))
- **Paper:** success criterion "median time to suggestion in llama.vscode: equal or lower" (latency claim)

## Question

How long does a llama.vscode completion request take on the XPS 13 9310's CPU for each baseline model? The student must match the Q4\_K\_M 0.5B median.

## Protocol (fix before running)

Fixed 2026-12-20, before any laptop measurement.

- **Hypothesis / expected result:** latency grows with weight bytes read per token, so Q4\_K\_M 0.5B < Q8\_0 0.5B < bf16 0.5B. The 1.5B Q4\_K\_M is slowest, at about 2–3× the 0.5B Q4\_K\_M (estimate). Prompt processing of the uncached tail dominates when the user jumps to a new place. Generation (≤ 128 tokens, cut by `t_max_predict_ms = 500` at the next newline) dominates while typing.
- **Model(s):** the four baseline GGUFs built by the SAFIM harness and listed in `data/gguf/MANIFEST.json` with their sha256 values: `qwen2.5-coder-0.5b-{bf16,q8_0,q4_k_m}.gguf` and `qwen2.5-coder-1.5b-q4_k_m.gguf`. They are copied to the laptop at `~/tercel/models/`, and the sha256 is checked there.
- **Runtime:** upstream llama.cpp `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (build 13559), laptop build `~/tercel/third_party/llama.cpp/build/bin/llama-server` (GGML_NATIVE, AVX-512, gcc 13.3).
  - Server flags are llama.vscode's completion preset: `-ub 1024 -b 1024 --ctx-size 0 --cache-reuse 256 --host 127.0.0.1 --port 8012`. That means 32,768 context, 4 auto slots with unified KV, and default threads.
  - The preset's `-dt 0.1` is **omitted**: this build rejects it (`error: invalid argument: -dt`, checked 2026-12-20).
- **Client:** the llama.vscode v0.0.82 request logic, replayed by `src/tercel/eval/latency.py` (stdlib-only, run with the laptop's `python3`). It mirrors these parts of the extension ([eval-sets.md](../eval-sets.md#latency-replay-e02)):
  - one provider invocation per keystroke, where a new keystroke cancels the previous one;
  - serialized requests, with a 150 ms poll while one is in progress;
  - the skip when the rest of the line is longer than 8 characters;
  - the 250-key client LRU cache with typed-ahead matching;
  - future-suggestion requests;
  - the ring buffer: chunk picks on large cursor moves, on save and on arrival; one chunk per second after 3 s idle, each followed by a `n_predict: 0` warm-up request.
  
  Request bodies come from `tercel.infill_format.request_from_context` with the extension's defaults: `n_cmpl 3`, `top_k 40`, `top_p 0.99`, `samplers [top_k, top_p, infill]`, `n_predict 128`, `t_max_prompt_ms 500`, `t_max_predict_ms 500`, `cache_prompt true`, `id_slot 0`, `n_indent`.
- **Sessions:** `configs/eval_sets_latency_sessions.json` (spec; the private text is `evals/own-repo/latency-sessions-v1.json`, sha256 `7ec067cd4f9cdf64c9d6237351461f8770fb8eb6e52061bdf2ec0205aa31d4da`). Nine sessions, one per own repo, files of 120–2,000 lines.
  - Each session starts with a ring of up to 14 chunks from other files of the repo, plus one warm-up request.
  - Three episodes per session. In each, the cursor jumps to a block of 2–6 lines (40–350 characters), the block is deleted, and the user retypes it after a 2 s pause.
  - Typing pace: lognormal inter-key delay (median 148 ms), 0.6–1.5 s after Enter (Enter plus auto-indent is one keystroke), and an extra 1.5–4 s pause on 3% of keys. The user then saves.
  - Totals: 3,436 keystrokes, 15.6 min of typing per model. The keystroke schedule is identical for every model; the request sequence depends on the model (client-cache hits, response times), as in the editor.
- **Metric:** **time to suggestion** = wall time from sending a main `/infill` request to receiving its full response (`rtt_ms`), over all main requests that returned without error. We report the **median** (decides the criterion) and the p90.
  - Secondary: keystroke-to-displayed-suggestion for responses not superseded by a newer keystroke; request, cache-hit and cancellation counts; server `prompt_n`, `cache_n`, `predicted_n` and the matching ms.
  - Future and warm-up requests are logged but not counted in time to suggestion.
- **Conditions:** each model runs under `flock ~/tercel/laptop.lock`, one model at a time, laptop otherwise idle (no other heavy user processes; the lid and session are left as Nick has them). `meta.json` records `/proc/loadavg` and `MemAvailable` before the run, after model load and after the run, plus the CPU governor. Models run in the order 0.5B Q4\_K\_M, Q8\_0, bf16, 1.5B Q4\_K\_M.
- **Budget:** about 20 min of laptop time per model, about 1.5 h in total.

## Environment

| Field | Value |
| --- | --- |
| Date started | 2026-12-21 04:28 UTC (driver); first model 04:33 UTC |
| Git commit | `f099604` (dirty: the harness files were uncommitted, synced to the laptop with rsync) |
| Machine | XPS 13 9310 (i7-1185G7, 4C/8T, 15 GB RAM, Ubuntu 24.04) |
| llama.cpp commit | `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (build 13559), laptop native build |
| Command | `flock ~/tercel/laptop.lock python3 -m tercel.eval.latency laptop-run --bin ~/tercel/third_party/llama.cpp/build/bin/llama-server --model ~/tercel/models/<gguf> --name <name> --sessions ~/tercel/evals/own-repo/latency-sessions-v1.json --out ~/tercel/runs/latency/<name>` (cwd `~/tercel/src`) |
| Run dir | laptop `~/tercel/runs/latency/<name>/` (`requests.jsonl`, `meta.json`, `server.log`), copied to workstation `runs/latency/` |

## Results

### Run 3 (reference, tercel preset, 8 ring chunks): 2026-12-23 04:01–05:28 UTC

Same laptop, build, GGUFs and sessions as run 2; `sha256sum -c SHA256SUMS` passed. `ollama` was inactive. At the start MemAvailable was 7.6 GB and swap held 3.4 GB. The only protocol change is `--ring-n-chunks 8` ([D021](../decisions.md#d021-tercel-editor-preset-8-ring-chunks-4096-token-training-sequences)); each session's starting ring is trimmed to its newest 8 chunks. The memory sampler `memlog-e02e15.txt` gives per-run windows. Summaries come from `summarize` on the laptop (parent, 2026-12-23).

| Model | Main requests | Errors | Median time to suggestion (ms) [95% CI] | p90 (ms) | warm / cold median (ms) | Shown | MemAvailable min / median (MB); load1 median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5B Q4\_K\_M | 213 | 0 | **2,050** [1,687, 2,410] | 6,206 | 1,707 / 5,670 | 28 | 4,033 / 5,390; 3.17 |
| 0.5B Q8\_0 | 223 | 0 | **2,086** [1,703, 2,400] | 6,168 | 1,708 / 5,525 | 26 | 4,071 / 5,632; 3.30 |
| 0.5B bf16 | 222 | 0 | **2,232** [1,869, 2,492] | 6,297 | 1,957 / 5,923 | 24 | 4,096 / 5,589; 3.47 |
| 1.5B Q4\_K\_M | 163 | 0 | **3,377** [2,529, 4,497] | 12,527 | 3,093 / 11,660 | 13 | **944** / 2,940; 3.87 |

At 8 chunks every 0.5B variant is 0.5–0.8 s faster at the median than at 16 (run 2), and p90 drops from 7.7–12.3 s to about 6.2 s. The 1.5B again ran with swap full and MemAvailable down to 944 MB. The ring-size comparison for Q4\_K\_M, including 4 chunks, is in [E15](E15-ring-chunks.md).

### Run 2 (16 chunks, as shipped): 2026-12-22 01:44–03:21 UTC, `ollama` stopped

Laptop, same build, GGUFs and sessions as run 1; `sha256sum -c SHA256SUMS` passed before the run. The only change was the laptop state: Nick stopped the `ollama` systemd service. Swap could not be cleared without sudo and started at 3.2 GB used. A `qemu-system-x86` VM (1.6 GB RSS), Firefox and claude-desktop were still resident.

A 10-second sampler wrote `~/tercel/runs/latency/memlog.txt` (MemAvailable, swap used, load average). Its readings per model window are in the last column of the table below.

Load around 4 is the server itself, which uses the default thread count on 4 cores. No OOM kill appears in the laptop's `journalctl -k` for this run. The table came from `summarize` on the laptop, run by the parent at 2026-12-22 03:22 UTC; the 95% CI is a bootstrap over sessions.

| Model | Main requests | Errors | Time to suggestion, median (ms) | median 95% CI | p90 (ms) | warm / cold median (ms) | Shown | Memory during run (MemAvailable min / median MB; swap max MB; load1 median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5B Q4\_K\_M | 211 | 0 | **2,570** | 1,789–3,044 | 7,670 | 2,190 / 6,446 | 27 | 3,579 / 5,011; 3,219; 3.60 |
| 0.5B Q8\_0 | 192 | 0 | **2,697** | 2,365–3,102 | 8,461 | 2,348 / 7,497 | 23 | 3,637 / 5,310; 3,216; 3.65 |
| 0.5B bf16 | 167 | 0 | **3,017** | 2,744–3,204 | 12,315 | 2,699 / 8,267 | 21 | 3,862 / 5,353; 3,227; 3.99 |
| 1.5B Q4\_K\_M | 118 | 0 | **4,031** | 3,132–6,822 | 20,744 | 3,504 / 17,059 | 11 | **582** / 2,863; **4,095 (swap full)**; 4.03 |

The 1.5B run finished without errors, but under heavy memory pressure: MemAvailable dropped to 582 MB and swap filled. Its tail (p90 20.7 s) probably includes paging, so treat it as an upper bound on what this laptop can do.

The number of main requests differs between runs and between models (run 1 had 187 for Q4\_K\_M). The replay cancels in-flight requests when a new keystroke arrives, just as the editor does, so a faster server answers more requests.

### Run 1 (superseded): 2026-12-21 04:33–06:12 UTC, `ollama` resident

Laptop, llama.cpp b13559-6a72ead81, GGUFs from `~/tercel/models/SHA256SUMS`. Before the first run: load 1.34, MemAvailable 3,687 MB, swap already full (`ollama serve` resident). The other models' `meta.json` after loading the model show MemAvailable 4,261 / 4,314 / 3,202 MB (Q8\_0 / bf16 / 1.5B), with swap free 0–1 MB in every run. The summary table came from `python3 -m tercel.eval.latency summarize ../runs/latency/*/requests.jsonl` on the laptop (2026-12-21 06:40 UTC, parent agent). The 95% CI comes from a bootstrap over sessions. Run directories were moved to `~/tercel/runs/latency-2026-12-21a/`.

| Model | Main requests | Errors | Time to suggestion, median (ms) | median 95% CI | p90 (ms) | warm / cold median (ms) | Suggestions shown | Run dir (laptop) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5B Q4\_K\_M | 187 | 0 | **2,800** | 2,376–3,165 | 9,733 | 2,509 / 9,674 | 22 | `~/tercel/runs/latency/qwen2.5-coder-0.5b-q4_k_m/` |
| 0.5B Q8\_0 | 176 | 0 | **2,952** | 2,564–3,386 | 10,256 | 2,693 / 8,319 | 20 | `…/qwen2.5-coder-0.5b-q8_0/` |
| 0.5B bf16 | 185 | 0 | **2,998** | 2,453–3,290 | 9,528 | 2,728 / 8,172 | 19 | `…/qwen2.5-coder-0.5b-bf16/` |
| 1.5B Q4\_K\_M | 97 | **86** | (invalid) 5,894 | 4,830–7,797 | 24,859 | 4,724 / 19,051 | 9 | `…/qwen2.5-coder-1.5b-q4_k_m/` |

**The 1.5B run is invalid.** The laptop kernel OOM-killed `llama-server` at 01:12:08 EST (`anon-rss 7,848,352 kB`; the laptop's `journalctl -k`), and the replay's next 86 requests got `ConnectionRefusedError`. The preset's `-c 0` (full 32k context) with several slots, combined with swap already full, didn't fit. Re-run it after freeing RAM: stop `ollama serve` and close other apps.

Diagnosis from the Q4\_K\_M server log (details in the [EvalSets worklog](../journal/worklogs/2026-12-20-EvalSets.md), Section 10):

- With `--cache-reuse` set, llama-server disables prompt sharing between slots. llama.vscode's default `n_cmpl: 3` therefore evaluates each prompt three times.
- Future-suggestion requests share `id_slot 0` with the main requests. Main requests that overlapped a future or warm-up request had a median of 7,156 ms (n = 54); those that didn't had a median of 2,403 ms (n = 133).
- Each keystroke changes `prompt`, so the suffix that follows it (about 170–260 tokens) is recomputed every time.

## Deviations from protocol

- `-dt 0.1` dropped from the preset (see Runtime).

## Takeaways

Provisional until the replay is checked against the real capture.

- **At 0.5B, quantization type changes latency only modestly in the shipped editor configuration.** Run 2 medians are 2.57 s (Q4\_K\_M), 2.70 s (Q8\_0) and 3.02 s (bf16). Run 1 gave 2.80, 2.95 and 3.00 s. The order Q4\_K\_M < Q8\_0 < bf16 held in both runs, but every pair of session-bootstrap CIs overlaps. Prompt processing dominates time to suggestion: n\_cmpl = 3 without prompt sharing, future requests contending for slot 0, and the suffix recomputed on every keystroke. Matrix-multiply speed during generation matters much less. For C04, the student has to win on prompt processing, not just generation.
- **Run 2 was faster for Q4\_K\_M** (median 2.80 → 2.57 s, p90 9.7 → 7.7 s). Q8\_0 improved less and bf16 not at all. That fits the laptop's memory state mattering, but the CIs overlap, so two runs can't separate it from run-to-run noise. For E12, run baseline and student back to back in the same recorded state (ollama stopped, same apps resident, `meta.json` plus `memlog.txt`) rather than comparing against these numbers.
- **1.5B Q4\_K\_M takes 4.0 s median and doesn't fit comfortably** alongside a normal desktop under the shipped preset (`-c 0`, 4 slots × 32k context, unified KV). In run 1 it was OOM-killed; in run 2 it ran with swap full.
- **The reference for the success criterion:** 0.5B Q4\_K\_M at **2,050 ms median** with the tercel preset (run 3, 8 chunks). As shipped (16 chunks, run 2) it was 2,570 ms. E12 compares baseline and student at the same preset, back to back.

## Validating the replay against the real extension (manual, Nick)

The replay is a model of the extension. These steps check it against llama.vscode v0.0.82, which is installed on the laptop (`code --install-extension ggml-org.llama-vscode`, done 2026-12-20). The check takes about 10 minutes:

1. On the laptop, take the lock and start the server with verbose logging, with the same model and flags as the replay:
   ```bash
   flock ~/tercel/laptop.lock ~/tercel/third_party/llama.cpp/build/bin/llama-server \
     -m ~/tercel/models/qwen2.5-coder-0.5b-q4_k_m.gguf --host 127.0.0.1 --port 8012 \
     -ub 1024 -b 1024 --ctx-size 0 --cache-reuse 256 --verbose 2>&1 | tee ~/tercel/runs/latency/manual-$(date +%F).log
   ```
2. In VS Code, open settings (JSON). Set `"llama-vscode.endpoint": "http://127.0.0.1:8012"` and leave the other llama-vscode settings at their defaults. If the extension asks to select an env or model, choose the custom endpoint; don't let it launch its own server. In the Output panel select "llama-vscode" to see its log.
3. Open a Python file from one of your repos (not tercel). For about 5 minutes, code normally: type a few new lines in two or three places far apart (more than 32 lines), accept a few suggestions with Tab, and save a couple of times.
4. Stop the server (Ctrl-C) and copy the log to the workstation: `scp nick@100.100.56.103:~/tercel/runs/latency/manual-*.log runs/latency/`.
5. Hand the log to an agent, which compares it with a replay run: the request mix (main / future / warm-up), body fields (`n_cmpl`, `samplers`, `t_max_*`, `input_extra` sizes), `cache_n` versus `prompt_n` per request, and request spacing while typing. In particular, check whether VS Code invokes the provider on **cursor moves** as well as keystrokes; the replay assumes keystrokes only.
6. Optional: run `python3 -m tercel.eval.latency summarize` on a replay of the same model for side-by-side medians. The extension's status bar also shows the server's prompt and predict times per suggestion.
