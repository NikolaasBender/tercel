# E02: Laptop latency baseline (time to suggestion in llama.vscode)

- **Status:** done for 3 of 4 models; 1.5B Q4\_K\_M must be re-run (server OOM-killed)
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

2026-12-21, laptop, llama.cpp b13559-6a72ead81, GGUFs from `~/tercel/models/SHA256SUMS`. Before the first run: load 1.34, MemAvailable 3,687 MB, swap already full (`ollama serve` resident). The other models' `meta.json` after loading the model show MemAvailable 4,261 / 4,314 / 3,202 MB (Q8\_0 / bf16 / 1.5B), with swap free 0–1 MB in every run. The summary table came from `python3 -m tercel.eval.latency summarize ../runs/latency/*/requests.jsonl` on the laptop (2026-12-21 06:40 UTC, parent agent). The 95% CI comes from a bootstrap over sessions.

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

Provisional; they will be revisited once the 1.5B run and the replay validation are done.

- **At 0.5B, quantization type barely changes latency in the shipped editor configuration.** Q4\_K\_M, Q8\_0 and bf16 medians are 2.8–3.0 s, with overlapping session-bootstrap CIs. Time to suggestion is dominated by prompt processing: n\_cmpl = 3 without prompt sharing, future requests contending for slot 0, and the suffix recomputed on every keystroke. Matrix-multiply speed during generation matters much less. This bears directly on C04: a ternary student can only win on latency if prompt processing is fast, not just generation.
- **The laptop is memory-starved.** Swap was full in every run, and the 1.5B server was OOM-killed. `meta.json` records the memory state for each run. Re-run all four with the same freed-RAM state before using them as the E12 comparison point.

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
