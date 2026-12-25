# The `/infill` format: llama.vscode request and llama-server prompt

This page specifies what the deployed system actually feeds the model, because every FIM training example, the own-repo eval set and the latency replay are built to match it. Code: [`src/tercel/infill_format.py`](../src/tercel/infill_format.py) (contract C4). Verification: [`src/tercel/data/verify_infill.py`](../src/tercel/data/verify_infill.py), [`tests/test_infill_format.py`](../tests/test_infill_format.py).

Sources, read on 2026-12-20:

| Component | Repo | Commit | Files |
| --- | --- | --- | --- |
| llama.vscode | ggml-org/llama.vscode | `83f2c0262e764756e1fc57100914fb364e89ebb4` (v0.0.82) | `src/completion.ts`, `src/llama-server.ts`, `src/extra-context.ts`, `src/utils.ts`, `src/architect.ts`, `package.json` |
| llama-server | ggml-org/llama.cpp | `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (the pin in `configs/llama.env`) | `tools/server/server-common.cpp` (`format_prompt_infill`), `tools/server/server-context.cpp` (`post_infill`), `common/arg.cpp` (FIM presets), `conversion/base.py` (`does_token_look_special`) |

## 1. What llama.vscode sends

`vscode_request(text_before_cursor, text_after_cursor, extra_chunks)` reproduces `createRequestPayload(false, …)` with the effective defaults (the `package.json` setting defaults, which override the class-field defaults when the extension loads):

```json
{
  "id_slot": 0,
  "input_prefix": "<up to 256 lines above the cursor line, joined with \\n> + \\n",
  "input_suffix": "<rest of cursor line> + \\n + <up to 64 lines below, joined> + \\n",
  "input_extra": [{"text": "...", "time": 1734750000000, "filename": "/abs/path/file.py"}],
  "prompt": "<cursor-line text before the cursor, or \"\" if it is only spaces/tabs>",
  "n_predict": 128,
  "n_cmpl": 3,
  "top_k": 40, "top_p": 0.99, "stream": false,
  "samplers": ["top_k", "top_p", "infill"],
  "cache_prompt": true,
  "n_indent": 4,
  "t_max_prompt_ms": 500,
  "t_max_predict_ms": 500
}
```

Details that matter for training data:

- **The current line is split.** Its text before the cursor goes into `prompt`, which the server appends *after* the prefix tokens (tokenized separately). Its rest starts `input_suffix`.
- **Whitespace-only line prefix.** When the cursor line before the cursor is only spaces/tabs, `prompt` is `""` and that indentation is sent nowhere. The model has to produce it, and the extension then strips up to that many leading spaces/tabs from the answer (`spacesToRemove`). Training targets in that case start with the indentation.
- **Quirks kept on purpose.** On line 0, `input_prefix` is `"\n"` (an empty join plus `"\n"`). At the last line, `input_suffix` ends in `"\n\n"`. Lines are VS Code lines (CRLF, CR and LF all break; `\r` never appears).
- **`n_indent`** = leading whitespace of the whole cursor line, in UTF-16 units; it is sent only if non-zero. The server stops generating when a new line is indented less than that.
- **Automatic triggers are skipped** (no request at all) when the rest of the line is longer than `max_line_suffix` = 8 UTF-16 units (`CursorContext.auto_trigger_ok`).
- **`n_cmpl: 3`** asks for 3 completions, so the response is a list. **`t_max_predict_ms` is 500** (the 2500 in the TypeScript class is overwritten by the `package.json` default).
- **Extra context (ring buffer).** Up to `ring_n_chunks` = 16 chunks `{text, time, filename}`, oldest first. `filename` is VS Code's absolute `document.fileName`. A chunk is a whole line list if it has fewer than 63 lines, otherwise a random 32-line slice (`pick_chunk_lines`). Chunks come from: (a) the current file, 256–1024 lines above and 64–128 lines below the cursor, after the cursor has moved more than 32 lines (`addFimContextChunks`); (b) ±32 lines around the cursor of the previous and next editor on an editor switch, and of the active file on save; (c) the whole text of a saved non-active file; (d) copied selections. Chunks with line Jaccard > 0.9 to a new one are evicted. Every `ring_update_ms` = 1000 ms one queued chunk moves into the ring (only if no completion ran in the last 3 s), followed by a "prep" `/infill` with `n_predict: 0`, empty prefix/suffix and the new ring, to warm the KV cache.
- **Client post-processing** (`postprocess_suggestion`): trailing blank lines are dropped; a suggestion is discarded if it is empty, equals the line suffix, or repeats the following lines; when the line suffix is not blank, the suggestion is cut to its first line, minus the suffix; leading spaces are stripped (`spacesToRemove`). An abstain example (empty middle) therefore shows the user nothing.

Switches for evaluation: `greedy=True` replaces the samplers with argmax (`temperature 0, top_k 1, samplers ["top_k"]`, no `top_p`/`n_cmpl`). `time_limits=False` drops `t_max_*`. Any key can be overridden.

## 2. What llama-server builds from it

`render_infill(request, tokenizer, ServerConfig(...))` reproduces `format_prompt_infill` for vocabularies with repo-level FIM tokens (Qwen2.5-Coder):

```text
<|repo_name|>myproject\n
<|file_sep|>{chunk.filename}\n{chunk.text}          (per input_extra chunk, oldest first)
<|file_sep|>filename\n                              (literal "filename")
<|fim_prefix|>{prefix tokens}{prompt tokens}<|fim_suffix|>{suffix tokens}<|fim_middle|>
```

With `--spm-infill` the `<|fim_suffix|>…` part comes before `<|fim_prefix|>…`. Qwen2.5-Coder adds no BOS.

**Truncation budgets.** These depend on *server* flags, not on the request:

| Part | Kept | With the llama.vscode presets (`--fim-qwen-*-default`: `-b 1024 -ub 1024 -c 0`) |
| --- | --- | --- |
| prefix | the last `min(len, 3·(n_batch/4))` tokens | ≤ 768 tokens |
| suffix | the first `max(0, n_batch/4 − 2 − len(prompt))` tokens | ≤ 254 − len(prompt) tokens |
| extra | the **last** `min(len, n_ctx − n_batch − 2·n_predict)` tokens (server `-n`, default −1) | ≤ 31,746 tokens with `-c 0` (32,768-token slot), so in practice never cut |

The extra-context cut removes tokens from the front. It can drop `<|repo_name|>` and split a chunk mid-way. The `n_predict` in this formula is the server's `-n`, not the request's.

**Tokenization.** `input_prefix`, `input_suffix`, chunk texts and filenames are tokenized with `parse_special = false`; `prompt` with `parse_special = true`. In the GGUF, every `<|…|>` added token of Qwen2.5-Coder is CONTROL (type 3), so its spelling in code text is split into ordinary tokens. `<tool_call>`/`</tool_call>` are USER_DEFINED (type 4) and still match. **Trap:** Qwen2.5-Coder's Hugging Face `tokenizer.json` marks the FIM/repo tokens as *non-special* added tokens, so plain HF tokenization (even with `split_special_tokens`) turns a literal `<|fim_prefix|>` in source code into the FIM control token, unlike llama-server. `InfillTokenizer` re-marks every added token that llama.cpp's converter treats as control (`does_token_look_special`) before encoding raw text. This was the only mismatch found in verification (case `specials-in-text`, first run: 102 vs 145 tokens).

**Second trap: Unicode normalization (D024, found 2026-12-22).** The HF tokenizer has an `NFC()` normalizer; llama.cpp's BPE tokenizer applies none. For text that is not in NFC (U+2000 EN QUAD becomes U+2002 under NFC, `e` + U+0301 becomes `é`, U+212B ANGSTROM SIGN becomes U+00C5), plain HF tokenization gives different ids from llama-server. Checked on `/tokenize` at `6a72ead8`: `"u'\u2000' cafe\u0301 \u212b \ufb01"` is `[84, 6, 378, 222, 6, 40930, 53839, 28653, 104, 32495, 70731]` on the server and with the HF normalizer removed, but `[84, 6, 378, 224, 6, 51950, 79252, 32495, 70731]` with it. `InfillTokenizer` therefore removes the normalizer (test `test_no_unicode_normalization`; verify_infill case `non-nfc`). Found by the pilot's validation (an L2R window whose decoded text had U+2002 where the file had U+2000); 33 of 228,259 kept pilot files (0.0145%) are not in NFC. The 2026-12-20 verification passed because none of its cases contained non-NFC text.

## 3. Verification against llama-server

The stock server never exposes prompt token ids (the debug print in `server-context.cpp` is commented out; `log_server_request` is disabled). `verify_infill.py` therefore checks three things per request:

1. `tokens_evaluated` in the `/infill` response equals `len(render_infill(...))`;
2. the response's `prompt` (detokenized with specials) equals our detokenized ids;
3. **token identity**: our ids are replayed as `POST /completion {"prompt": ids, "id_slot": 0, "cache_prompt": true}` on the same slot, and `timings.cache_n` (the reused longest common token prefix) must equal `len(ids) − 1`. The server always re-evaluates the last token, and a mismatch at position k caps `cache_n` at k.

Reference run, post-fix: 2026-12-22 15:15–18:20 EST, tercel `156318f-dirty` (with the D024 fix), llama.cpp `6a72ead8`, Inference2's verified **CPU** build (`build-cpu/bin/llama-server` sha256 `45c26a5f…`, `-t 8 -tb 8`, no GPU), model `ggml-org/Qwen2.5-Coder-0.5B-Q8_0-GGUF` rev `5788aee9` (LFS sha256 re-verified; only the vocabulary matters). Command: `uv run python -m tercel.data.verify_infill --n-corpus 150 --seed 1 --out runs/data/postfix/verify_infill --golden runs/data/postfix/verify_infill/golden.json --server-cmd "$PWD/scripts/llama.sh --backend cpu llama-server -t 8 -tb 8"`. Cases: 23 hand-written edge cases (the 21 below plus `ring-8`, 8 chunks of 32 lines as in the tercel preset, and `non-nfc`) plus 150 random cursors in The Stack files (shard 0 of each of the 10 languages), each with 0/1/4/8/16 random ring chunks.

| Server flags | Slot n_ctx | Requests | Token-exact | Prefix cut | Suffix cut | Extra cut |
| --- | --- | --- | --- | --- | --- | --- |
| `-b 1024 -ub 1024 -c 0` (vscode preset) | 32768 | 174 | 174 | yes | yes | no (by design) |
| `-b 512 -ub 512 -c 2048 -n 64` | 2048 | 173 | 173 | yes | yes | yes |
| `-b 1024 -ub 1024 -c 4096 --spm-infill` | 4096 | 168 | 168 | yes | yes | yes |
| defaults (`-b 2048`), `-c 8192` | 8192 | 173 | 173 | yes | yes | yes |

**688/688 requests matched token for token.** The golden file `tests/test_infill_format_golden.json` was regenerated from this run (89 edge-case prompts, sha256 `919a5ca853f2e16e…`): all 81 pre-fix golden prompts are reproduced exactly, and 8 are new (`ring-8`, `non-nfc` on each server). Tests twice: 31 passed, 1 skipped; the live-server test (`TERCEL_TEST_SERVER=1`, CPU build) passed twice.

Pre-fix (superseded): 2026-12-20 23:07–23:10 EST, tercel `f099604-dirty`, CUDA build `-ngl 99`, 21 edge cases + 150 cursors with 0/1/4/16 chunks: 678/678 (172 / 172 / 163 / 171 per server above), on the faulty RAM. It agrees with the post-fix run; it did not include non-NFC text.

Edge cases covered (both runs): empty document, cursor on line 0, whitespace-only and tab-indented lines, CRLF, a cursor inside a CRLF, lone CR, non-ASCII and emoji, special-token spellings in prefix/suffix/chunks/filenames, special tokens in `prompt` (parsed), prefix > 768 tokens, suffix > budget, a 1,500-character line prefix that eats the whole suffix budget, chunks without a filename (server default `tmp`) or with an empty one, empty chunk text, 16 chunks, 30k-token extra context, no final newline, and the full llama.vscode default body (`n_cmpl` 3, samplers); post-fix also the 8-chunk ring and non-NFC text (U+2000, `e` + U+0301, U+212B, U+FB01, a decomposed filename). The verified edge-case prompts (≤ 3,000 tokens) are stored in `tests/test_infill_format_golden.json` and checked by `test_golden_server_prompts`; `TERCEL_TEST_SERVER=1` adds a live check against a CPU llama-server.

**v2 data cursors (D043/D044), 2026-12-24 19:14–19:28 EST:** `uv run python -m tercel.data.verify_infill --n-corpus 0 --n-v2 150 --seed 2 --skip-edge --servers fim-preset,spm` on the CPU build. Cursors were placed as the v2 FIM rows place them: a finished line end with the following statements removed, a block header with its body removed, and abstain cursors, 91 of the 150 with trailing whitespace before the cursor. **300/300 token-exact.**

## 4. Capturing one real request on the laptop (steps for Nick)

At the pinned commit llama-server does not log request bodies, so verbose logging doesn't help. The capture goes through a small stdlib logging proxy, [`src/tercel/data/capture_proxy.py`](../src/tercel/data/capture_proxy.py), that sits between llama.vscode and llama-server. The procedure was rehearsed on the workstation with a simulated client (`runs/data/capture_sim/`): the proxy forwarded and logged the requests, and `compare_capture` reported an identical body for the default request.

On the laptop (`ssh nick@100.100.56.103`), with VS Code closed or llama.vscode disabled while setting up:

```bash
# 0. take the laptop lock for the session
mkdir -p ~/tercel/captures && touch ~/tercel/laptop.lock
exec 9>~/tercel/laptop.lock && flock 9

# 1. llama-server on 8013 with the llama.vscode preset flags (pinned laptop build, configs/llama.env)
~/tercel/third_party/llama.cpp/build/bin/llama-server \
    -m ~/tercel/models/<any Qwen2.5-Coder GGUF>.gguf \
    --port 8013 -b 1024 -ub 1024 -c 0 --cache-reuse 256 &

# 2. the proxy on 8012 (the port llama.vscode's own docs use; 0.0.82's endpoint setting defaults to empty); copy it over first:
#    scp src/tercel/data/capture_proxy.py nick@100.100.56.103:~/tercel/
python3 ~/tercel/capture_proxy.py --listen 8012 --upstream http://127.0.0.1:8013 \
    --out ~/tercel/captures/$(date +%F-%H%M).jsonl
```

In VS Code:

1. In settings (JSON), set `"llama-vscode.endpoint": "http://127.0.0.1:8012"`. In 0.0.82 this setting defaults to empty (checked in the extension's `package.json` on 2026-12-21), and the extension then refuses to complete. Leave everything else at its default, or note what you changed. If the extension asks you to select an env or model, choose the custom endpoint and don't let it launch its own server. llama.vscode 0.0.82 is the version this page was written against (`code --list-extensions --show-versions`, 2026-12-20). It always POSTs completions to `<endpoint>/infill`, an endpoint only llama-server provides, so Ollama can't stand in for it.
2. Open a real project folder (any of your repos), open a file, then switch to a second file and back, and save once. This fills the ring buffer with a few chunks, the way normal use does.
3. Put the cursor (a) at the end of a line in the middle of a function, (b) on a new indented empty line, and (c) mid-line before a `)`. Wait for a suggestion each time. Each produces one `/infill` request with `n_predict` 128, plus `n_predict: 0` ring-buffer prep requests.
4. Close VS Code, stop the proxy and the server (`kill %1 %2`), release the lock (`exec 9>&-`).

Back on the workstation:

```bash
scp nick@100.100.56.103:~/tercel/captures/*.jsonl data/captures/
uv run python -m tercel.data.compare_capture data/captures/<file>.jsonl                  # body diff + rendered sizes
uv run python -m tercel.data.compare_capture data/captures/<file>.jsonl --server -b 1024 -ub 1024   # + token-exact check (CPU server)
```

`compare_capture` rebuilds the editor window from each body, re-runs `vscode_request`, and prints any key or value differences. The only expected difference is `n_indent` for a whitespace-only line prefix (the body cannot tell tabs from spaces there). Anything else is a format mismatch to fix in `infill_format.py` before data is built. The captured `filename`s also show which absolute path shape to mimic (the training data uses `/home/<user>/<dir>/<repo>/…` 70%, `/Users/…` 20%, `c:\Users\…` 10%; see [data.md](data.md)). The captures contain your code: they stay in `data/captures/` (gitignored).
