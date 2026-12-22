# Eval sets: Real-FIM-Eval, own-repo FIM, abstain, latency replay

This page covers the non-SAFIM evaluations: what each one measures, how it is built, the exact metric, and the commands to run it. SAFIM has its own page, written by the SAFIM harness. Results are in [E01](experiments/E01-baselines.md#other-metrics) (quality) and [E02](experiments/E02-latency.md) (laptop latency).

All quality evals run through **llama-server** (pinned build, `configs/llama.env`) on the same GGUF files the laptop runs ([D009](decisions.md#d009-quality-evals-run-on-the-workstation-the-laptop-measures-latency-and-spot-checks-numerics)). Code is in `src/tercel/eval/`, configuration in [`configs/eval_sets.toml`](../configs/eval_sets.toml).

| Set | Items | Metric | Private? | Code |
| --- | --- | --- | --- | --- |
| Real-FIM-Eval | 2 × 1,000 (baseline sample), 2 × 100 (fast) | char-level perplexity (official) | public | `realfim.py` |
| Own-repo FIM | 800 | exact match: strict and normalized | **yes**: `evals/own-repo/` (gitignored) | `ownrepo.py` |
| Abstain | 400 own + 400 public | unwanted-suggestion rate | own part private; public part committed as positions only | `abstain.py` |
| Suppression (on own-repo items) | 800 | share of items with no suggestion shown | see own-repo | `ownrepo.py` |
| Latency replay | 9 sessions, 3,436 keystrokes | time to suggestion: median, p90 | session text private; spec committed | `latency.py` |

## Common machinery: requests as llama.vscode sends them

The own-repo, abstain and latency sets are **editor-shaped**: each item is a cursor position in a whole file, plus a ring buffer of extra-context chunks. The request body comes from `tercel.infill_format.vscode_request` ([contract C4](infill-format.md)), a port of llama.vscode v0.0.82 (commit `83f2c026`). Its main fields:

- `input_prefix`: up to 256 lines above the cursor line.
- `prompt`: the cursor line up to the cursor, or `""` if that is only whitespace. In that case the extension strips that many leading spaces from the suggestion, so the model has to generate the indentation itself.
- `input_suffix`: the rest of the cursor line, then the next 64 lines.
- `input_extra`: the ring-buffer chunks (up to 16 in the extension's default; 8 in the tercel preset, [D021](decisions.md#d021-tercel-editor-preset-8-ring-chunks-4096-token-training-sequences)).
- Also `n_predict: 128` and `n_indent`: the server stops at the first new line indented less than the cursor line, **blank lines included**.

The server's answer then goes through `postprocess_suggestion`, the extension's own clean-up (`removeTrailingNewLines`, `shouldDiscardSuggestion`, `updateSuggestion`, `removeLeadingSpaces`). **We score the suggestion the editor would display**, not the raw `content`.

Extensions auto-trigger only when the rest of the cursor line is at most 8 characters (`max_line_suffix`). Every editor-shaped item satisfies this.

**Server flags for quality runs** (`[server.quality]`):
- `-b 1024 -ub 1024`. These are llama.vscode's preset values, and n_batch sets `/infill`'s truncation: the prefix keeps its last 768 tokens and the suffix its first 254 − |prompt| tokens.
- `-np 8 --kv-unified -c 65536 -ngl 99`. The extra context is never truncated at this size, and the ring buffers stay well below it.
- `cache_prompt: false` and `id_slot: -1` per request, so items are independent and run in parallel.
- `t_max_*` are dropped, so GPU timing can't change outputs.

### Decoding modes

Both modes are deterministic ([D011](decisions.md#d011-shared-conventions-for-phase-0-and-1-work): greedy for every quality metric).

| Mode | Request fields | Why |
| --- | --- | --- |
| `editor` (primary for own-repo, abstain, suppression) | `samplers: ["top_k","top_p","infill","temperature"]`, `top_k: 40`, `top_p: 0.99`, `temperature: 0`, `n_cmpl: 1` | llama.vscode's chain (`top_k → top_p → infill`), but taking the most likely surviving token instead of sampling at temperature 1. The **infill sampler** is where the editor's abstention happens. It returns end-of-generation when `3 · p(EOG) · n > p(text)`, or when no text token keeps p ≥ 0.2 after merging tokens that are prefixes of each other. Plain argmax never does this. |
| `argmax` | `samplers: ["top_k"]`, `top_k: 1` | Plain greedy over the raw logits, as SAFIM uses. Reported as the secondary number. |

The extension itself *samples*: no temperature sampler in its chain means temperature 1, with `n_cmpl: 3`. Our deterministic `editor` mode is therefore an approximation of what users see. It keeps the editor's truncation and abstention logic, but replaces sampling with the mode of the filtered distribution.

## Real-FIM-Eval

- **Source:** [gonglinyuan/real_fim_eval](https://huggingface.co/datasets/gonglinyuan/real_fim_eval), revision `a36062544c7ed6c4e5ffb8dad8536fc7777e1f36`. It comes from the AST-FIM paper ([arXiv 2506.00204](https://arxiv.org/abs/2506.00204), Sec. 4) by the SAFIM authors.
- **Content:** 31,801 items from GitHub commits made January–February 2025 in 228 permissively licensed repositories with 10k+ stars, across 12 languages. That is after Qwen2.5-Coder's release, so contamination is unlikely.
- **Splits:**
  - `add` (17,879): the developer inserted code, and the insertion is the middle.
  - `edit` (13,922): the developer replaced code. It is shown in conflict-merge form: prefix = `prompt + "<<<<<<< ORIGINAL\n" + to_remove + "=======\n"`, suffix = `">>>>>>> UPDATED\n" + suffix`, middle = the new code (layout from the paper's Fig. 4).
- **Local copy:** `data/real_fim_eval/`. It is checked on every load against the published LFS sha256 values in `eval_sets.toml`.
- **Official metric:** character-level perplexity of the ground-truth middle,

```math
\mathrm{ppl}_{\mathrm{char}} = \exp\Big(-\frac{1}{n_{\mathrm{chars}}(\mathrm{mid})}\sum_{i\in \mathrm{mid}} \log p_i\Big)
```

where $p_i$ is the model's probability of the $i$-th token of the middle. Lower is better.

**On llama-server.** llama-server has no prompt-logprob endpoint (`echo` is rejected), so we teacher-force the middle:
- Each item is one `/infill` request whose GBNF grammar is the exact token-id sequence of the middle, `root ::= <[t0]> <[t1]> …`.
- The request also sets `n_predict` = number of middle tokens, `n_probs: 1` and `post_sampling_probs: false`.
- For each generated (forced) token, the server reports `logprob` from the softmax of the model's raw logits. This is the pre-sampling distribution, untouched by the grammar.
- The prompt is assembled by the server's own `/infill` formatter, with the truncation described above.
- The middle is tokenized by the server (`/tokenize`, no special-token parsing).
- Items where the returned token ids differ from the forced ones are skipped and counted (`n_skipped`).
- `realfim hf-check` recomputes the same log-probs with Hugging Face transformers on the prompt rebuilt by `render_infill`, to validate the method.

**What the paper leaves open, and how we fixed it:**

1. The end-of-middle token is not scored.
2. The per-split number is the **mean of per-item perplexities**. We also report the median and the pooled value $\exp(-\sum \log p / \sum n_\mathrm{chars})$. The paper's Fig. 2 reports "average perplexity" and doesn't say which kind.
3. Context: the paper doesn't state its context length. We use the editor's truncation (768 prefix / 254 suffix tokens). Absolute values are therefore not comparable with the paper's 1B/8B numbers; comparisons between our models are.
4. No public eval code exists. `github.com/gonglinyuan/ast_fim` does not exist as of 2026-12-20.

**Samples** (`configs/eval_sets_realfim_ids.json`, built by `python -m tercel.eval.realfim sample`):
- `baseline`: 1,000 items per split, stratified by language in proportion to the split's counts, seed 20261220.
- `fast`: 100 per split drawn from `baseline`, seed 20261221.
- Ids are `<split>/<0-based row index>`.

```bash
uv run python -m tercel.eval.realfim run --model data/gguf/<model>.gguf --name <model> --subset baseline   # or fast, full
```

## Own-repo FIM set

**Source.** Nick's repositories in `~/projects`: quillwort, yolo_amass, fairings, image-autocorrect, race_simulator, MRP_mongoose, openova, seagul_one, tool_detector, at their HEAD commits on 2026-12-20. A file qualifies if all of these hold:
- tracked by git;
- extension `.py .ts .tsx .js .jsx .mjs .sh`;
- not under a vendored or generated path (`node_modules`, `vendor`, `third_party`, `cocoapi`, `baseagent_java`, `dist`, `build`, `models`, …);
- not minified or generated (`.min.js`, `.d.ts`, `_pb2.py`, any line over 400 characters, or over 200 kB);
- at least 80% of its lines `git blame`d to Nick's identities.

356 files qualify (python 289, tsx 22, bash 19, javascript 13, typescript 13). tercel itself and third-party code are excluded. Code Nick committed but did not write himself (for example agent-written code) can't be told apart and is included.

**Items** (`python -m tercel.eval.ownrepo build`, 800 items):
- **AST spans (70%):** one tree-sitter node removed. Categories: `call`, `expression`, `statement`, `block`, `function_body`, sampled round-robin per file.
- **Random spans (30%):** the cursor at a random character of a non-blank line (mid-token allowed). The middle runs to the end of that line or of one of the next two lines, minus up to 8 trailing characters.
- Constraints:
  - the middle has at most 8 lines, 400 characters and 96 Qwen2.5-Coder tokens (it must fit into `n_predict: 128`);
  - llama.vscode would auto-trigger at the cursor;
  - the **ground truth itself survives the editor's post-processing and the server's `n_indent` stop unchanged**, so a perfect model can score;
  - at most 6 items per file and 25% per repo.
- **Extra context:** a steady-state ring buffer of up to `ring_chunks` chunks (8 since D021; v1 used 16). All but 2 are random slices of up to 32 lines from other qualifying files of the same repo (`pickChunk`). Up to 2 come from the same file, from the windows `addFimContextChunks` uses: 256–1024 lines above the cursor, and the 64 lines below the suffix window. Short files have no such windows, so items carry 6.31 chunks on average at ring 8 (6–8; median 8,267 characters of extra context).
- **Ring-size variants (E15).** `ownrepo build --ring-chunks N` writes `ownrepo-v2-ring<N>.jsonl`; `run --ring-chunks N` evaluates it (run dir `<name>-ring<N>-<subset>`). Each item's chunks come from its own RNG (`Random(f"{seed}/{id}")`), drawn after the items are chosen, so the variants share ids and cursors with `ownrepo-v2` and differ only in `chunks`. The ring-16 variant is byte-identical to `ownrepo-v1.jsonl`.
- **Build stats (v1 and v2 alike):**
  - by kind: random 240, statement 143, call 137, expression 119, block 106, function_body 55;
  - by language: python 629, tsx 59, javascript 38, bash 38, typescript 36;
  - 327 distinct files.

**Metrics** (computed on the displayed suggestion `shown`, against `target` = what the editor would display for the ideal model output):
- **EM strict:** `shown == target`, exact string equality, whitespace included.
- **EM normalized:** equality after stripping trailing whitespace from every line and dropping leading and trailing blank lines. Leading whitespace within a line is kept, since an extra space is visible in the editor.
- **Suppression rate:** share of items where the editor shows nothing (the suggestion is discarded or whitespace-only). Every item here has a non-empty correct answer, so this is the cost side of abstention. It answers the plan's open question, "does the abstain share need tuning to avoid suppressing good suggestions?".

**Privacy.** Items live in `evals/own-repo/ownrepo-v2.jsonl` (gitignored, with a `.sha256` sidecar checked on load). Committed are the builder, the config and `evals/manifests/ownrepo-files.json`. The manifest lists repo, commit, path, sha256 and git blob id for every qualifying file, but no content; it is meant for decontaminating training data. Hashes of the post-fix builds (2026-12-22, built twice, byte-identical): items v2 `aedbe25a…`, ring 4 `a9c97eb3…`, ring 16 `45d3b50f…` (= v1, pre-fix), manifest `49a2094a…` (= pre-fix); full values in the [Evals2 worklog](journal/worklogs/2026-12-22-Evals2.md).

```bash
uv run python -m tercel.eval.ownrepo run --model data/gguf/<model>.gguf --name <model>   # modes: editor, argmax
```

## Abstain set

**The idea.** A cursor in *complete* code, at a place where llama.vscode would fire a request. The right suggestion is nothing.

**Positions** (the file must parse without tree-sitter errors):
- `eol` (~60%): the end of a non-blank, non-comment line where a syntax node ends that starts at a line's indentation, with another non-blank line after it. The cursor sits after the last non-space character.
- `close` (~40%): just before a short closing remainder (`)`, `):`, `]);`, `})`, …) when the character before the cursor ends a syntax node and is not an opener, comma or operator. A non-empty argument list is closed there, so there is nothing to add.

**Sources:**
- **own** (400, private: `evals/own-repo/abstain-v2.jsonl`, ring 8; E15 variants `abstain-v2-ring{4,16}.jsonl` via `build/run --ring-chunks N`, same cursors): qualifying files from Nick's repos, with a ring buffer as above.
  - All 400 positions are **stable**: the cursor line and the next line sit in one unchanged block between the file's first committed version and HEAD, so no one ever inserted code there.
  - Positions where code *was* later inserted are excluded.
- **public** (400): post-commit files from Real-FIM-Eval's `add` split (`prompt + canonical_solution + suffix`), at least 3 lines away from the commit's insertion, one position per file, 12 languages.
  - Only `(Real-FIM-Eval id, character offset)` pairs are committed (`evals/abstain-public-v1.json`); the text is rebuilt from the dataset, so no third-party code is redistributed.
  - No extra context.

**Metric: unwanted-suggestion rate**, the share of items where the displayed suggestion contains a non-whitespace character. We also log the raw rate (non-empty `content` before the editor's post-processing), which separates the model's behaviour from the extension's filters.

**Ambiguity, stated plainly.** "Nothing is missing" is an assumption, not a fact. A user at the end of a complete line may be about to add the next statement, and a model that suggests a plausible next line is not obviously wrong there. The construction narrows this in three ways:
- it only uses code that was complete and unchanged afterwards (stable positions, own set);
- the `close` positions leave almost no room for a valid insertion;
- the editor's own rule (a single line repeating the next line is discarded) is applied first.

Even so, part of the measured rate at `eol` positions will be "reasonable suggestions at a place where the developer did not want one". Compare models on the same items; don't read the rate as an error rate. Results are reported per position type and per source.

```bash
uv run python -m tercel.eval.abstain run --model data/gguf/<model>.gguf --name <model>
```

## Fast-eval subset (this harness's part)

`configs/eval_sets_fast.json` (built by `python -m tercel.eval.abstain fast`) contains:
- the whole own-repo set (800 items);
- 150 own + 150 public abstain items (a seeded shuffle, seed 20261223);
- the Real-FIM `fast` ids (2 × 100).

The SAFIM part of the fast subset is defined by the SAFIM harness.

```bash
uv run python -m tercel.eval.ownrepo run --model M --name N --subset fast
uv run python -m tercel.eval.abstain run --model M --name N --subset fast
uv run python -m tercel.eval.realfim run --model M --name N --subset fast
```

## Latency replay (E02)

See [E02](experiments/E02-latency.md) for the protocol and results. `latency.py` replays nine editing sessions, one per own repo, against a llama-server started with llama.vscode's preset flags. In each session the user opens a file, jumps to three places, deletes a block of 2–6 lines, retypes it at a seeded human pace and saves. The replay mirrors the extension's request logic: serialization, cancellation, the client LRU cache with typed-ahead matching, future-suggestion requests, ring-buffer warm-up requests and auto-trigger skips. **Time to suggestion** = time from sending a main `/infill` request to receiving its response.

The replay is stdlib-only and runs on the laptop's system `python3`.

The sessions file (`latency-sessions-v1.json`, sha256 `7ec067cd…`, rebuilt twice on 2026-12-22 with the same hash) starts every session with a 16-chunk ring (`[latency] ring_chunks`, independent of the eval sets' 8 since D021). `laptop-run --ring-n-chunks N` trims it to the newest N, so one file serves E02 and every E15 arm.
