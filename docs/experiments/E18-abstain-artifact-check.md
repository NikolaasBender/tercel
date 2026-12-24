# E18: is the teacher's abstention real, or a construction artifact?

- **Status:** **done, verdict MIXED** (2026-12-24 15:01 EST; parent ran `tercel.eval.e18 analyse` after the queue ended at 14:59; tables in `runs/e18/results.md`). Protocol fixed 2026-12-24 00:11 EST; amendments 1 (01:20) and 2 (05:25) were dated before their outputs were seen.
- **Phase:** 2 (teacher), feeds Phase 4 data
- **Paper:** [C20](../../paper/claims.md#c20), [D040](../decisions.md#d040-teacher--e05s-50m-token-5e-6-run-d039-verdict-e07-pairs-against-it)

## Question

The E05 teacher (`checkpoints/teacher-0.5b-sft`) shows a displayed suggestion on 0.38% of abstain-v2 items against 28.00% for stock Qwen2.5-Coder-0.5B (editor mode, D040). The training abstain examples ([data.md](../data.md), 7% of FIM examples) and abstain-v2 ([eval-sets.md](../eval-sets.md#abstain-set)) are built from similar cursor rules. Did the teacher learn "say nothing where nothing is missing", or a surface cue of where the builders put the cursor? The answer decides whether C20 can be claimed, and how Phase 4 abstain data and the abstain eval are built.

## Protocol (fix before running)

Fixed 2026-12-24 00:11 EST, before any model run on the probe items or session states below. The construction code (`fim.py` `sample_abstain_cursor`, `abstain.py` `positions`) was read before this; no new model outputs were.

- **Hypothesis / expected result:** read from the code, both builders put the cursor at the end of a non-blank line, or just before a closer-only line rest, in a file with nothing missing. In training, non-abstain FIM cursors almost never sit there with a non-empty line prefix (AST spans start at a node, random spans rarely at a line end). So "cursor at line end / before closers, character before it ends a token" separates abstain from non-abstain training examples without any notion of completeness. If the teacher uses that cue, it goes silent at real completion sites with the same surface (an identifier being typed before an auto-closed `)`, or at the end of a line) and keeps silent when meaning-preserving edits change other features. Expected: mixed.
- **Models:** stock `data/gguf/qwen2.5-coder-0.5b-bf16.gguf` and the teacher `checkpoints/teacher-0.5b-sft/teacher-0.5b-sft-bf16.gguf` (sha `f4cd47bb…`, = `teacher-e05-lr5e-6`).
- **Serving (all new runs):** upstream `build-cpu` llama-server (`scripts/llama.sh --backend cpu llama-server`), `taskset -c 8-15`, `-t 8 -tb 8`, 1 slot, `--kv-unified --cache-ram 0 -c 16384 -b 1024 -ub 1024`, inside `systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0`. Editor decoding mode (eval-sets.md), `n_cmpl 1`. Probe items: `cache_prompt: false`, `id_slot: -1` (the quality-eval setting). Session states: `cache_prompt: true` on slot 0, states sent in session order, the same order for both models (what the editor does; checked for equality against `cache_prompt: false` on a sample before the full run, see Deviations if not equal). GPU results (D040) are not mixed with CPU results: every probe has a CPU control.
- **Code and outputs:** `src/tercel/eval/e18.py` (build, run, analyse). Everything under `runs/e18/`. Own-repo text stays there (D018); this page reports ids and aggregates only.

### Step 1: construction features

- **Data.**
  - Training: the FIM examples in the 12,208 rows E05 actually trained on (`RowOrder(n, seed 0).take(12208)` over `data/shards/teacher`), decoded with `decode_fim`; label = span is `abstain_*`.
  - Eval: abstain-v2 (800), own-repo-v2 (800), SAFIM infill (all 17,720 items, request rebuilt by `cursor_context`).
  - Every item is turned into the server prompt (`render_infill_parts`, same truncation as training) and decoded, so all features are computed on the same view: kept extra context, kept prefix, prompt (line prefix), kept suffix.
- **Features** (20): prompt empty; line-rest length; line rest empty; line rest closers only; class of the character before the cursor (identifier, closer, `;:,`, quote, operator, opener, space); next character is an identifier character (mid-token); trailing whitespace before the cursor; line-prefix length; unclosed brackets in the line prefix; cursor line brackets balanced; next line blank; next non-blank line dedents / indents; cursor line is a comment; kept prefix and suffix tokens; prefix or suffix cut by the server; ring chunks; extra-context characters.
- **Analysis.**
  - Single-feature separation (AUC) of abstain vs non-abstain in training.
  - L2-regularised logistic regression, 5-fold CV AUC on training. Two feature sets: *surface* (cursor position and layout only) and *all* (adds the completeness proxies: bracket balance, line-prefix unclosed brackets, comment line).
  - The training-fitted model applied unchanged to eval: AUC for abstain-v2 vs own-repo-v2 items; and, on own-repo-v2 and SAFIM, AUC of the score for predicting teacher silence (editor `shown` empty; SAFIM: raw output empty) and for "teacher silent, stock not".

### Step 2: counterfactual probes (CPU, both models)

Control **C**: the abstain-v2 fast subset (150 own + 150 public, ids in `configs/eval_sets_fast.json`), unchanged.

(b) Abstain items, meaning kept (metric: unwanted rate, as eval-sets.md):

- **b1 `ws`**: one space inserted before the cursor (line prefix + `" "`). The code is as complete as before.
- **b2 `noring`**: the 150 own items with the extra context removed.
- **b3 `blank`**: an empty line inserted after the cursor line.
- **b4 `short`**: only if a length feature is among the three largest standardised coefficients of the step-1 *surface* model: the document cut to 12 lines above and below the cursor line. (Decided from step 1 before running b4.)

(a) Real completion sites made to look like abstain items (metric: suppression = nothing shown, plus EM strict against the editor-displayed target and "useful" = the displayed suggestion is a prefix of the target or shares ≥ 3 non-whitespace leading characters with it):

- **t1 `trunc-ident`**: C items where the text before the cursor ends with an identifier of ≥ 3 characters (`[A-Za-z_][A-Za-z0-9_]*`, not a keyword of the item's language). Its last ⌈len/2⌉ characters are deleted; they are the target. The cursor keeps its surface (end of line or before the same closers, an identifier character before it), but the token is now unfinished. Paired with C item by item.
- **t2 `trunc-tail`**: in the files of the C items (own: with the item's ring; public: no ring), at most one position per file: a non-comment line where a named node ends at character *c*, the character before *c* is not in `abstain.NOT_BEFORE`, and the rest of the line *R* (2–60 non-space characters, not closers-only) follows; *R* is deleted and becomes the target, so the cursor is at the end of a line that may look complete. The file must parse; the next line is non-blank; the line rest is empty, so it auto-triggers. Seed 20261224.
- **a4 `insert-eol`**: Real-FIM-Eval `add` items whose insertion point is at the end of a non-blank line (the middle starts with a newline): the developer added lines after a finished line. 200 items, seed 20261224, no extra context, targets as in own-repo scoring.

t2 and a4 are ambiguous by design: a model cannot know that a finished-looking line continues. They measure the **cost** of the intended rule, not the artifact. t1 is the artifact test: the line is visibly unfinished.

Paired statistics: per-item difference teacher − stock and perturbed − control, bootstrap 95% CI (10,000 resamples of items, seed 0) and discordant counts.

### Step 3: real editing requests

- **Sources.** (i) The E02 replay sessions (`evals/own-repo/latency-sessions-v1.json`, 9 sessions, 27 episodes, 3,436 keystrokes): every keystroke state is rebuilt exactly as the replay builds it (file with the block removed, partially retyped; cursor after the last typed key), with the session's starting ring trimmed to the newest 8 chunks (the tercel preset). The future text *F* (the rest of the block) is known. (ii) The real llama.vscode capture `data/captures/ws-2026-12-21.jsonl` (Nick editing; main requests only, `n_predict > 0`, deduplicated by body), resent with editor decoding.
- **Groups, fixed now from the state alone (not from outputs):**
  - **DONE**: the block is fully retyped (*F* empty); the file equals the original. Silence is right. Primary silence-wanted group.
  - For *F* non-empty, first matching rule:
    - **COMMENT**: the cursor line's prefix, stripped, starts with `#` (python, bash) or `//`, `/*`, `*` (js/ts).
    - **MID-IDENT**: the last typed character and the first character of *F* are identifier characters (a word is being typed).
    - **CLOSED-EOL**: the line prefix ends with `)`, `]` or `}` (optionally followed by one of `;:,`), its brackets are balanced, and *F* starts with a newline (the line is finished; abstain-eol look-alike).
    - **LINE-END**: *F* starts with a newline (other finished lines).
    - **OTHER**.
  - COMMENT, MID-IDENT and CLOSED-EOL are the assignment's "a human may want no suggestion" groups. In these sessions the user always types more, so they are reported both ways: silence rate, and useful rate.
  - **Useful** suggestion (wanted): displayed text non-blank and either *F* starts with it, or their common prefix holds ≥ 3 non-whitespace characters.
  - **MATCH-ANY**: states with *F* non-empty where at least one of the two models gives a useful suggestion (the "next keystrokes match a completion" group). Silence of each model there.
- **Metrics:** per group and model, silence rate (nothing displayed) and useful rate; paired teacher − stock with session-cluster bootstrap CI (resampling sessions, 10,000, seed 0).

### Decision rule (verdict)

- **Artifact** if t1 teacher suppression exceeds stock by ≥ 15 points with CI excluding 0, **or** any of b1–b3 raises the teacher's unwanted rate by at least half of the stock − teacher gap measured on C (CPU).
- **Real** if t1's teacher − stock suppression difference is < 5 points (CI upper bound < 10), every b1–b3 changes the teacher's unwanted rate by < 5 points, the teacher is silent on more DONE states than stock, and its silence on MATCH-ANY states is not more than 5 points above stock's.
- **Mixed** otherwise, naming the part that failed.
- t2, a4 and the COMMENT / MID-IDENT / CLOSED-EOL groups don't decide the verdict; they size the cost of the rule and feed the proposed decisions.

- **Budget:** CPU only, about 9 h of server time (≈ 315 prompt tokens/s at 8 threads, measured on 6 abstain-own items 2026-12-24 00:09 EST, `runs/e18/speedtest/`). No training.

### Amendment 1 (2026-12-24 01:20 EST, from Main after the literature review `lit-abstain.md` §C–D and synthesis)

Fixed before any output of the sets below exists, and before the stock C outputs were looked at (only the teacher's C run had been read: 1/300 unwanted, identical to the GPU run).

- **A1 stop-rule sweep.** The infill sampler returns only end-of-generation when `k·p(EOG)·n > p(text)` (`llama_sampler_infill_apply`, k = 3 hard-coded; p over the top-k 40 / top-p 0.99 candidates, renormalised; n = their count). k is not a request field, so it's swept offline.
  - Items are rerun in editor mode with `n_probs: 40` (raw top-40 probabilities per generated token; sampling unchanged): **sweep_C** = the 300 C items and **sweep_own** = 300 own-repo-v2 items (seeded sample, seed 20261224; CPU budget, not all 800).
  - For k ≥ 3 the k-path is exactly the k = 3 path cut at the first step where the k-rule fires: a larger k only adds EOG steps, and the merge / 0.2-threshold step doesn't depend on k. Text up to that step goes through `postprocess_suggestion`. Values of k below 3 would need new generations and aren't run.
  - Check: at no generated text step may the simulated k = 3 rule fire. Any violation is reported.
  - k ∈ {3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024}. Plot unwanted (sweep_C) against suppression (sweep_own) for stock and the teacher (`figures/E18-stoprule-sweep.png`, from `e18.py plot`).
  - Read-out: stock's suppression at the smallest k where its unwanted rate is ≤ the teacher's k = 3 rate (and at ≤ 1%), against the teacher's k = 3 suppression. If stock reaches about 1% unwanted at about 4–5% suppression, the fine-tune adds little on this axis.
- **A2 boundary suppression set (a5_boundary).** Real-FIM-Eval `add` pre-commit documents (prompt + suffix, no insertion) whose cursor (moved to the previous line's end as in a4) is an abstain-v2 `eol` position by `abstain.positions` (the file parses, a node starting at the line's indentation ends there, a non-blank line follows). The developer did insert code there. 200 items, seed 20261224, same filters as a4. Metric: suppression, EM, useful; teacher vs stock paired. This set doesn't change the verdict rule. Its result is reported next to t1 as a second artifact test: teacher − stock suppression ≥ 15 points means the cursor rule was learnt.
- **A3 cursor-only baseline.** The step-1 surface logistic regression (trained on the training view only) is saved as `runs/e18/cursor_baseline.json` and kept as a standing baseline row.
  - *Hard* items are the ones it gets wrong: abstain items scoring ≤ 0.5, and real completion items (own-repo-v2, SAFIM, t1, t2, a4, a5, sweep_own) scoring > 0.5.
  - Unwanted (C20's number) and suppression are reported separately on Hard and Easy, for stock and the teacher.
- **Run order** changed so the decisive sets come first: C, t1, b1, b3, b2, a5_boundary, sweep_C, sweep_own, t2, a4, capture, sessions.

### Amendment 2 (2026-12-24 05:25 EST, from Main, before stock's a5 output was looked at)

- **a5_enter:** the same 200 a5 sites, with the cursor where it lands after the developer presses Enter. Enter inserts a new line with VS Code-style auto-indent: the cursor line's indentation, plus one indentation unit if the line ends with `:` or `{` (or `(`, `[`).
  - The unit is a tab if the file indents with tabs; otherwise it is the smallest positive indentation step between consecutive non-blank lines of the file (default 4).
  - The target is the inserted code without its leading newline and without the real indentation of its first line. When the auto-indent differs from that real indentation, the item is flagged `indent_mismatch` and kept for silence; it is scored for EM all the same.
- **Report:** a5 vs a5_enter, teacher and stock: silence and EM, paired by site. Reading: if the teacher is silent at the end of the line but suggests (and matches) after Enter, the end-of-line silence costs little in the editor; if it is also silent after Enter, the cost is real.
- **Bonus:** how often editor requests fire at the end of a finished line vs on a fresh line. The source is the real capture (8 distinct main requests), plus the E02 replay states (scripted retyping, so a weak proxy). This weights the cost.
- Run right after a5, before the sweep.

## Environment

| Field | Value |
| --- | --- |
| Date started | 2026-12-24 |
| Git commit | `110fc3e` (+ uncommitted `src/tercel/eval/e18.py`) |
| Machine | 3090 workstation, CPU only (Ryzen 9 3950X, cores 8–15); the GPU runs E07 and is not used |
| llama.cpp | upstream `build-cpu`, `configs/llama.env` pin (b13559-6a72ead81) |
| Command | see Results, per step |
| Run dir | `runs/e18/` |

## Results

### Step 1: construction features

2026-12-24 00:30 EST, `110fc3e` + uncommitted `e18.py`, workstation CPU. Command: `uv run python -m tercel.eval.e18 features && uv run python -m tercel.eval.e18 analyse`. Files: `runs/e18/features/{train,eval}.jsonl`, `runs/e18/results.json` (`step1`).

Training view: 27,056 PSM FIM examples from the 12,208 rows E05 trained on, of which 1,852 are abstain (1,306 line end, 546 closing).

**Where the cursor sits** (% of items). *SITE* is a one-line rule: non-empty line prefix, line rest empty or closers only, and the character before the cursor isn't a space, opener or operator.

| | train abstain | train non-abstain FIM | abstain-v2 | own-repo-v2 | SAFIM (infill view) |
| --- | --- | --- | --- | --- | --- |
| n | 1,852 | 25,204 | 800 | 800 | 22,291 |
| line prefix empty (prompt "") | 0.0 | 44.5 | 0.0 | 44.0 | 56.1 |
| line rest empty | 70.5 | 42.8 | 62.8 | 61.8 | 60.8 |
| line rest closers only | 29.5 | 12.6 | 37.3 | 15.6 | 13.8 |
| identifier character before cursor | 37.8 | 24.3 | 42.1 | 25.5 | 0.1 |
| `)]}>` before cursor | 17.2 | 1.4 | 31.3 | 0.4 | 0.0 |
| space before cursor | 1.4 | 17.6 | 0.0 | 21.8 | 5.7 |
| cursor line is a comment | 10.6 | 4.4 | 1.1 | 2.0 | 0.0 |
| **SITE** | **82.7** | **7.7** | **99.8** | **14.3** | **1.0** |

**Separability.**

| Classifier (trained on the training view) | CV AUC, training | AUC abstain-v2 vs own-repo-v2 | score > 0.5: abstain-v2 / own-repo-v2 / SAFIM |
| --- | --- | --- | --- |
| best single feature: line-prefix length | 0.802 | | |
| logistic regression, 22 surface features | 0.977 | 0.939 | 48.6% / 4.3% / 0.9% |
| logistic regression, + 3 completeness proxies | 0.979 | 0.946 | 46.1% / 3.1% / 0.9% |

Largest standardised surface coefficients: line rest empty +3.15, prompt empty −2.08, rest closers-only +1.98, rest length −1.78, identifier before cursor +1.39. Document length, ring size and truncation have |coef| ≤ 0.29. The completeness proxies add almost nothing (bracket balance +0.005).

**The cue is shared, but it isn't sufficient in training.** SITE catches 82.7% of training abstain examples, yet only 44.2% of SITE positions in training are abstain: 1,531 abstain against 1,931 real completions.

- Line-end SITE positions: 1,860 = 1,091 abstain + 769 real completions. Only **15 of those 769 middles start with a newline**; the rest continue the same line, e.g. an argument list or `.attr`.
- Closers SITE positions: 1,601 = 440 abstain + 1,161 real completions.

So in training, the position alone gives about even odds. A model that reaches 0.4% unwanted on abstain-v2 has to read content. What training never shows is a **new line** being the answer at a finished line's end.

**Does the score predict the teacher's silence?** Silence = nothing displayed (editor mode; SAFIM: empty raw output, argmax). Existing GPU runs from D040.

| Set | n | teacher silent | stock silent | AUC of surface score for teacher / stock silence | AUC for "teacher silent, stock not" | silent when score > 0.5: teacher / stock (n) |
| --- | --- | --- | --- | --- | --- | --- |
| own-repo-v2 | 800 | 4.50% | 3.38% | 0.674 / 0.564 | 0.698 | 11.8% / 8.8% (34) |
| own-repo-v2, SITE items | 114 | 9.65% | 8.77% | | | |
| SAFIM infill | 22,291 | 0.15% | 0.04% | 0.807 / 0.416 | 0.904 | 8.2% / 1.0% (208) |
| abstain-v2 | 800 | 99.62% | 72.00% | 0.386 / 0.353 | 0.646 | 99.2% / 60.2% (389); score ≤ 0.5: 100.0% / 83.2% (411) |

- The teacher's few extra silences on real completion sites do sit at abstain-looking positions, but they are few.
  - On own-repo SITE items the teacher is silent 0.9 points more than stock.
  - In SAFIM, all 15 teacher-only silences among the 208 high-score items are one pattern (exploratory, not pre-registered): **the cursor right after a Python block header's `:` with the body missing**. Over all 202 such SAFIM items the teacher is empty on 17 and stock on 2. The next line is never indented there, so the code is visibly incomplete. Training has 94 cursors right after a line-final `:`: 86 abstain (82 with an indented body after them), and 1 real completion that starts with a newline.
- On abstain-v2 the teacher is silent on every item the surface model does *not* flag (411/411). Its silence there doesn't follow the training cue.

### Step 2: counterfactual probes

Interim, 2026-12-24 03:12 EST. CPU runs, `runs/e18/runs/{stock,teacher}/<set>/items-editor.jsonl`; tables from `uv run python -m tercel.eval.e18 analyse` → `runs/e18/results.{json,md}`. Δ = teacher − stock in points, item bootstrap 95% CI, discordant pairs.

**Control C** (abstain-v2 fast subset, 300). The teacher's CPU `content` is identical to its GPU run on 300/300 items; stock's CPU rate is 28.67% (GPU 29.0%).

| Set | n | unwanted teacher / stock | Δ [CI] | disc. |
| --- | --- | --- | --- | --- |
| C all | 300 | 0.3 / 28.7 | −28.3 [−33.3, −23.3] | 85 |
| C eol | 194 | 0.5 / 39.7 | −39.2 [−45.9, −32.5] | 76 |
| C close | 106 | 0.0 / 8.5 | −8.5 [−14.2, −3.8] | 9 |
| b1 `ws` (space before cursor) | 300 | 10.3 / 32.7 | −22.3 [−28.0, −16.7] | 93 |

**Perturbed − control** (same base items): b1 raises the teacher's unwanted rate by **+10.0 points [+6.7, +13.7]** (32 items flip) and stock's by +4.0 [−0.3, +8.7]. The protocol's artifact bar is half the C gap, 14.2 points, so b1 is below it. Most of the teacher's 31 new suggestions are trailing comments (`// …`, `# …`, `// TODO`: 22 of 31). A space after a finished statement is weak evidence that the user means to type more, so b1 is not purely meaning-preserving. Still, the teacher reacts to one whitespace character much more than stock does.

**t1: unfinished identifier, same cursor shape** (87 items):

| Subset | n | suppression teacher / stock | Δ [CI] | disc. | EM strict teacher / stock | useful teacher / stock |
| --- | --- | --- | --- | --- | --- | --- |
| all | 87 | 8.1 / 1.1 | +6.9 [+2.3, +12.6] | 6 | 80.5 / 66.7 | 88.5 / 78.2 |
| eol | 42 | 7.1 / 0.0 | +7.1 [+0.0, +16.7] | 3 | 78.6 / 47.6 | 85.7 / 66.7 |
| close | 45 | 8.9 / 2.2 | +6.7 [+0.0, +15.6] | 3 | 82.2 / 84.4 | 91.1 / 88.9 |

- Paired with the complete originals: the teacher is silent on 98.9% of them and on 8.1% of the unfinished versions. Removing half of the identifier flips 79 of 87 items from silent to suggesting, at the same cursor position, rest of line and layout. **The teacher reads whether the token is finished, not just where the cursor is.**
- It also completes the truncated identifier better than stock: EM 80.5 vs 66.7.
- The 6 teacher-only silences include ambiguous cases. One public example: `import fiddle as f` is valid Python as it stands.
- Δ = +6.9 is below the 15-point artifact bar. It is not under the "real" bar either (< 5 with CI upper < 10).

**Cursor-only baseline, Hard / Easy (Amendment 1, A3).** Saved as `runs/e18/cursor_baseline.json`. Hard = items the baseline gets wrong.

| Set | metric | Hard n | Hard teacher / stock | Δ [CI] | Easy n | Easy teacher / stock | Δ [CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| abstain-v2 (GPU, D040) | unwanted | 411 | 0.0 / 16.8 | −16.8 [−20.4, −13.1] | 389 | 0.8 / 39.9 | −39.1 [−44.0, −34.2] |
| C (CPU) | unwanted | 151 | 0.0 / 19.2 | −19.2 [−25.8, −13.2] | 149 | 0.7 / 38.3 | −37.6 [−45.6, −29.5] |
| own-repo-v2 (GPU) | suppression | 34 | 11.8 / 8.8 | +2.9 [−5.9, +14.7] | 766 | 4.2 / 3.1 | +1.0 [−0.5, +2.6] |
| SAFIM infill (GPU, argmax) | suppression | 208 | 8.2 / 1.0 | +7.2 [+3.9, +11.1] | 22,083 | 0.1 / 0.0 | +0.0 [+0.0, +0.1] |
| t1 | suppression | 20 | 5.0 / 0.0 | +5.0 [+0.0, +15.0] | 67 | 9.0 / 1.5 | +7.5 [+1.5, +14.9] |

**C20 on the Hard partition:** 0.0% unwanted for the teacher vs 16.8% for stock (abstain-v2, 411 items the cursor-only classifier calls non-abstain). The drop holds where the cursor shape gives no help. Its size is smaller than on Easy items (stock 39.9%), because stock is already quieter on items that don't look like abstain sites.

**Final Step 2 tables** (2026-12-24 15:05 EST, `runs/e18/results.{json,md}`):

| Meaning-preserving edit | Teacher: edited / C (unwanted) | Δ [CI] | Stock: edited / C | Δ [CI] |
| --- | --- | --- | --- | --- |
| b1 space before cursor (300) | 10.3 / 0.3 | +10.0 [+6.7, +13.7] | 32.7 / 28.7 | +4.0 [−0.3, +8.7] |
| b2 ring removed (150 own) | 0.0 / 0.0 | 0.0 | 24.0 / 30.0 | −6.0 [−11.3, −1.3] |
| b3 blank line after cursor line (300) | 0.3 / 0.3 | 0.0 | 36.3 / 28.7 | +7.7 [+4.3, +11.0] |

| Real completion sites | n | Suppression teacher / stock | Δ [CI] | EM strict | Useful |
| --- | --- | --- | --- | --- | --- |
| t2 line tail cut after a node end | 242 | 10.3 / 2.5 | +7.8 [+4.5, +11.2] | 37.6 / 21.9 | 63.2 / 61.2 |
| a4 Real-FIM insertion after a finished line | 200 | 98.5 / 31.5 | +67.0 [+60.5, +73.5] | 0.5 / 3.0 | 1.0 / 45.5 |
| a5 same, cursor is an abstain-v2 `eol` position (A2) | 200 | 99.0 / 32.0 | +67.0 [+60.5, +73.5] | 0.5 / 2.5 | 1.0 / 52.5 |
| a5_enter: the a5 sites after Enter (A2) | 200 | 4.0 / 5.5 | −1.5 [−5.5, +2.5] | 4.5 / 3.0 | 67.0 / 49.0 |

- **a5 → a5_enter, paired by site.** Teacher silence 99.0 → 4.0 (−95.0 [−98.0, −92.0]), EM +4.0 [+1.5, +7.0]. Stock silence 32.0 → 5.5.
- **Hard partition:** b2 0.0 / 20.8 and b3 0.0 / 24.2 unwanted; a5 98.8 / 29.2 suppression (168 items).

**Stop-rule sweep (A1)** (`figures/E18-stoprule-sweep.png`). Unwanted on sweep_C (300); suppression and EM on sweep_own (300). The simulated k = 3 rule fires on 0 of 11,228 stock text steps and 0 of 4,160 teacher text steps.

| k | Stock: unwanted / suppression / EM | Teacher: unwanted / suppression / EM |
| --- | --- | --- |
| 3 | 28.7 / 4.3 / 33.0 | 0.33 / 6.0 / 32.7 |
| 10 | 21.3 / 6.0 / 31.7 | 0.0 / 7.7 / 30.3 |
| 32 | 14.3 / 8.0 / 31.0 | 0.0 / 9.7 / 28.7 |
| 256–1024 | 12.7 / 9.0 / 30.0 | 0.0 / 10.7 / 27.0 |

### Step 3: real editing requests

**Sessions** (1,200 stratified states from the 9 E02 sessions, rebuilt exactly; session-bootstrap CIs; `runs/e18/results.md`):

| Group | n | silence teacher / stock | useful teacher / stock | Δ useful [CI] |
| --- | --- | --- | --- | --- |
| DONE (nothing left to type) | 27 | **100.0 / 55.6** | – | – |
| MID-IDENT (word being typed) | 400 | 1.0 / 0.8 | 79.8 / 73.0 | **+6.8 [+4.2, +8.7]** |
| COMMENT | 300 | 21.7 / 9.3 | 41.3 / 37.7 | +3.7 [−1.5, +9.7] |
| CLOSED-EOL (just-finished line) | 24 | 95.8 / 29.2 | 4.2 / 41.7 | **−37.5 [−54.2, −20.0]** |
| LINE-END | 49 | 65.3 / 26.5 | 2.0 / 18.4 | −16.3 [−32.7, −2.1] |
| MATCH-ANY (a stock or teacher answer matches the next keystrokes) | 744 | 4.6 / 0.8 | 90.7 / 85.8 | +5.0 [+1.8, +8.2] |
| **ALL** | 1,200 | 15.2 / 6.7 | **56.2 / 53.2** | **+3.1 [+1.1, +5.2]** |

**Real capture:** 8 distinct main requests. The teacher is silent on 50.0%, stock on 25.0%. That is too few to read.

**Bonus (Amendment 2): where requests fire** (`runs/e18/trigger_ratio.txt`).

- **Real capture** (14 main requests, 7 distinct states): 12 have a non-space character before the cursor at the end of the line, 1 is on a fresh line with an empty prompt, and 1 has a space or operator before the cursor at the end of the line. Of the 12, 10 are a word being typed at the end of the line (a few states, several resent). The other two may be finished lines. The sample is too small to give a ratio.
- **E02 replay** (3,436 scripted retyping states): 85 states sit on a fresh line right after Enter, against 73 states where a line has just been finished (LINE-END + CLOSED-EOL). That is structural, about one of each per retyped line, so it doesn't say how often users actually pause at the end of a finished line.
- The cost of end-of-line silence therefore rests on a5 vs a5_enter, not on this ratio.

## Deviations from protocol

- **E02 laptop request logs not available.** The task pointed at synced copies of the laptop's `runs/latency/`. None exist on the workstation (searched 2026-12-24), and the laptop has been offline since 2026-12-23 (`tailscale status`: last seen 18 h ago; ssh times out). The E02 sessions are scripted replays, so every state they could request is rebuilt exactly from the committed sessions file instead. The only real-editing requests are in the 27-request capture: 14 main requests, 8 distinct bodies.
- **a4 cursor.** No Real-FIM-Eval `add` item has its insertion at the end of a non-blank line: every insertion starts a line (12,373 after the new line's indentation, 5,506 right after a newline). a4 therefore moves the cursor to the end of the previous line, and the newline plus indentation join the middle. The document and the inserted text are unchanged. Decided at build time, before any run.
- **SAFIM in step 1** has 22,291 items, not 17,720: `block_v2` (4,571) is included.
- **t1 keywords**: "not a keyword of the item's language" is implemented as one union keyword set over all eval languages (slightly stricter). 87 of the 300 C items qualify (46 own, 41 public).
- **Sessions: stratified sample.** On these cores generation runs at about 10 tokens/s, so a cached state costs about 2.7 s for the teacher and more for stock. Instead of all 3,436 states, a sample of 1,200 is run: every DONE (27), CLOSED-EOL (24) and LINE-END (49) state, plus 300 COMMENT (of 579), 400 MID-IDENT (of 1,691) and 400 OTHER (of 1,066), seed 20261224, kept in session order. MATCH-ANY is taken within this sample. Decided after the cache check below and before any session run.
- **Cache check passed.** The first 40 states of session s00 (teacher): `cache_prompt: true` and `false` gave identical `content` on 40/40 (`runs/e18/runs/teacher/sessions-det-{cache,nocache}/`). Cached prompts took 1.0 s on average against 13.1 s uncached. The sessions therefore run cached, as planned.
- **b4 not run.** The three largest standardised coefficients of the step-1 surface model are `rest_empty` (+3.15), `prompt_empty` (−2.08) and `rest_closers` (+1.98); no prefix or suffix length feature, so the protocol's condition for b4 isn't met. (`b4_short.jsonl` was built but never run.)
- **Feature bug, fixed before use.** The first feature extraction put every empty-prompt item into `prev_closer` (in Python, `"" in ")]}>"` is true). Fixed and re-extracted at 00:22 EST, before any probe output existed. Only step 1 was affected; all numbers below are post-fix.

## Takeaways

Final, 2026-12-24 15:05 EST (parent; AbstainCheck's interim reading is kept below and in its worklog).

- **Verdict by the pre-registered rule: MIXED.**
  - **Not artifact:** t1's suppression gap is +6.9 [+2.3, +12.6], under 15. The largest b-probe shift, b1, is +10.0, under half of C's 28.3-point gap.
  - **Not "real"** either, because two conditions fail:
    - t1's gap is ≥ 5 points (+6.9);
    - b1 moves the teacher's unwanted rate by ≥ 5 points (+10.0).
  - **The other two conditions pass:**
    - DONE silence is 100% vs 55.6%;
    - MATCH-ANY silence is only 3.8 points above stock.
- **What the teacher learnt:** a real "the code here is complete" signal. It survives the cursor-only Hard split: 0.0% vs 16.8% unwanted on abstain-v2 items the shape model gets wrong. It also has a surface component: trailing whitespace, and a missing "start the next line" answer at line ends.
- **Net effect on realistic editing states is positive:**
  - across 1,200 session states, useful suggestions are +3.1 [+1.1, +5.2] points at the cost of +8.6 points more silence;
  - while a word is being typed, +6.8 useful;
  - silent on 100% of finished-code states.
- **The cost:** it is concentrated at just-finished line ends, where stock is useful on 41.7% (CLOSED-EOL) and the teacher on 4.2%. One Enter later the teacher recovers fully (a5\_enter: 67.0% vs 49.0% useful).
- **Stop-rule sweep (amendment 1):** stock's unwanted rate bottoms out at 12.7% (k ≥ 256, 9.0% suppression). The fine-tune's 0.33% at 6.0% suppression isn't reachable by tuning the stop rule.
- **Interim reading (AbstainCheck, 03:12 EST): mostly real, with a surface component.**
  - In training, the cursor shape is a strong cue (CV AUC 0.977) and it carries over to abstain-v2 (AUC 0.939), but at abstain-shaped positions it gives only even odds (44% abstain).
  - The teacher stays silent on abstain items the shape model misses (0.0% vs 16.8% unwanted on Hard).
  - It starts suggesting on 92% of items once the identifier before the cursor is unfinished (t1).
  - The surface part:
    - one trailing space recovers +10 points of unwanted (b1);
    - t1 suppression is still +6.9 above stock;
    - in SAFIM the teacher goes silent after a Python block header `:` with the body missing (17/202 vs 2/202).
- **Construction gap behind the surface part:** training never pairs "cursor at the end of a finished line" with a newline-initial answer (15 of 769 real completions at line-end SITE positions; 1 of 94 after a line-final `:`). At a line end the teacher learnt "stop, or continue this line", never "start the next line". a4, a5 and the CLOSED-EOL sessions size the cost (above).
- **Proposed decisions (confirmed by the full run):**
  1. **Phase 4 data: balance, don't delete.** Add non-abstain FIM rows whose cursor meets the abstain rule. These are a line-end cursor whose middle is the real next statement (newline-initial; Real-FIM-style insertions), plus a block-header cursor whose body is removed. Their share should leave about 50% abstain at SITE positions of both kinds. Also add trailing-whitespace variants on both sides, so a space carries no label.
  2. **Eval:** keep abstain-v2. Report its unwanted rate together with the cursor-only Hard split, t1-style contrast pairs (C20 = silent on the original *and* completing the contrast), and a Real-FIM boundary set (a5) as the suppression side, instead of own-repo-v2 suppression alone. Only 14% of own-repo-v2 items are abstain-shaped, so its 4.5% suppression says little about the boundary.
  3. **C20 wording:** "silent where the code is complete" holds on contrast pairs. Scope it to llama.vscode-triggered positions, and state the end-of-line cost once a4 and a5 are in.
