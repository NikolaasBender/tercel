# AbstainCheck work log, 2026-12-24 (E18)

Append-only. Times EST. Task from Main: decide whether the E05 teacher's abstain-v2 drop (28.00% → 0.38% unwanted) is real behaviour or a learnt construction artifact (D040 risk; C20 provisional). CPU only (cores 8–15, 8 threads, 8G scope); the GPU runs E07.

## until 00:11 Reading and protocol
- Read CLAUDE.md, D018, D029, D040, eval-sets.md, data.md, `runs/teacher/selection/selection.md`, `fim.py` (`sample_abstain_cursor`, `make_fim`), `abstain.py` (`positions`), `infill_format.py`, `ownrepo_common.py`, `latency.py`.
- Construction, as read from the code:
  - Training abstain (`sample_abstain_cursor`): 70% end of *any* non-blank line with a non-blank line somewhere after it (cursor after trailing whitespace, comments included); 30% before a closing run `[)\]};:,'"`>]{1,8}$` with non-blank text before it. Target = end token only. Never a whitespace-only line prefix.
  - Eval abstain (`positions`): end of a non-comment line where a named node that starts at a line's indentation ends; or before `^[)\]}>]+[;:,]?\s*$` where the character before is not in `NOT_BEFORE` and ends a node. Files must parse.
  - Shared: cursor at a line end or before a closers-only rest, non-empty line prefix, complete file. Non-abstain training cursors reach those spots rarely (AST spans start at nodes; random spans hit a line end ~1/line length).
- CPU speed check (teacher, 6 abstain-own items, `runs/e18/speedtest/`): ~315 prompt tok/s at 8 threads; 59 s for 6 items of 2.1k–5.3k tokens.
- E02 laptop logs: no synced copy on the workstation (`fd` over /home, /tmp); laptop offline (`tailscale status`: last seen 18 h ago, ssh timeout). Using the committed sessions file to rebuild every keystroke state, and the 27-request real capture (`data/captures/ws-2026-12-21.jsonl`).
- Wrote the E18 protocol ([E18](../../experiments/E18-abstain-artifact-check.md)) before any probe run.

## 00:11–00:35 Tooling, items, step 1
- `src/tercel/eval/e18.py` (build / run / features / analyse) and `scripts/e18_run_all.sh` (queue, stock and teacher alternating per set). Not committed (no commits in this task).
- `uv run python -m tercel.eval.e18 build` → `runs/e18/items/` (`build-stats.json` has n and sha256 per set): C 300, b1 300, b2 150, b3 300, b4 300 (not run), t1 87, t2 242, a4 200, sessions_all 3,436, sessions 1,200 (stratified), capture 8. Two builds gave identical sha256 for every probe set.
- a4 first came out empty: no Real-FIM add insertion sits at a line end (prompt ends with whitespace-only indentation 12,373, with "\n" 5,506). Fixed by moving the cursor to the previous line's end (same document). Deviation in E18.
- Cache check (teacher, first 40 states of s00): `content` identical 40/40 between `cache_prompt` true and false; prompt 1.0 s vs 13.1 s. Generation ~10 tok/s on cores 8–15 (other eval on 0–7). → sessions sampled to 1,200 states (deviation).
- `e18 features` (taskset 8–15, 8G scope, 101 s): train 27,056 PSM FIM examples from the 12,208 rows E05 saw (abstain 1,852); eval abstain 800, own-repo 800, SAFIM 22,291.
- Bug: empty prompt counted as `prev_closer` (`"" in ")]}>"`). Fixed, re-extracted 00:22, before any probe output.
- Step 1 (`e18 analyse` → `runs/e18/results.json` `step1`):
  - surface logistic regression, 5-fold CV AUC 0.977 in training; applied unchanged, abstain-v2 vs own-repo-v2 AUC 0.939. All features: 0.979 / 0.946.
  - one-line SITE rule (non-empty line prefix, line rest empty or closers-only, character before not space/opener/operator): 82.7% of training abstain examples, 7.66% of non-abstain FIM; **precision 44%**: at SITE positions training has 1,931 real completions vs 1,531 abstain. abstain-v2 is 99.75% SITE, own-repo-v2 14.25%, SAFIM 1.0%.
  - own-repo-v2 SITE items (114): teacher silent 9.65%, stock 8.77%.
  - b4 condition not met (top-3 coefficients rest_empty, prompt_empty, rest_closers).
- 00:26 launched `systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 scripts/e18_run_all.sh > runs/e18/queue.log`.
- 00:28–00:32 (exploratory, while the queue runs) added `middle_nl` (training middle starts with a newline) and a colon-at-line-end breakdown to the analysis; re-extracted (same counts). Findings:
  - SITE positions at a line end in training: 1,860 = 1,091 abstain + 769 real completions, and only **15** of those 769 middles start with a newline (same-line continuations like `(args)`, `.attr`). At a finished line's end, training says "end token" or "continue this line", almost never "start the next line".
  - Cursor right after a line-final `:` in training: 94, of which 86 abstain (82 with an indented next line), 1 real completion starting with a newline.
  - SAFIM: 202 Python block items put the cursor right after a header `:` with the body missing (next line never indented). Teacher (infill, argmax) empty on 17, stock on 2. These are the 15 teacher-only silences among SAFIM's 208 high-score items.

## 01:15–01:40 Amendment 1 (Main, after lit-abstain.md)
- Main asked for: (1) stop-rule constant sweep, stock vs teacher, unwanted vs suppression; (2) Real-FIM Add pre-commit insertion points that satisfy the abstain cursor rule; (3) the cursor-only classifier as a standing baseline, with C20 reported on its Hard items.
- Written into E18 as Amendment 1 at 01:20, before any output of the new sets and before reading the stock C outputs. Teacher C on CPU had been read: 1/300 unwanted, 300/300 `content` identical to the GPU run.
- The constant k (3 in `3·p_eog·n > p_txt`) is hard-coded in `llama_sampler_infill_apply` (`third_party/llama.cpp/src/llama-sampler.cpp:4077`), so it can't be set per request. For k ≥ 3 the k-path is the k = 3 path cut at the first step where the k-rule fires, so the sweep is simulated exactly from the raw top-40 probabilities (`n_probs: 40`, `post_sampling_probs: false`) logged along the k = 3 path. EOG ids for Qwen: 151643, 151645, 151662, 151663, 151664 (`llama-vocab.cpp` eog rules). Format check on 2 sweep_own items (`runs/e18/runs/teacher/sweep_own-fmtcheck/`): the final EOG step is present and the rule fires only there.
- New sets: `a5_boundary` (200; Real-FIM add pre-commit, cursor = `abstain.positions` eol), `sweep_C` (= C), `sweep_own` (300 own-repo-v2, seed 20261224). Earlier sets rebuilt byte-identical.
- 01:2x stopped the old queue loop (stock C kept running) and queued the new order (`scripts/e18_run_all.sh`) to start once stock C finishes. A bad edit briefly removed the script's `for s` line; fixed before it ran (`bash -n` ok).

## 01:34–01:53 C and t1 (CPU)
- C (300): teacher unwanted 0.33% (1/300; `content` identical to the GPU run on 300/300), stock 28.67% (GPU 29.0%). Gap 28.33 points [−33.3, −23.3]; the b-rule threshold (half the gap) is 14.2 points.
- t1 (87, unfinished identifier, same cursor shape): suppression teacher 8.05%, stock 1.15%, Δ +6.9 [+2.3, +12.6], 6 discordant. EM strict teacher 80.5%, stock 66.7%. Silent on the complete original vs the unfinished one: teacher 98.9% → 8.0%, stock 69.0% → 1.1%.

## 01:53–03:15 b1, interim write-up
- Main: run everything, including the full 1,200-state session sample. Send an interim after b2, b3 and sweep_C.
- b1 (space before cursor, 300): teacher unwanted 10.3% (C 0.3%; +10.0 [+6.7, +13.7]), stock 32.7% (C 28.7%; +4.0 [−0.3, +8.7]). 22 of the teacher's 31 new suggestions are trailing comments. Below the 14.2-point artifact bar.
- `e18 analyse` (03:12) also wrote `runs/e18/cursor_baseline.json` and the Hard/Easy table. abstain-v2 Hard (411): teacher 0.0% vs stock 16.8% unwanted. SAFIM Hard (208): suppression 8.2 vs 1.0.
- The E18 page has interim results and takeaways. Still queued at 03:15: b3 (teacher running), b2, a5_boundary, sweep_C, sweep_own, t2, a4, capture, sessions. ETA ~14:00–15:00 EST.
- Resume if the queue dies: `systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 scripts/e18_run_all.sh >> runs/e18/queue.log 2>&1`. Finished sets are skipped, and partial sets resume. Then `uv run python -m tercel.eval.e18 analyse` → `runs/e18/results.md` and `figures/E18-stoprule-sweep.png`.

## 05:20–15:05 Amendment 2, queue end, final tables
- Amendment 2 (Main, 05:25, before stock a5 output existed): `a5_enter` = the a5 sites after Enter with VS Code-style auto-indent (matches the real indentation on 199/200). Queue restarted with a5_enter right after a5; finished sets were skipped.
- Bonus ratio → `runs/e18/trigger_ratio.txt` (too weak to weight the cost).
- Queue ended 14:59:47. `e18 analyse` at 15:05 → `runs/e18/results.{json,md}`, `figures/E18-stoprule-sweep.png`, `runs/e18/cursor_baseline.json`.
- Key numbers:
  - a5 silent teacher 99.0 / stock 32.0; a5_enter 4.0 / 5.5, useful 67.0 / 49.0.
  - a4 98.5 / 31.5.
  - t2 suppression 10.3 / 2.5, EM 37.6 / 21.9.
  - b2 and b3: teacher 0.0 change; stock −6.0 and +7.7.
  - Sweep: stock floor 12.7% unwanted at 9.0% suppression; teacher 0.33% at 6.0%.
  - Sessions: DONE 100 / 55.6, MATCH-ANY silence +3.8, ALL useful +3.1 [+1.1, +5.2], CLOSED-EOL useful 4.2 / 41.7.
- Verdict by the fixed rule: mixed (t1 +6.9 and b1 +10.0 fail the "real" bar; neither reaches the "artifact" bar). Main wrote the Takeaways and verdict section concurrently. I filled in the Step 2 final tables only, to avoid overwriting it.
