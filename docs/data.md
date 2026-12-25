# Data card: tercel FIM training data (Phase 1)

**Status (2026-12-24, 19:30 EST):** v1 full build done and validated (2026-12-23; manifest `34a9c0ee…`). **v2 teacher and distill shards** with the abstain rebalance (D043/D044) were built twice, byte-identical, validated and verified token-exact; manifest `data/shards/manifest-v2.json` `e124ed2a…` (see "v2 (D043/D044)" below). val and warmup stay v1. Work logs: [2026-12-24-Data2.md](journal/worklogs/2026-12-24-Data2.md), [2026-12-22-Data2.md](journal/worklogs/2026-12-22-Data2.md), [2026-12-20-Data.md](journal/worklogs/2026-12-20-Data.md).

## Sources and licenses

| Source | Revision | Use | License / terms |
| --- | --- | --- | --- |
| [bigcode/the-stack-dedup](https://huggingface.co/datasets/bigcode/the-stack-dedup) v1.2, 10 language subsets (1,164 parquet files, 221 GB) | `17cad72c886a2858e08d4c349a00d6466f54df63` | training code ([D010](decisions.md#d010-corpus-the-stack-dedup-v12-weighted-toward-nicks-and-safims-languages)) | permissively licensed files only; gated terms of use (accepted by Nick 2026-12-20). The shards are derived data: publish the pipeline, not the shards. |
| [gonglinyuan/safim](https://huggingface.co/datasets/gonglinyuan/safim) (all 5 files) | `be132cc15372e90b6f03a608e77f2d940e384edb` | decontamination only | MIT |
| [gonglinyuan/real_fim_eval](https://huggingface.co/datasets/gonglinyuan/real_fim_eval) (add, edit) | `a36062544c7ed6c4e5ffb8dad8536fc7777e1f36` | decontamination only | see its dataset card |
| Own-repo manifest `evals/manifests/ownrepo-files.json` (356 files, 9 repos) | from EvalSets | decontamination only | private, never in training |
| Tokenizer `Qwen/Qwen2.5-Coder-0.5B` | `8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301` | tokenization | Apache-2.0 |

All of The Stack's language subsets are downloaded, not a sample of shards: one repo's files are scattered across shards (python shard 0 holds 90,016 files from 77,291 repos), and extra context needs whole repos. Every parquet is checked against its Hugging Face LFS sha256 (`python -m tercel.data.verify_download`) before use.

## Pipeline

`python -m tercel.data.build {index,scan,build,report,validate} --config configs/data.toml` ([build.py](../src/tercel/data/build.py)):

1. **index**: a 13-gram index of every eval document ([decon.py](../src/tercel/data/decon.py)).
2. **scan** (per parquet file): repo-level selection by a stable hash of the repo name; metadata filters over **all** files (population counts); for selected repos, an integrity check (git blob sha1 of the content must equal The Stack's `hexsha`, then strict UTF-8 decoding), content filters and decontamination; survivors are bucketed by repo hash.
3. **build** (per bucket): each repo goes to one split (val/teacher/distill/warmup, by hash, so the splits are repo-disjoint); one example per file until each split's per-language token quota is met; packing into shards.
4. **report** and **validate**: counts, mix, example statistics, sha256 re-verification of every shard, and decoding of sampled examples checked against the original Stack files.

## Filters

Removal attribution is "first filter that fired" (the order in the table); the report also stores every filter that fired, for overlaps. Pilot (post-fix, 2026-12-22) population: 1,005,215 files (shard 0 of each language); candidates (25% of repos): 251,405 files, 1,118.7 MB.

| Group | Filter | Pilot: removed from candidates (first fired) | Files any-fired | Notes |
| --- | --- | --- | --- | --- |
| Integrity | git blob sha1 ≠ `hexsha` | 478 (0.19%), 2.9 MB | 478 | Stable dataset mismatches, identical in both post-fix builds: c-sharp 296 (1.1% of its candidates), c 84, cpp 31, shell 28, typescript 17, java 12, javascript 4, python 4, go 2, rust 0. Pre-fix there were 479, and the per-language counts varied between runs (python 4 vs 6, java 12 vs 13): those extra rows were RAM flips. In c-sharp shard 0 overall 1,069 of 101,303 rows mismatch, none explained by a UTF-8 BOM or CRLF, often with `size` ≠ content length, i.e. content re-encoded by The Stack |
| Repo exclusion | `NikolaasBender/*`; own-repo names (any owner); 228 Real-FIM-Eval repos | 2 (Real-FIM-Eval repos) | 2 | population: 88 files in Real-FIM-Eval repos, 0 in Nick's |
| Quality | avg line length > 100 | 2,326 | 2,332 | StarCoder-style, on The Stack's precomputed stats |
| | max line length > 1000 | 562 | 563 | |
| | alphanumeric fraction < 0.25 | 210 | 215 | |
| | size > 200 KB | 244 | 247 | |
| | fewer than 5 lines | 10,416 | 10,416 | |
| | auto-generated marker in the first 2 KB | 5,733 (61 MB) | 5,733 | |
| CP (path) | Codeforces (`codeforce`, `cf1660a`, `cf/<digits>`) | 170 | 170 | population 708 |
| | problem-id file/dir name (`1660A.cpp`, `1669F/`) | 10 | 54 | population 234 |
| | stdin judges/contests (atcoder, codechef, spoj, uva, kattis, usaco, luogu, poj, hdu, acm/icpc, olympiad, competitive programming, online judge, …) | 744 | 794 | population 3,233 |
| | interview sites (leetcode, hackerrank, codewars, lintcode, …) | 1,527 | 1,596 | population 6,495 |
| CP (content) | "codeforces" anywhere | 11 | 34 | |
| | judge URLs | 71 | 435 | |
| | stdin-solution templates (per language: C++ `bits/stdc++`/`sync_with_stdio` + `cin`/`scanf`; Python ≥ 2 `int(input())`/`input().split()` in < 300 lines; Java `Scanner/InputStreamReader(System.in)` + tokenizer/`nextInt` + `main`; C# `Console.ReadLine` + `int.Parse` + `Split` + `Main`; Go `bufio…os.Stdin` + `fmt.Fscan`; Rust `stdin()` + `parse::<int>`; JS/TS `process.stdin` + parsing) | 427 | 774 | samples: mostly judge solutions and course exercises (SoftUni C#), some false positives (Advent of Code Rust, CLI tools) |
| Decontamination | SAFIM (all splits), 13-gram containment ≥ 0.5 either direction | 1 | 1 | |
| | Real-FIM-Eval post-commit files | 213 (1.6 MB) | 223 | |
| | Own-repo files | 1 | 1 | a Nuxt config boilerplate match |
| **Total** | | **23,146 removed, 228,259 kept (90.8%)** | | |

Decontamination score histogram over candidates (max containment, either direction): ≥ 0.1: 3,952; ≥ 0.2: 1,369; ≥ 0.3: 482; ≥ 0.5: 225; ≥ 0.8: 3. Index: 35,800 unique eval texts, 37.7M (n-gram, doc) pairs, 66,244 boilerplate 13-grams (in > 10 eval docs) dropped.

**Why the CP filter and not dates.** SAFIM's Codeforces items are submissions from April 2022 to January 2023. The Stack v1 selects repos by GitHub events up to 2022-03-31 (max event datetime in python shard 0: 2022-03-31T23:59:46Z), but file contents were cloned later. The pilot found `zubtsov/competitive-programming/codeforces.com/1669F/solution.py`, i.e. Codeforces contest 1669, April 2022. The heuristics are deliberately broad: they remove all stdin-judge code, not only Codeforces, because SAFIM's programs share that format and its problem style. The SAFIM-window counter (`cf_problem_id_in_safim_window`, Codeforces path plus contest 1660–1779) found 1 file in the pilot population.

## FIM transform

([fim.py](../src/tercel/data/fim.py)) Every FIM example is exactly the llama-server prompt for the llama.vscode request a user would send with the cursor at the start of the middle (middle not typed yet), followed by `middle + <|endoftext|>`; see [infill-format.md](infill-format.md). The format is verified token-exact against llama-server (688/688 requests on the post-fix CPU build, 2026-12-22, including 8-chunk rings and non-NFC text).

| Setting | Value | Why |
| --- | --- | --- |
| FIM rate | 0.9 (teacher, distill, val); 0.5 (warm-up) | deployment is 100% FIM; 10% plain left-to-right code keeps the base model's L2R ability (AST-FIM used 70/30 in pretraining). The warm-up is next-token training "with the FIM transform on", so it uses an even mix |
| Span types | AST 63% (half single-node, half aligned-span, per AST-FIM), random character spans 30% of non-abstain FIM, abstain 7% | random spans cover mid-token cursors (plan's 30%); AST-FIM's reference code (`gonglinyuan/ast_fim`) was not public (404), so the algorithm is re-implemented from the paper |
| Middle length | ≤ 1024 bytes while sampling, ≤ 256 tokens after tokenizing (log-uniform random spans) | llama.vscode stops at n_predict = 128 |
| Abstain | 7% of FIM examples: cursor at the end of a complete non-blank line (70%) or before a short closing remainder like `)`/`);` (30%); target = only `<|endoftext|>` | the end token is what llama-server's generation stops on (EOG); an empty answer makes llama.vscode show nothing |
| SPM share | 5% of FIM examples (server `--spm-infill` layout) | llama-server sends PSM unless `--spm-infill`; a small share keeps that flag usable while the teacher, which is trained on PSM, gives sensible logits on almost every distillation example |
| Whitespace-only line prefix | target starts with that indentation | llama.vscode sends prompt "" and strips the indentation from the answer |
| Extra context | ring of 0 (10%), 1 to N/2 (30%), or N/2+1 to N (60%) chunks, with N = `ring_n_chunks` = **8** in the tercel preset ([D021](decisions.md#d021-tercel-editor-preset-8-ring-chunks-4096-token-training-sequences); the pilot used 16, the extension default). Chunks are picked like llama.vscode does: 32-line slices, 35% from the current file's far regions and the rest from other files of the same repo. Oldest chunks are dropped whole until the example fits; the report counts these (`chunks_dropped_to_fit`) | filenames are absolute workspace paths: `/home/<u>/…` 70%, `/Users/<u>/…` 20%, `c:\Users\<u>\…` 10% (the real capture uses `/home/nick/…`) |
| Server budgets | rendered for `-b 1024 -c 32768` (llama.vscode preset) | prefix ≤ 768, suffix ≤ 254 − len(prompt) tokens, as the server cuts them |

**Sequence length 4096.** With the preset budgets, the current-file window alone is up to about 1,020 tokens (768 + 254). The real capture (journal 2026-12-22) measured about 400 tokens per ring chunk: a full 16-chunk ring reached 6,412 tokens of extra context and 7,198 in all, which doesn't fit 4,096. The tercel preset therefore uses 8 chunks (about 3.2k tokens), which fits together with the window in most examples. Examples never cross sequence boundaries; oversized rings lose their oldest chunks whole, as a smaller ring would, and are never cut mid-chunk.

## Shard format

`data/shards/<split>/b<bucket>-<k>.{tokens.npy (uint32 [n_seq, 4096]), flags.npy (uint8), index.parquet, sha256.json}` ([pack.py](../src/tercel/data/pack.py)). Flag bits: 1 = LOSS (middle + end token for FIM; every token for L2R), 2 = REAL (not padding: the "all tokens" objective of E09), 4 = DOC_START (reset attention/positions per example). Pad id = `<|endoftext|>` with flags 0. Best-fit packing over 64 open sequences. `manifest.json` lists every shard with its sha256; `Shard(stem, verify=True)` re-checks on load.

## Full build (`configs/data.toml` sha `adc0a715…`, 2026-12-23 01:01–02:57 EST, tercel `e0eb9b1-dirty`, workstation after the RAM fix)

The build ran as 128 buckets with 4 workers inside `systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0`. Peak memory was 6.07 GiB total PSS and 1.89 GiB for the largest single process. Build time was 6,825 s. `report.json`, `manifest.json` (sha `34a9c0ee…`, 512 shards), `validate.json`, `filter_samples.json` and `spotcheck.md` are in `data/shards/`, 17 GB in all.

| Split | Target | REAL tokens | LOSS tokens | Seqs × 4096 | Examples | Failed | Pad |
| --- | --- | --- | --- | --- | --- | --- | --- |
| val | 10M | 9,149,463 | 684,289 | 2,471 | 6,298 | 1 | 9.6% |
| teacher | 500M | 501,327,140 | 37,935,138 | 124,745 | 322,976 | 69 | 1.9% |
| distill | 1B | 1,001,367,152 | 74,767,392 | 248,462 | 641,035 | 138 | 1.6% |
| warmup | 2B | 2,001,327,636 | 695,753,710 | 490,869 | 1,634,391 | 290 | 0.5% |

- **Language mix achieved** (REAL tokens, all three training splits within 0.02 points of [D010](decisions.md#d010-corpus-the-stack-dedup-v12-weighted-toward-nicks-and-safims-languages)): Python 39.9%, TypeScript 12.0%, C++ 12.0%, Java 10.0%, JavaScript 8.0%, C# 5.0%, C 4.0%, Go 3.0%, Rust 3.0%, Shell 3.0%.
- **FIM example stats** (distill; teacher and warmup within a fraction of a point):

  | Statistic | Value |
  | --- | --- |
  | Mean length | 1,562 tokens |
  | Mean ring chunks | 4.5 |
  | No chunks | 11.8% (pilot: 54%) |
  | Full 8-chunk ring | 13.7% |
  | Chunks dropped to fit 4,096 | 0.9% |
  | Abstain | 7.0% |
  | SPM | 5.0% |

  Whole repos give the extra context the pilot lacked, so the open issue about thin extra context is resolved.
- **Validation:**
  - every one of the 128 shards per split re-verified by sha256;
  - 300/300 sampled examples per split decode to a window of their source file, and 300/300 pass the git-blob sha1 check;
  - every FIM example ends with the end token, and every abstain example has an empty middle.
- **"Failed"** counts examples whose FIM transform found no valid span after 4 attempts or didn't fit the sequence; they are skipped, not truncated.

## v2 (D043/D044): abstain rebalance, teacher-v2 and distill-v2

`configs/data-v2.toml` (sha `68608a6b…`), built 2026-12-24 18:41–18:57 EST on CPU cores 8–15 in a 16 GiB memory-capped scope (peak 7.2 GiB PSS, 7 workers), tercel `2d2dc7e-dirty`, data code sha256 `c63f6273…` (`code_sha256` in `report-v2.json`; `src/` is not tracked in git). Work log: [journal/worklogs/2026-12-24-Data2.md](journal/worklogs/2026-12-24-Data2.md).

**What changed, and why.** E18 found that v1 never pairs a cursor at the end of a finished line with a newline-initial answer (15 of 769 real completions at line-end SITE positions), so the teacher learnt to wait for Enter there; and that a trailing space alone moves its silence (+10 points unwanted). v2 changes only the FIM span mix:

- **Next-line rows** (non-abstain, 3.9% of FIM rows) at abstain-shaped cursors, newline-initial with real indentation:
  - `nextline_eol`: cursor at the end of a finished non-blank line (SITE "eol"); middle = the following whole statement(s), up to a statement boundary, with code after it (Real-FIM-style insertion);
  - `nextline_block`: cursor right after a block header (`:` / `{`) whose body was removed; middle = the body.
- **More abstain rows** (12.0% of FIM rows, v1 7.0%; line-end share 0.54, v1 0.70): needed for 50/50 before closers, where v1 had only 28% abstain.
- **Trailing-whitespace variants** (2.5% of FIM rows): a space (80%), two spaces or a tab inserted before the cursor on abstain rows (10% of them) and next-line rows (33%), so both labels get about as many.
- **Unchanged:** the scan (same source files, repos, splits, filters, decontamination, CP exclusion), token budgets, language mix, PSM/SPM 5%, ring of 0–8 chunks, `/infill` formatting. val and warmup stay v1. The v1 shards are untouched, and the v2 code rebuilds v1 bucket 0 bit for bit.

| Split | Dir | REAL tokens | LOSS tokens | Seqs | Examples (psm / spm / l2r) | Pad | Failed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| teacher | `data/shards/teacher-v2` | 501,291,646 | 36,818,947 (v1 37,935,138) | 124,730 | 275,876 / 14,456 / 32,369 | 1.9% | 65 |
| distill | `data/shards/distill-v2` | 1,001,343,640 | 73,264,436 (v1 74,767,392) | 248,529 | 548,271 / 28,809 / 64,037 | 1.6% | 167 |

Language mix within 0.1 point of D010 in both splits. Example length (all rows) mean 1,553 / 1,562 tokens (v1 1,552 / 1,562), p50 1,488 / 1,504, p90 2,871 / 2,876; middle mean 33 tokens (v1 36).

**SITE balance** (E18's rule, recorded per row; teacher / distill; v1 figures from E18's training view):

| Position | rows | abstain share | real completions starting with a newline | v1 |
| --- | --- | --- | --- | --- |
| line end (SITE eol) | 27,788 / 55,819 | 50.5% / 50.1% | 6,576 of 13,754 / 13,305 of 27,840 | 59% abstain; 15 of 769 newline-initial |
| before closers (SITE close) | 22,827 / 45,299 | 50.9% / 50.9% | 1,499 / 2,759 | 28% abstain |
| trailing whitespace before the cursor | 7,228 / 14,373 | 48.7% / 48.0% | | none |

Spans (teacher / distill): ast_single 85,502 / 169,655; ast_aligned 82,015 / 162,406; random 76,923 / 153,395; abstain_line_end 18,871 / 37,801; abstain_closing 15,819 / 31,253; nextline_eol 8,475 / 17,296; nextline_block 2,727 / 5,274.

**Manifest:** `data/shards/manifest-v2.json`, sha256 **`e124ed2aa4c6211b7fab50a78c2e513a46ce1b67149c62ac41c0ea58ecc326ae`** (stems `teacher-v2/b000-00000` …; provenance is `code_sha256` + `config_sha256`, no date or git rev, so rebuilds compare byte for byte). Report, validation and spot checks: `data/shards/{report,validate,validate-v2rows}-v2.json`, `spotcheck{,-v2rows}-v2.md`. Trainers wait for `data/shards/{teacher,distill}-v2/READY`, written only after every check below passes.

**Checks** (all passed; `runs/data/v2/build_v2.log`):
- **Built twice:** A (`data/shards`, 18:41–18:57) and B (`data/work/v2-b`, 18:58–19:14), same code and config: all 512 + 512 shard files, the 128 bucket stats and `manifest-v2.json` byte-identical. An earlier build from the same generation code (try 1, before the manifest-provenance change) also gave the same 256 shard sha256s.
- **v1 unchanged:** with the v2 code, `configs/data.toml` rebuilds v1 bucket 0 of all four splits bit for bit.
- **Validation, 300 random rows per split:** 128/128 shards sha256-verified; 300/300 windows in their source files and 300/300 blob sha1; every FIM row ends with the end token; abstain middles empty.
- **Validation of the new rows, 300 per split drawn only from next-line and trailing-whitespace rows:** 300/300 windows in the originals once the inserted whitespace is removed; 145 / 152 whitespace rows insert only whitespace; 224 / 225 next-line middles are newline-initial.
- **verify_infill on v2-shaped cursors** (CPU build, llama.cpp `6a72ead8`, `--n-v2 150 --seed 2`, fim-preset and spm servers): **300/300 token-exact**. Each server saw 50 next-line, 50 block-body and 50 abstain cursors, 91 of them with trailing whitespace (`runs/data/v2/verify_infill_v2/`).
- **Tests,** twice after the final code: 35 passed, 1 skipped.

## Pilot results (`configs/data-pilot.toml`, 2026-12-22 15:08–15:15 EST, tercel `156318f-dirty`, workstation after the RAM fix)

Shard 0 of each language, 25% of repos, 8 buckets, ring of 8 chunks ([D021](decisions.md#d021-tercel-editor-preset-8-ring-chunks-4096-token-training-sequences)), tokenization without Unicode normalization (D024, see [infill-format.md](infill-format.md)). Built twice (A and B, separate work and output dirs, `runs/data/postfix/pilot_ab.sh`, 8 workers); work log [journal/worklogs/2026-12-22-Data2.md](journal/worklogs/2026-12-22-Data2.md).

| Split | Target | REAL tokens | LOSS tokens | Seqs | Examples (psm / spm / l2r) | Pad | Disk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| val | 1M | 1,074,930 | 118,042 | 272 | 980 / 45 / 102 | 3.5% | 5.7 MB |
| teacher | 2M | 2,079,656 | 271,027 | 518 | 1,865 / 83 / 203 | 2.0% | 11 MB |
| distill | 3M | 3,075,262 | 385,782 | 762 | 2,757 / 144 / 336 | 1.5% | 16 MB |
| warmup | 4M | 4,082,526 | 1,879,707 | 1,007 | 2,125 / 111 / 2,111 | 1.0% | 21 MB |

Token mix achieved (distill): python 39.2%, typescript 12.0, cpp 12.0, java 10.0, javascript 7.9, c-sharp 5.2, c 4.4, go 3.1, rust 3.2, shell 3.1 (target 40/12/12/10/8/5/4/3/3/3). Python runs slightly short because each small per-bucket quota overshoots by up to one example.

FIM example statistics (distill; the other splits are within a few percent): middle mean 36 tokens (p50 12, p90 115), 143 characters; prefix mean 276 tokens (p90 = 768, the server budget); suffix mean 139 (p90 254); SPM 5.0%; abstain 6.9%; prompt empty 41.5%; auto-trigger possible (line rest ≤ 8 chars) 67.0%; prefix cut by the server budget 16.3%, suffix cut 37.2%.

**Ring and length (D021), FIM examples, val / teacher / distill / warmup:**

| | val | teacher | distill | warmup | pre-fix distill (16-chunk ring) |
| --- | --- | --- | --- | --- | --- |
| no chunks | 54.4% | 53.6% | 54.9% | 50.8% | 54.2% |
| full ring (8 chunks) | 4.5% | 4.0% | 4.4% | 4.9% | 0.3% (16 chunks) |
| chunks dropped to fit 4,096 | 0.7% | 0.7% | 0.6% | 1.5% | not measured |
| chunks mean (p90) | 1.8 (6) | 1.8 (6) | 1.8 (6) | 1.9 (7) | 2.8 (10) |
| example length mean / p50 / p90 (all examples, tokens) | 954 / 584 / 2,515 | 967 / 574 / 2,497 | 950 / 605 / 2,447 | 939 / 508 / 2,541 | 1,232 / 626 / 3,824 |

Extra context stays thin in the pilot because it sees shard 0 only, so most repos are represented by a single file; the full build sees whole repos. With 8 chunks, oversized rings are rare (0.6–1.5% of FIM examples lose old chunks to fit 4,096 tokens), and examples are about 23% shorter on average than with 16 chunks, so a split of the same token budget holds about 28% more examples (distill 3,237 vs 2,533).

**Validation** (`build validate`, 300 random examples per split): all 32 shard files re-verified by sha256; 1,200/1,200 decoded windows are substrings of the original file; 1,200/1,200 source files pass the git blob sha1 check; every FIM example ends with the end token, and abstain examples have exactly an empty middle. Spot-decoded examples: `data/shards-pilot/spotcheck.md`. (Before the D024 fix, one sampled L2R window failed this check: the file had U+2000 and the HF tokenizer had normalized it to U+2002. That is how the normalization mismatch was found.)

**Determinism (A/B):** every shard file, the manifest, `filter_samples.json`, the bucket stats and all scan outputs are byte-identical between A and B; `report.json` and `validate.json` differ only in their `date`/`seconds` fields. **Manifest sha256 `960644272dfa1ccdbe7e071730bc3abac44e06a319f2479310ff532fff7f54cb`.** (The manifest no longer carries a timestamp, so it is reproducible.)

**Memory** (1 s samples of the process tree, 8 workers): scan 4.7–4.8 GiB PSS in all (largest process 1.17 GiB RSS, including the 0.45 GB eval index shared copy-on-write), build 5.5–5.6 GiB (largest 0.98 GiB), validate 1.1 GiB.

### Pre-fix pilot (superseded)

2026-12-20 23:26–23:29 EST, tercel `f099604-dirty`, on the faulty RAM, ring of 16 chunks, NFC-normalized tokenization: val/teacher/distill/warmup REAL 1,093,029 / 2,125,172 / 3,121,499 / 4,102,695 tokens; distill examples 2,179 psm / 100 spm / 254 l2r; mix within 1 point of the targets; 1,200/1,200 validated windows; A/B 87 of 96 shard files identical, the other 9 traced to RAM flips in the scan (integrity-failure rows python 4 vs 6, java 12 vs 13). Manifest sha256 `8d3fcf4e…` (with a timestamp, so never reproducible). The post-fix pilot differs because of D021 (the ring), D024 (1 example), the manifest timestamp, and one javascript row that failed integrity only because of a flip. Its filter counts are otherwise identical, and the eval index (`48374e06…`) was reproduced exactly.

## Open issues

- **Full build in progress.** Scan finished 2026-12-22 18:19 (8 workers, uncapped, peak 5.0 GiB PSS): 99,055,823 population files; 15,729,436 candidates (81.6 GB); 14,427,783 kept (91.7%, 56.8 GB); decontamination removed Real-FIM 9,020, SAFIM 253, own-repo 27; integrity 35,315 (0.22%, C# 21,656). Build, report and validate are held until Main's "E04 chain done" (flag file `runs/data/postfix/GO_BUILD`), then run by `runs/data/postfix/full_rest.sh` inside a capped user cgroup, `systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0`, with **4 build workers** (the workstation's 48 GB is shared with E01/E04; an OOM kill at 16:51 hit E04). Mix vs D010, the full filter table, no-chunk share, `full_ring` and `chunks_dropped_to_fit` go here when `data/shards/report.json` exists.
- **Extra-context coverage.** The pilot's thin context (52% of its kept files in single-file repos) came from seeing shard 0 only. In the full scan (2026-12-22, `runs/data/postfix/scan_stats_full.json`), single-file repos hold only 2.2% of kept files, and 84% of kept files sit in repos with ≥ 9 kept files (files per repo p50 3, p90 26, p99 142). Check the no-chunk share in `data/shards/report.json`; prefer multi-file repos only if it stays high.
- **Non-NFC text (D024)** at full scale: 2,067 of 14,427,783 kept files (0.0143%).
- **Auto-trigger realism.** 33% of FIM cursors have a line rest longer than 8 characters, so they would only fire on a manual trigger. Consider down-weighting them.
- **Integrity mismatches that are not RAM flips.** Post-fix, the 478 pilot mismatches are identical in both builds, and C# shard 0 has exactly the pre-fix 1,069 of 101,303 mismatching rows. None is explained by re-encoding the content as cp1252, latin-1, UTF-16, UTF-8 with BOM, cp1251, GBK, Shift-JIS, EUC-KR, cp437 or cp850 (with or without CRLF); 353 of them have `size` equal to the content length, some pure ASCII. So the content is text whose bytes are not the blob `hexsha` names (probably a different version of the file). The filter still drops them (0.19% of candidates, 1.1% of C#). Proposed: keep dropping them, since every parquet is now sha256-verified and the sha1 check is the only per-row proof that the text is the file it claims to be; report the bias.
