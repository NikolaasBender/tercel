# Data card: tercel FIM training data (Phase 1)

**Status (2026-12-20, 23:45 EST):** the pipeline is implemented and tested, and a 10M-token pilot is built and validated. **The full build has not run.** The workstation's RAM was found faulty the same evening (bit flips confirmed by Main's RAM test and by this pipeline; see below), and Main stopped artifact generation on it. Every number on this page comes from the pilot, which is **pre-fix and untrusted** (shard 0 of each language only) and must be regenerated after the fix. Work log: [journal/worklogs/2026-12-20-Data.md](journal/worklogs/2026-12-20-Data.md).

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

Removal attribution is "first filter that fired" (the order in the table); the report also stores every filter that fired, for overlaps. Pilot population: 1,005,215 files (shard 0 of each language); candidates (25% of repos): 251,405 files, 1,118.7 MB.

| Group | Filter | Pilot: removed from candidates (first fired) | Files any-fired | Notes |
| --- | --- | --- | --- | --- |
| Integrity | git blob sha1 ≠ `hexsha` | 479 (0.19%), 2.9 MB | 479 | Partly RAM flips (the count varies between runs: python 4 vs 6, java 12 vs 13) and partly stable dataset mismatches (c 84 in both runs; c-sharp 296; in c-sharp shard 0 overall 1,069 of 101,303 rows mismatch, none explained by a UTF-8 BOM or CRLF, often with `size` ≠ content length, i.e. content re-encoded by The Stack) |
| Repo exclusion | `NikolaasBender/*`; own-repo names (any owner); 228 Real-FIM-Eval repos | 2 (Real-FIM-Eval repos) | 2 | population: 88 files in Real-FIM-Eval repos, 0 in Nick's |
| Quality | avg line length > 100 | 2,325 | 2,331 | StarCoder-style, on The Stack's precomputed stats |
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

([fim.py](../src/tercel/data/fim.py)) Every FIM example is exactly the llama-server prompt for the llama.vscode request a user would send with the cursor at the start of the middle (middle not typed yet), followed by `middle + <|endoftext|>`; see [infill-format.md](infill-format.md). The format is verified token-exact against llama-server (678/678 requests).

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

## Pilot results (`configs/data-pilot.toml`, 2026-12-20 23:26–23:29 EST, tercel `f099604-dirty`, workstation, **pre-fix, untrusted**)

| Split | Target | REAL tokens | LOSS tokens | Seqs | Examples (psm / spm / l2r) | Pad | Disk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| val | 1M | 1,093,029 | 117,553 | 277 | 799 / 45 / 100 | 3.7% | 5.7 MB |
| teacher | 2M | 2,125,172 | 233,168 | 530 | 1,477 / 72 / 189 | 2.1% | 11 MB |
| distill | 3M | 3,121,499 | 294,912 | 774 | 2,179 / 100 / 254 | 1.5% | 16 MB |
| warmup | 4M | 4,102,695 | 1,634,953 | 1,012 | 1,804 / 76 / 1,858 | 1.0% | 21 MB |

Token mix achieved (distill): python 39.0%, typescript 11.9, cpp 11.9, java 10.0, javascript 7.9, c-sharp 5.2, c 4.2, go 3.2, rust 3.3, shell 3.3 (target 40/12/12/10/8/5/4/3/3/3). Python runs slightly short because each small per-bucket quota overshoots by up to one example; at full scale this is negligible.

FIM example statistics (distill split; val, teacher and warmup are within a few percent): length mean 1,232 tokens (p50 626, p90 3,824); middle mean 34 tokens (p50 11, p90 104), 135 characters; prefix mean 278 tokens (p90 = 768, the server budget); suffix mean 141 (p90 254); SPM 4.4%; abstain 7.9%; prompt empty 41.7%; auto-trigger possible (line rest ≤ 8 chars) 67.1%; prefix cut by the server budget 15.7%, suffix cut 37.8%. **Extra context is thin in the pilot:** 54% of FIM examples have no chunk, the mean is 2.8 chunks, and only 0.3% have a full ring. The pilot sees shard 0 only, so most repos are represented by a single file. The full build sees whole repos, but many Stack repos are small (see Open issues).

**Validation** (`build validate`, 300 random examples per split): all 32 shard files re-verified by sha256; 1,200/1,200 decoded windows are substrings of the original file; 1,200/1,200 source files pass the git blob sha1 check; every FIM example ends with the end token, and abstain examples have exactly an empty middle. Spot-decoded examples: `data/shards-pilot/spotcheck.md`.

**Determinism (A/B):** the same config was built twice into separate directories. 87 of 96 shard files are byte-identical. The 9 that differ (3 shards) trace to scan outputs of python and java shard 0, whose integrity-failure row sets differ between runs (python 4 vs 6, java 12 vs 13 rows): RAM flips, caught by the integrity check. Everything else is deterministic.

## Open issues

- **Rebuild everything after the RAM fix:** eval index, pilot, then the full build (commands in `configs/data.toml`). Compare the index sha256 (`48374e06…`) and the pilot manifest (`8d3fcf4e…`) with fresh runs.
- **Extra-context coverage.** Measure the repo-size distribution in the full scan. If most FIM examples still get few chunks, prefer multi-file repos for FIM examples (a proposed decision, not implemented).
- **Auto-trigger realism.** 33% of FIM cursors have a line rest longer than 8 characters, so they would only fire on a manual trigger. Consider down-weighting them.
- **Integrity mismatches that are not RAM flips.** About 1% of C# files (and some C files) never match their `hexsha`, because The Stack re-encoded their content (not a BOM or CRLF effect, as measured). After the RAM fix, keep rows whose content decodes identically on two reads, instead of dropping every sha1 mismatch; otherwise the filter biases against files with non-UTF-8 originals.
- `.tsx` files are parsed with the tsx grammar since 23:40; the pilot predates this change.
