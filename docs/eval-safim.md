# SAFIM on llama-server

How tercel runs [SAFIM](https://github.com/gonglinyuan/safim) (Gong et al., 2024; [paper](https://arxiv.org/abs/2403.04814), [dataset](https://huggingface.co/datasets/gonglinyuan/safim)) against GGUF models served by llama-server. Results go in [E01](experiments/E01-baselines.md).

Code: [`src/tercel/eval/safim.py`](../src/tercel/eval/safim.py) (harness), [`safim_fast.py`](../src/tercel/eval/safim_fast.py) (fast subset), [`safim_baselines.py`](../src/tercel/eval/safim_baselines.py) (baseline GGUFs), [`safim_tsparity.py`](../src/tercel/eval/safim_tsparity.py) (tree-sitter runtime check), [`client.py`](../src/tercel/eval/client.py) (llama-server client, contract C3).

## What is SAFIM's and what is ours

SAFIM's own code does the post-processing and the scoring. The harness imports it from a patched checkout in `third_party/safim`, so these steps are SAFIM's code, not a copy:

| Step | Code |
| --- | --- |
| Prefix/suffix split at the placeholder | SAFIM `prompt_utils.get_infilling_parts` |
| Standard prompt (PSM with Qwen sentinels) | SAFIM `model_utils.FIM_FORMATS["qwen"]` (added by our patch 3) |
| Post-processing | SAFIM `prompt_utils.apply_postprocessors`: block and block_v2 `truncate_line_until_block`, control `truncate_control`, api `truncate_api_call` (the README's recommended settings) |
| Scoring | SAFIM `evaluate.evaluate_one` (our patch 4 only extracts it from `main`): unit tests through ExecEval; api by `syntax_match` |
| Generation, the editor-realistic request, resuming, summaries | tercel |

## Setup (once per machine)

```bash
# SAFIM with the tercel patches (branch tercel/llama-server-backend)
git clone https://github.com/gonglinyuan/safim third_party/safim
git -C third_party/safim checkout -b tercel/llama-server-backend 95432865d458d86458cfaff05fc8e6893dd20ff1
git -C third_party/safim am ../../patches/safim/000[1-9]-*.patch
bash third_party/safim/setup_tree_sitter.bash     # pinned grammars -> third_party/safim/build/*.so

# ExecEval in Docker on port 5000 (the stock Dockerfile no longer builds; see patches/safim/execeval/)
git clone https://github.com/ntunlp/ExecEval third_party/ExecEval
git -C third_party/ExecEval checkout dd693865a99bd32448c1ff0c40922951d940a0cd
git -C third_party/ExecEval am ../../patches/safim/execeval/0001-*.patch
docker build --no-cache --pull third_party/ExecEval -t exec-eval:1.0
docker run -d --name tercel-execeval --restart unless-stopped -p 127.0.0.1:5000:5000 -e NUM_WORKERS=16 exec-eval:1.0

# Sanity check: ground-truth solutions must pass (25 per language per split)
uv run python -m tercel.eval.safim gold-check --splits block control block_v2
# Post-fix (2026-12-22): 300/300 twice; image sha256:1039b68c…; see the Evals2 worklog

# llama.cpp builds: configs/llama.env + scripts/llama.sh (contract C2, docs/runbook.md)
# Baseline GGUFs: since D023 the workstation builds are the E01 source (the laptop was offline);
# `safim_baselines` verifies the HF inputs, builds every file twice and checks bf16 tensors against HF.
uv run python -m tercel.eval.safim_baselines
(cd data/gguf && sha256sum -c SHA256SUMS)
# The laptop builds (E02) have the same tensors; only general.* metadata differs.
```

`HF_TOKEN` must be set for the dataset download (`export HF_TOKEN=$(tr -d '\n ' < ~/hf_tok)`). The dataset is pinned to revision `be132cc15372e90b6f03a608e77f2d940e384edb`.

## Running

```bash
# Full run, one model, one mode (generation on the GPU, then scoring on the CPU)
uv run python -m tercel.eval.safim run --model qwen2.5-coder-0.5b-q4_k_m --mode infill
uv run python -m tercel.eval.safim run --model qwen2.5-coder-0.5b-q4_k_m --mode standard

# Fast subset (configs/fast_eval_safim.json, 1,060 items)
uv run python -m tercel.eval.safim run --model <name> --gguf <path.gguf> --ids configs/fast_eval_safim.json

# Re-print a summary; split the phases (e.g. score one model while the next generates)
uv run python -m tercel.eval.safim summary  --model <name> --mode infill
uv run python -m tercel.eval.safim generate --model <name> --mode infill
uv run python -m tercel.eval.safim score    --model <name> --mode infill
```

- `--model` is the run name; the GGUF defaults to `data/gguf/<model>.gguf`.
- `--splits` defaults to all four: block, control, api, block_v2.
- `--backend cpu` serves with the CPU build (no GPU, no GPU lock). `--note "..."` stores a provenance note in `meta.json`.
- `--slots N` (default 8) is each server's `-np` and its number of requests in flight. `--servers K` starts K servers under one GPU lock; with `--slots 1` every server decodes one request at a time, so outputs can't depend on batch composition (see below), while the GPU still serves K requests at once.
- **GPU lock.** The harness takes `/tmp/tercel-gpu.lock` itself (once, for all its servers) for the servers' whole lifetime when they may use the GPU. Do not wrap the harness in `flock /tmp/tercel-gpu.lock`: a second lock from inside the same process tree would deadlock.
- **Resuming.** Items already in `generations.jsonl` are not generated again, and items already in `results.jsonl` are not scored again. A killed run continues where it stopped. To redo a run, delete its directory.

Outputs, per `runs/safim/<model>/<mode>/<split>/`:

| File | Content |
| --- | --- |
| `generations.jsonl` | one line per item: `raw` server text, `completion` after SAFIM post-processing, `tokens_evaluated`, `tokens_predicted`, `stop_type`, timings; infill mode adds `completion_vscode`, `vscode_discarded`, `spaces_to_remove`, `n_indent`, `auto_trigger_ok` |
| `results.jsonl` | one line per item: SAFIM `result` (or per-test ExecEval outcomes), `passed`; infill mode adds `passed_vscode` |
| `meta.json` | one line per generation session: GGUF sha256, server command, llama.cpp `build_info`, SAFIM commit, tercel commit, dataset revision, sampling, host, note |
| `summary.json`, `summary-<subset>.json` | pass@1 with its binomial standard error, per-language pass@1, failure categories as in SAFIM's `show_detailed_results.py`, prompt-token statistics |

The headline metric is pass@1 averaged over block, control and api (equal weights, as on the SAFIM leaderboard), plus each split separately and block_v2.

## The two prompt modes

**`standard`**: SAFIM's `infilling` (prefix-suffix-middle) mode: `<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>`, sent as text to `/completion`, which parses the sentinels as special tokens. Use it to compare with published SAFIM numbers. The full prompt is sent; SAFIM's HF wrappers would instead cut prompts at 2,048 or 4,096 tokens from the right.

**`infill`** (primary for the success criteria): the editor-realistic request. The SAFIM prefix and suffix become the text before and after the cursor. Data's `tercel.infill_format.request_from_context` (contract C4) builds the body exactly as llama.vscode 0.0.82 does:

- `input_prefix` holds up to 256 lines before the cursor line; `prompt` holds the cursor line up to the cursor, or `""` if it is only whitespace; `input_suffix` holds the rest of the line plus up to 64 lines.
- CR and CRLF become LF.
- `n_indent` is set from the cursor line's indentation.

llama-server then builds the FIM prompt natively: a `<|repo_name|>myproject` / `<|file_sep|>filename` header, the last `3·n_batch/4` prefix tokens and the first `n_batch/4 − 2 − |prompt|` suffix tokens. With llama.vscode's `-b 1024` preset, that is 768 and 254 − |prompt| tokens. When the line prefix is whitespace, llama.vscode strips that many leading spaces from the answer (`spaces_to_remove`). The harness applies that step, so the text can be inserted at the placeholder, and then runs SAFIM's post-processor. llama.vscode's full client-side filter (`postprocess_suggestion`: it drops trailing blank lines, discards suggestions that repeat the next lines, and trims the line suffix) is stored and scored separately as `passed_vscode`, a secondary number.

Differences from what the editor sends, all needed for a reproducible quality metric:

- greedy decoding (`temperature 0, top_k 1, samplers ["top_k"]`) instead of `top_k 40, top_p 0.99, samplers [top_k, top_p, infill]`;
- one completion (`n_cmpl` dropped);
- no `t_max_prompt_ms`/`t_max_predict_ms` time limits;
- `cache_prompt: false`, `id_slot: -1` (any slot);
- automatic-trigger suppression (line suffix longer than 8 characters) is ignored; it is recorded per item as `auto_trigger_ok`.

## Server settings (both modes)

`scripts/llama.sh llama-server -m <gguf> -c 32768 -ngl 99 -b 1024 -ub 1024 -np <slots> --kv-unified --no-webui`, started `--servers` times. `-b 1024 -ub 1024` are llama.vscode's completion preset, and they matter: `n_batch` sets `/infill`'s prefix and suffix budgets. `n_predict` is 128, the same as SAFIM and llama.vscode.

**Batching nondeterminism.** Greedy outputs depend on which other requests share the batch. A post-fix CPU smoke test (2026-12-22, 4 slots, 24 items per mode, run twice) agreed in only 19/24 (`infill`) and 18/24 (`standard`) raw outputs, with argmax flips at near-ties; the pre-fix divergences were therefore not RAM faults. D015 sets the rule (1 slot if 8-slot agreement is below ~99%); the GPU measurement and the resulting setting are in [E01](experiments/E01-baselines.md#slots-d015).

## Fast subset

`configs/fast_eval_safim.json` (made by `uv run python -m tercel.eval.safim_fast make`, seed 20261220) holds 1,060 task ids, stratified by split and language:

| Split | Items | Population |
| --- | --- | --- |
| block | 300 | 8,781 |
| control | 300 | 8,629 |
| api | 310 (all) | 310 |
| block_v2 | 150 | 4,571 |

Within a split, items are allocated to languages in proportion to the split's language mix (largest remainder), then drawn uniformly without replacement. The block, control and api splits get about equal sizes because the headline metric weights them equally; api is small and needs no execution, so it is included whole.

`uv run python -m tercel.eval.safim_fast track --mode infill --models <4 baselines>` compares each fast-subset estimate (stratified, with a finite-population standard error) with the full-split score of the same run. It also checks whether the fast subset reproduces the gaps between models. Expected precision, an estimate before any run: at pass@1 around 30%, the standard error is about 2.6 points for block and control (n = 300), 0 for api, and about 1.2 points for the three-split average.

## Tree-sitter versions

SAFIM pins `tree-sitter==0.20.4` and four grammar commits. Our patch 2 keeps the same grammar commits but loads them into current py-tree-sitter. The C runtime is newer, and its error recovery could change `truncate_line_until_block`. `safim_tsparity.py` runs that function on the same inputs under both runtimes (the old one in a Python 3.11 venv) and diffs the outputs. Post-fix (2026-12-22): 0 of 2,642 cases differ between runtimes or between repeats, and every output file is byte-identical to the pre-fix one (Evals2 worklog).

## The `control_fixed` config

The dataset repo has a fifth config, `control_fixed` (`control_completion_fixed.jsonl.gz`), that SAFIM's code and README don't mention. It differs from `control` in exactly the 750 Python items: the trailing `:` of the condition moves out of the hole into the suffix (ground truth `j != i:` becomes `j != i`). We use `control`, as SAFIM's README and our pre-registration do.

## Hardware caveat (2026-12-20, resolved 2026-12-22)

The workstation's non-ECC RAM flipped bits until the bad DIMM was removed ([D022](decisions.md#d022-the-bad-dimm-one-teamgroup-ud4-3200-32-gb-stick-pending-a-swap-check), [D023](decisions.md#d023-hardware-cleared-48-gb-without-the-bad-stick-d012-restrictions-lifted)). Everything produced before is untrusted and was regenerated. `safim_baselines.py` still:

- checks every HF file against its LFS sha256;
- repeats every conversion and quantization until two consecutive runs agree;
- compares the bf16 GGUF bit for bit with the HF weights.

All hashes are recorded in `data/gguf/MANIFEST.json`.

## Published numbers to compare against

Checked on 2026-12-20:

- **SAFIM leaderboard** (`https://safimbenchmark.com/leaderboard.json`): lists Qwen2.5-Coder-32B only, with block 61.05, control 74.64, api 77.74, average 71.15. No 0.5B or 1.5B entry.
- **Qwen2.5-Coder technical report** ([arXiv 2409.12186](https://arxiv.org/abs/2409.12186)): reports HumanEval-FIM, CrossCodeEval, CrossCodeLongEval, RepoEval and SAFIM-free benchmarks; we found no SAFIM table for 0.5B or 1.5B there.
- **SynConfRoute** ([arXiv 2605.04894](https://arxiv.org/abs/2605.04894)): reports SAFIM numbers for Qwen2.5-Coder-1.5B at Q4_K_M (for example Python control .000, block .009, api .028). It uses a chat-style instruction prompt with a 50-token limit, not FIM sentinels, so its numbers are not comparable with either of our modes. Base Qwen2.5-Coder models are not instruction-tuned, which likely explains the near-zero scores (inference).
