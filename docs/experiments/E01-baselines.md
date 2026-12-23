# E01: Baselines (Qwen2.5-Coder-0.5B at bf16, Q8_0 and Q4_K_M; 1.5B at Q4_K_M)

- **Status:** running (post-RAM-fix, 2026-12-22). Infrastructure re-verified and eval sets rebuilt ([Evals2 worklog](../journal/worklogs/2026-12-22-Evals2.md)). The D015 slot measurement started 15:42 EST (`runs/safim/slotcheck-20261222/`); `runs/e01-20261222/after-slotcheck.sh` applies its rule and then runs the queue (0.5B Q4_K_M first). No post-fix number yet. Progress: `runs/e01-20261222/progress.txt`; tables: `uv run python -m tercel.eval.e01_report {safim,other}`.
- **Phase:** 0 ([plan](../plan.md))
- **Paper:** baseline table; the success criterion "SAFIM pass@1, averaged over block, control and api: equal or higher" than 0.5B Q4_K_M.

## Question

What do the four stock baselines score on SAFIM, through the same llama-server path the student will use? The 0.5B Q4_K_M average over block, control and api is the bar for the student. If quantization already costs the 0.5B model several points, the student's target and Gate 1 have to be read against that.

## SAFIM

### Protocol (fixed before running, 2026-12-20)

- **Hypothesis / expected result:** pass@1 orders bf16 ≥ Q8_0 ≥ Q4_K_M for 0.5B (Q8_0 within noise of bf16; Q4_K_M lower by at most about 1–2 points), and 1.5B Q4_K_M clearly above all 0.5B variants. block_v2 (post-cutoff) is lower than block for every model. These are expectations, not measurements.
- **Models:** `Qwen/Qwen2.5-Coder-0.5B` @ `8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301` (model.safetensors LFS sha256 `aff8914ec707fcaf9e2d4dc97197cded50b1c63e1d3a7a82e56f54d83ea47f80`) and `Qwen/Qwen2.5-Coder-1.5B` @ `df3ce67c0e24480f20468b6ef2894622d69eb73b` (LFS sha256 `535485b26038ac24f4e8a86e1a73ed417d8992e3192f6305b7fcc4fb92efa210`). Recipe, with llama.cpp `6a72ead8115d17ffe8d37bd32d49cd1135548f96`: `convert_hf_to_gguf.py --outtype bf16`, then `llama-quantize` from the bf16 GGUF to Q8_0 and Q4_K_M, with no imatrix. The files used are the laptop builds listed under Environment, the same GGUFs as E02. `python -m tercel.eval.safim_baselines` implements the same recipe with verification for a workstation rebuild; its tensors must equal the laptop files'.
- **Data:** `gonglinyuan/safim` @ `be132cc15372e90b6f03a608e77f2d940e384edb`, all items: block 8,781, control 8,629, api 310, block_v2 4,571.
- **Config:** the harness `src/tercel/eval/safim.py` with SAFIM at commit `95432865` plus `patches/safim/0001–0006` (branch `tercel/llama-server-backend`, head `7faff03`), and ExecEval `dd693865` plus `patches/safim/execeval/0001` with `NUM_WORKERS=16`. Server: `-c 32768 -ngl 99 -b 1024 -ub 1024 -np 8 --kv-unified`, CUDA build. Greedy decoding, `n_predict` 128, `cache_prompt` false. Modes: `infill` (primary) and `standard` (for comparability). No seeds are involved (greedy).
- **Metric(s):** pass@1 per split with its binomial SE; the primary number is the unweighted mean over block, control and api; block_v2 is reported separately. Secondary (infill mode): `pass@1_vscode_postprocess`. This is a reference measurement, so no threshold decides anything here. The student is later judged against the 0.5B Q4_K_M primary number.
- **Budget:** estimate: about 1–2 h of GPU generation per (model, mode) with 8 parallel slots, and about 1 h of ExecEval per (model, mode) on 16 workers. That is roughly 16–24 h for the 4 models × 2 modes, with scoring overlapping the next generation.
- **Post-fix amendments (2026-12-22, written before any post-fix run):**
  - **GGUFs:** the workstation rebuilds by `safim_baselines` (two identical builds each, bf16 bit-identical to the HF safetensors) replace the laptop files as the source ([D023](../decisions.md#d023-hardware-cleared-48-gb-without-the-bad-stick-d012-restrictions-lifted); the laptop was offline). Their tensors equal the laptop builds' (checked by Inference2 for Q4_K_M: all 290 tensors identical; bf16 `1d3d70fe…` was already shown tensor-identical to the laptop bf16).
  - **Slots:** the server setting follows the D015 measurement below: 8 slots if greedy outputs agree with 1 slot on ≥ ~99% of the fast subset, else 1 slot per server. A 1-slot setting may run several 1-slot servers side by side on the GPU (`--servers K`); each still decodes one request at a time.
  - **ExecEval** image rebuilt from scratch (`sha256:1039b68c…`); gold check 300/300, twice.

### Environment

| Field | Value |
| --- | --- |
| Date started | 2026-12-22 (slot check 15:42 EST; E01 queue 17:22, restarted 19:09 after an OOM stop) |
| Git commit | `156318f` plus uncommitted changes in `src/tercel/eval/` and `configs/eval_sets.toml` (each run's `meta.json`/`provenance.json` records `git rev-parse` with "(dirty)") |
| Machine | 3090 workstation, after the RAM fix (48 GB, D023); host shared with other agents' CPU jobs (load average up to ~80) |
| GPU, driver, CUDA | RTX 3090, 570.195.03, CUDA build of llama.cpp against CUDA 12.6.3 |
| torch / transformers | not used by this experiment |
| llama.cpp commit | `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (build 13559), `third_party/llama.cpp/build-cuda`, rebuilt post-fix by Inference2 |
| SAFIM / ExecEval | SAFIM `7faff03` (= `9543286` + patches 0001–0006); ExecEval `7cc700c`, image `sha256:1039b68c…`, `NUM_WORKERS=16` |
| Server | `-c 16384 -ngl 99 -b 1024 -ub 1024 -np 1 --kv-unified --no-webui --cache-ram 0`, 4 servers under one GPU lock (first launch: `-c 32768`, default cache-ram, 8 servers; see Deviations) |
| Command | `runs/e01-20261222/queue.sh` (`uv run python -m tercel.eval.safim generate --model <name> --mode <mode> --slots 1 --servers 4`, then `score --score-workers 16`) inside `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0` |
| Run dir | `runs/safim/<model>/<mode>/<split>/`; queue log `runs/e01-20261222/progress.txt` |

Baseline GGUFs: the workstation builds in `data/gguf/` (`safim_baselines`, 2026-12-22; `MANIFEST.json`, `SHA256SUMS` re-checked by Evals2):

| File | Bytes | sha256 | Verification |
| --- | --- | --- | --- |
| qwen2.5-coder-0.5b-bf16.gguf | 994,156,928 | `1d3d70fe47d1a5c3a213ec38467f8022a70e713185fb44180959ac2576122928` | 2 identical builds; all 290 tensors bit-identical to the HF safetensors; tensors equal the laptop bf16 `8341701b…` |
| qwen2.5-coder-0.5b-q8_0.gguf | 531,073,920 | `135d3544829cd723fed8c9d2b627843c13cfeecf6b0240a0c96eaf6514d095e6` | 2 identical builds |
| qwen2.5-coder-0.5b-q4_k_m.gguf | 397,813,632 | `64866e4e049ec8a7e9141f7301e20ccea98bb0c0bf1dc85d83bc85ef499d773b` | 2 identical builds; all 290 tensors equal the laptop file `0f962456…` (E02) |
| qwen2.5-coder-1.5b-q4_k_m.gguf | 986,055,136 | `034bea99028fbee6b84292092f8742386cb182a668735f6edf71ab135b032748` | 2 identical builds, from a bf16 intermediate (`3edac431…`, 338 tensors bit-identical to HF) |

The laptop builds (E02, 2026-12-21) differ only in `general.*` metadata, 544–608 bytes.

### Slots (D015)

Measured 2026-12-22 15:42–17:22 EST, before any E01 run (`runs/safim/slotcheck-20261222/`, decision `runs/e01-20261222/slot-decision.json`). 0.5B Q4_K_M, SAFIM fast subset (1,060 ids), greedy, CUDA build. Agreement between two runs on the same items:

| Pair | infill: raw output / completion / pass | standard: raw / completion / pass |
| --- | --- | --- |
| 1 slot vs 1 slot (repeat) | 100% / 100% / 100% | 100% / 100% / 100% |
| 1 slot vs 8 one-slot servers | 100% / 100% / 100% | 100% / 100% / 100% |
| 8 slots vs 8 slots (repeat) | 77.5% / 84.9% / 97.9% | 72.4% / 81.5% / 97.5% |
| 1 slot vs 8 slots (two pairs) | 77.8%, 76.0% / 83.8%, 83.6% / 97.4%, 97.2% | 70.2%, 70.8% / 80.0%, 80.2% / 97.5%, 97.4% |

- With 8 slots, a quarter of greedy outputs depend on which requests share the batch. Fast-subset pass counts moved by 2 of 1,060 items between identical 8-slot runs (418 vs 416 infill, 375 vs 377 standard) and by up to 6 against 1 slot (1 slot: 416 infill and 381 standard in every run).
- **Decision (rule fixed in D015):** pooled 1-vs-8-slot raw agreement 73.7% < 99%, so every quality eval runs with **1 slot per server**. Several one-slot servers side by side give bit-identical outputs (100%), so throughput comes from servers: 8 one-slot servers ran at 8.9–18.1 items/s, one server (1 or 8 slots) at 2.1–7.8 on the loaded host.
- Post-fix CPU smoke (24 items per mode): 1 slot repeated 24/24 and 24/24, 4 slots 19/24 and 18/24, so the effect is not specific to CUDA and was not caused by the RAM fault.

### Results

0.5B Q4\_K\_M complete (generation 2026-12-22 22:22 – 2026-12-23 01:24 UTC across the OOM restart; scoring done 02:11 UTC); the other three models are running. pass@1 in % with a 95% Wilson interval; the average carries ±1.96·√(ΣSE²)/3. Runs `runs/safim/qwen2.5-coder-0.5b-q4_k_m/{infill,standard}/<split>/`; table: `uv run python -m tercel.eval.e01_report safim --mode <mode>`.

| Model | Mode | block | control | api | **avg(b,c,a)** | block_v2 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5B bf16 | infill | running | | | | |
| 0.5B Q8_0 | infill | running | | | | |
| 0.5B Q4_K_M | infill | 29.43 [28.5, 30.4] | 38.22 [37.2, 39.3] | 49.35 [43.8, 54.9] | **39.00 ± 1.91** | 35.42 [34.0, 36.8] |
| 1.5B Q4_K_M | infill | queued | | | | |
| 0.5B bf16 | standard | queued | | | | |
| 0.5B Q8_0 | standard | queued | | | | |
| 0.5B Q4_K_M | standard | 24.60 [23.7, 25.5] | 37.94 [36.9, 39.0] | 50.32 [44.8, 55.9] | **37.62 ± 1.91** | 29.91 [28.6, 31.2] |
| 1.5B Q4_K_M | standard | queued | | | | |

0.5B Q4\_K\_M details:
- **Per language** (cpp / java / python / C#): infill block 21.4 / 37.1 / 44.6 / 46.1, control 35.6 / 40.6 / 37.5 / 52.4, api 32.7 / 62.5 / 51.4 / 38.1; standard block 17.6 / 30.8 / 39.8 / 37.8, control 35.9 / 39.4 / 39.3 / 47.8.
- **Editor post-processing** (`passed_vscode`, infill): the three-split average falls from 39.00 to 38.47.
- **Failures (infill block, 6,197 failed items):** wrong answer 3,936, mixed 845, compilation error 627, runtime error 295, time limit 225, empty 188, memory limit 81. ExecEval judges time and memory limits on a shared host (load average 40–80 during scoring), so a few borderline items may depend on load.
- **Prompt length:** the server caps infill prompts at 768 + 254 tokens plus the header (mean 784–822, max 1,168); standard prompts go whole (mean 959–1,077, max 15,866).
- **infill vs standard:** infill is higher on block (+4.8 points) and block_v2 (+5.5), and equal within the intervals on control and api. Not explained yet.
- **Against published numbers** (bf16 base model, greedy; table below): our Q4\_K\_M `standard` average, 37.62, is close to C³-Bench's 37.3 and SRI-Coder's 36.5 for bf16: block 24.6 (theirs 24.3 / 24.6), control 37.9 (37.9 / 37.2), api 50.3 (49.7 / 47.7), block_v2 29.9 (SRI-Coder 30.5). The bf16 row will separate quantization from setup differences.

**Fast-subset tracking** (`configs/fast_eval_safim.json`, 1,060 ids; `python -m tercel.eval.safim_fast track`): fast estimate ± SE against the full score for each model and split, and the model-to-model gaps under both. Runs automatically once all four models are scored (`runs/e01-20261222/fast-track-*.json`).

**Published numbers** (re-checked 2026-12-22). The SAFIM leaderboard lists only Qwen2.5-Coder-32B among Qwen models (block 61.05, control 74.64, api 77.74, average 71.15; SAFIM's sampled protocol, T = 0.2, top-p 0.95). Two 2026 papers report FIM-prompted, greedy SAFIM numbers for the small base models (bf16/HF or vLLM; no quantization; longer generation limits than our 128 tokens), the closest comparison for our `standard` mode at bf16:

| Source | Model | block | control | api | avg(b,c,a) | block_v2 |
| --- | --- | --- | --- | --- | --- | --- |
| C³-Bench, [arXiv 2601.15879](https://arxiv.org/abs/2601.15879) Table 6 (vLLM, greedy, 1,024 new tokens) | 0.5B | 24.3 | 37.9 | 49.7 | 37.3 | — |
| same | 1.5B | 37.3 | 39.6 | 66.5 | 47.8 | — |
| SRI-Coder, [ACL 2026 long 361](https://aclanthology.org/2026.acl-long.361.pdf) Table 4, FIM rows (vLLM, greedy, 256 new tokens) | 0.5B | 24.6 | 37.2 | 47.7 | 36.5 | 30.5 |
| same | 1.5B | 38.9 | 52.6 | 64.8 | 52.1 | 44.8 |

(avg(b,c,a) for SRI-Coder is computed here from their per-split numbers; their own "Average" column includes block_v2: 35.0 and 50.3.) A chat-prompted paper (SynConfRoute) is not comparable ([eval-safim.md](../eval-safim.md#published-numbers-to-compare-against)).

### Deviations from protocol

- **From SAFIM's published protocol:** greedy decoding instead of one sample at T = 0.2 and top-p 0.95 (D011); no prompt truncation in `standard` mode (SAFIM's HF wrappers cut at 2,048 or 4,096 tokens from the right); llama-server instead of HF transformers.
- **From the plan:** quality is measured on the workstation, not the XPS (D009); run after the RAM fix (D023).
- **Server slots and count:** 1 slot per server instead of the protocol's `-np 8` (the D015 rule; measurement above). The first launch ran 8 one-slot servers; after the OOM stop, 4.
- **OOM stop and restart (2026-12-22):** the first launch (17:22 EST) used `-c 32768` and llama-server's default 8 GiB host prompt cache per server. Each server's anonymous RSS grew to ~3.1 GB, and at 17:26 and 17:37 the kernel OOM killer took two of them (plus desktop and docker processes); both 0.5B Q4_K_M SAFIM generations stopped partway (infill block 2,669, standard block 2,691 items). The queue was stopped at 19:08 and restarted at 19:09 inside a 16 GB memory-capped scope with `--cache-ram 0` and `-c 16384` (the longest SAFIM prompt is 15,866 tokens + 128 generated). Generation resumes item by item; records are written only for completed requests, so the items generated before the stop are kept.
- **The flag change doesn't change outputs:** on the fast subset, 4 servers with `-c 16384 --cache-ram 0` reproduce the first 1-slot run (`-c 32768`, default cache) in 1,060/1,060 raw outputs in both modes (`runs/e01-20261222/flagcheck-safim-{infill,standard}.json`); a single-server test gave 80/80 for three flag sets (`runs/e01-20261222/rss_test.json`).

### Takeaways

None yet.

## Other metrics

Owned by the eval-sets harness. Definitions and construction are in [eval-sets.md](../eval-sets.md). The models are the four baseline GGUFs listed under [SAFIM → Environment](#environment) (workstation builds, D023).

**Status (2026-12-22):** the sets were rebuilt post-fix (twice, identical hashes; the ring-16 variants are byte-identical to the pre-fix v1 files) and the runs are in the E01 queue. Own-repo and abstain now use the 8-chunk `-v2` sets (D021).

### Protocol (fixed before running, 2026-12-20)

- **Runtime:** workstation llama-server, pinned `6a72ead` CUDA build, through `src/tercel/eval/client.py`. Flags from `configs/eval_sets.toml [server.quality]`: `-b 1024 -ub 1024 -np 8 --kv-unified -c 65536 -ngl 99`. The batch values are llama.vscode's preset, and they set `/infill`'s truncation to 768 prefix and 254 suffix tokens. Each run holds `flock /tmp/tercel-gpu.lock` for its whole lifetime.
- **Decoding:** deterministic.
  - `editor`: llama.vscode's chain `top_k 40 → top_p 0.99 → infill`, with a final temperature-0 pick, `n_cmpl 1`. This is the primary mode for own-repo, suppression and abstain, because the infill sampler is the editor's abstention mechanism.
  - `argmax`: plain greedy, the secondary mode.
  - Real-FIM-Eval is teacher-forced and has no decoding mode.
- **Hypothesis / expected result:** quality orders bf16 ≥ Q8\_0 ≥ Q4\_K\_M for 0.5B, and 1.5B Q4\_K\_M is clearly best: lower Real-FIM perplexity and higher own-repo EM. We expect the unwanted-suggestion rate under `editor` to be far below `argmax`'s, since the infill sampler's EOG rule fires when the model is unsure. These are expectations, not measurements.
- **Metrics and sets:**

| Metric | Set | Role |
| --- | --- | --- |
| Real-FIM-Eval char-level perplexity (official), mean of per-item ppl per split; also median, pooled, bits/char, per language | `baseline` sample: 1,000 add + 1,000 edit, stratified by language (`configs/eval_sets_realfim_ids.json`) | Reported (not a plan success criterion) |
| Own-repo exact match, strict and normalized | `evals/own-repo/ownrepo-v1.jsonl`, 800 items (private) | **Success criterion:** student ≥ 0.5B Q4\_K\_M on `editor` strict EM |
| Suppression rate (nothing shown on an item whose answer is non-empty) | the same 800 items | Cost side of abstention (the plan's open question on abstain share) |
| Unwanted-suggestion rate (non-whitespace suggestion shown) | abstain: 400 own (private) + 400 public positions in Real-FIM files | **Success criterion:** student ≤ 0.5B Q4\_K\_M, `editor` mode |

- **Budget:** estimate, about 1–1.5 h of GPU for all four models. Real-FIM is about 340k forced tokens per model; own-repo and abstain are 1,600 generations × 2 modes per model.

### Commands

`client.py`'s `LlamaServer` takes `/tmp/tercel-gpu.lock` itself for the server's lifetime when `ngl != 0`, so **don't wrap these commands in `flock`**: a second flock on the same file deadlocks.

```bash
for M in qwen2.5-coder-0.5b-bf16 qwen2.5-coder-0.5b-q8_0 qwen2.5-coder-0.5b-q4_k_m qwen2.5-coder-1.5b-q4_k_m; do
  uv run python -m tercel.eval.realfim run --model data/gguf/$M.gguf --name $M --subset baseline
  uv run python -m tercel.eval.ownrepo run --model data/gguf/$M.gguf --name $M
  uv run python -m tercel.eval.abstain run --model data/gguf/$M.gguf --name $M
done
```

Outputs: `runs/{realfim,ownrepo,abstain}/$M-*/summary.json` and per-item JSONL. Each output carries provenance (date, tercel commit, GGUF sha256, server flags, llama.cpp `build_info`, sha256 of `eval_sets.toml`).

### Results

0.5B Q4\_K\_M complete (2026-12-22/23, workstation, CUDA `6a72ead81`, `-np 1`); the other models are queued. Runs: `runs/realfim/<model>-baseline/` (Q4\_K\_M: 2026-12-22 22:38–23:40 UTC, `-c 65536`, default host cache; flags shown not to matter, see Deviations), `runs/ownrepo/<model>-full/`, `runs/abstain/<model>-full/` (2026-12-23 01:24–01:38 UTC). Intervals are 95%: Wilson for rates, percentile bootstrap over items for mean perplexity. Table: `uv run python -m tercel.eval.e01_report other`.

| Model | Real-FIM add ppl (mean) | Real-FIM edit ppl (mean) | Own-repo EM strict, editor / argmax | EM normalized, editor | Suppression, editor | Unwanted (abstain), editor / argmax |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5B bf16 | – | – | – | – | – | – |
| 0.5B Q8\_0 | – | – | – | – | – | – |
| 0.5B Q4\_K\_M | 1.358 [1.333, 1.386] (median 1.256, pooled 1.221; 995 scored, 5 middles > 4,096 tokens skipped) | 1.280 [1.262, 1.299] (median 1.220, pooled 1.220; 1,000) | 24.00 [21.2, 27.1] / 24.25 [21.4, 27.3] | 24.00 [21.2, 27.1] | 5.62 [4.2, 7.4] (argmax 1.12) | 29.62 [26.6, 32.9] (own 32.2, public 27.0) / 48.00 [44.6, 51.5] (own 58.2, public 37.8) |
| 1.5B Q4\_K\_M | – | – | – | – | – | – |

### Deviations from protocol

- **Sets:** own-repo `ownrepo-v2.jsonl` and abstain `abstain-v2.jsonl` (8-chunk ring, D021) instead of the v1 files named above (16 chunks); same items and cursors, only the extra context differs.
- **Server:** `-np 1` (the D015 measurement under SAFIM → Slots), `-c 16384` and `--cache-ram 0` (after the OOM stop; see SAFIM → Deviations) instead of `-np 8 -c 65536`. 16,384 tokens hold every prompt: the largest measured is 10,809 (abstain ring 16), and /infill keeps up to 15,104 tokens of extra context. The 0.5B Q4_K_M Real-FIM baseline run was made with `-c 65536` and the default cache before the change; a re-run of its 200-item fast subset with the new flags gave bit-identical log-probs (200/200), and own-repo ring 16 gave identical outputs for 800/800 items in both modes.
- **First launch bug:** the ring-8 own-repo and abstain runs failed once (they looked for a nonexistent `-ring0` file because `--ring-chunks` defaulted to 0); fixed and re-run in the restarted queue.
