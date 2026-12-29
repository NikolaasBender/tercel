# E01: Baselines (Qwen2.5-Coder-0.5B at bf16, Q8_0 and Q4_K_M; 1.5B at Q4_K_M)

- **Status:** done (2026-12-23), except `realfim hf-check`, which is queued behind another agent's GPU job (see Other metrics → Results). Post-RAM-fix runs, 2026-12-22 22:22 – 2026-12-23 08:44 UTC; [Evals2 worklog](../journal/worklogs/2026-12-22-Evals2.md). Tables: `uv run python -m tercel.eval.e01_report {safim,other,paired}`.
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

All four models, both modes, every item (block 8,781, control 8,629, api 310, block_v2 4,571), 2026-12-22 22:22 – 2026-12-23 08:44 UTC (0.5B Q4\_K\_M first, across the OOM restart). pass@1 in % with a 95% Wilson interval; the average carries ±1.96·√(ΣSE²)/3. `vscode-post` = the three-split average after llama.vscode's full display filter (`passed_vscode`, infill only). Runs `runs/safim/<model>/<mode>/<split>/`; table: `uv run python -m tercel.eval.e01_report safim --mode <mode>`.

| Model | Mode | block | control | api | **avg(b,c,a)** | block_v2 | vscode-post avg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5B bf16 | infill | 30.16 [29.2, 31.1] | 39.97 [38.9, 41.0] | 51.94 [46.4, 57.4] | **40.69 ± 1.91** | 36.84 [35.5, 38.2] | 40.04 |
| 0.5B Q8_0 | infill | 29.83 [28.9, 30.8] | 39.90 [38.9, 40.9] | 52.58 [47.0, 58.1] | **40.77 ± 1.91** | 36.71 [35.3, 38.1] | 40.13 |
| 0.5B Q4_K_M | infill | 29.43 [28.5, 30.4] | 38.22 [37.2, 39.3] | 49.35 [43.8, 54.9] | **39.00 ± 1.91** | 35.42 [34.0, 36.8] | 38.47 |
| 1.5B Q4_K_M | infill | 41.24 [40.2, 42.3] | 51.86 [50.8, 52.9] | 65.48 [60.0, 70.6] | **52.86 ± 1.83** | 46.88 [45.4, 48.3] | 51.98 |
| 0.5B bf16 | standard | 26.65 [25.7, 27.6] | 39.56 [38.5, 40.6] | 49.35 [43.8, 54.9] | **38.52 ± 1.91** | 32.36 [31.0, 33.7] | — |
| 0.5B Q8_0 | standard | 26.77 [25.9, 27.7] | 39.58 [38.5, 40.6] | 50.00 [44.5, 55.5] | **38.78 ± 1.91** | 32.16 [30.8, 33.5] | — |
| 0.5B Q4_K_M | standard | 24.60 [23.7, 25.5] | 37.94 [36.9, 39.0] | 50.32 [44.8, 55.9] | **37.62 ± 1.91** | 29.91 [28.6, 31.2] | — |
| 1.5B Q4_K_M | standard | 39.53 [38.5, 40.6] | 52.61 [51.6, 53.7] | 65.81 [60.4, 70.9] | **52.65 ± 1.83** | 45.81 [44.4, 47.3] | — |

**Paired differences** on the same items (three-split average, points, 95% CI from the paired SE; `e01_report paired`). The unpaired ±1.9 above is dominated by api's 310 items; pairing removes the item variance shared by the models.

| Pair | infill | standard |
| --- | --- | --- |
| Q8_0 − bf16 | +0.08 [−0.37, +0.53] | +0.26 [−0.28, +0.80] |
| Q4_K_M − bf16 | −1.69 [−2.76, −0.62] | −0.90 [−2.00, +0.20] |
| Q4_K_M − Q8_0 | −1.77 [−2.84, −0.70] | −1.16 [−2.26, −0.06] |
| 1.5B Q4_K_M − 0.5B Q4_K_M | +13.86 | +15.03 |

0.5B Q4\_K\_M details:
- **Per language** (cpp / java / python / C#): infill block 21.4 / 37.1 / 44.6 / 46.1, control 35.6 / 40.6 / 37.5 / 52.4, api 32.7 / 62.5 / 51.4 / 38.1; standard block 17.6 / 30.8 / 39.8 / 37.8, control 35.9 / 39.4 / 39.3 / 47.8.
- **Editor post-processing** (`passed_vscode`, infill): the three-split average falls from 39.00 to 38.47.
- **Failures (infill block, 6,197 failed items):** wrong answer 3,936, mixed 845, compilation error 627, runtime error 295, time limit 225, empty 188, memory limit 81. ExecEval judges time and memory limits on a shared host (load average 40–80 during scoring), so a few borderline items may depend on load.
- **Prompt length:** the server caps infill prompts at 768 + 254 tokens plus the header (mean 784–822, max 1,168); standard prompts go whole (mean 959–1,077, max 15,866).
- **infill vs standard (all models):** infill is higher on block (bf16 +3.5, Q8_0 +3.1, Q4_K_M +4.8, 1.5B +1.7 points) and block_v2 (+4.5, +4.6, +5.5, +1.1), and about equal on control and api. Not explained yet.
- **Against published numbers:** see Takeaways.

**Fast-subset tracking** (`configs/fast_eval_safim.json`, 1,060 ids, chosen before any model output; `runs/e01-20261222/fast-track-{infill,standard}.json`). Fast estimate (stratified, finite-population SE) against the full score, three-split average:

| Model | infill: full / fast ± SE (fast − full) | standard: full / fast ± SE (fast − full) |
| --- | --- | --- |
| 0.5B bf16 | 40.69 / 39.55 ± 1.23 (−1.13) | 38.52 / 37.47 ± 1.22 (−1.05) |
| 0.5B Q8_0 | 40.77 / 39.10 ± 1.23 (−1.67) | 38.78 / 37.68 ± 1.22 (−1.10) |
| 0.5B Q4_K_M | 39.00 / 38.81 ± 1.24 (−0.19) | 37.62 / 36.35 ± 1.19 (−1.27) |
| 1.5B Q4_K_M | 52.86 / 54.40 ± 1.31 (+1.54) | 52.65 / 52.73 ± 1.31 (+0.08) |

Gaps between models, full vs fast, with the fast subset's **paired** SE (same 1,060 items for both models; three-split average):

| Gap | infill full / fast ± paired SE | standard full / fast ± paired SE |
| --- | --- | --- |
| Q4_K_M − bf16 | −1.69 / −0.75 ± 0.75 | −0.90 / −1.12 ± 0.93 |
| Q4_K_M − Q8_0 | −1.77 / −0.30 ± 0.76 | −1.16 / −1.34 ± 0.91 |
| Q8_0 − bf16 | +0.08 / −0.45 ± 0.38 | +0.26 / +0.22 ± 0.38 |
| 1.5B − 0.5B Q4_K_M | +13.86 / +15.60 ± 1.28 | +15.03 / +16.38 ± 1.34 |

- Every fast estimate is within 1.4 SE of its full score (largest: Q8_0 infill, −1.67 with SE 1.23). block_v2 (150 items, SE about 4) is the noisiest split; api is included whole, so its fast and full scores are equal.
- **Ranking:** preserved in `standard` (Q8_0 > bf16 > Q4_K_M, 1.5B far ahead). In `infill`, bf16 and Q8_0 swap places, but their full gap is 0.08 points, i.e. a tie.
- **Gaps:** the subset reproduces the 1.5B-vs-0.5B gap (overestimating it by 1.3–2.7 points, within about 2 paired SE) and the sign of every 0.5B quantization gap except Q8_0 − bf16 in infill (a tie). With a paired SE of 0.75–0.93, it resolves differences of about 2 points (2 SE); the 1–2-point quantization gaps are at its noise level.
- **Fitness for sweeps:** the fast subset ranks configurations correctly when they differ by ≥ 2 points on the three-split average, using 4.8% of the items (1,060 of 22,291). Differences under about 2 points need the full set.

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

**The bar for the student:** 0.5B Q4\_K\_M, `infill`, three-split average **39.00** (block 29.43, control 38.22, api 49.35). In `standard` mode it is 37.62.

- **Superseded for student comparisons (D050, D054):** students are evaluated on the CPU fork, so the paired bar is the CPU re-run, **39.53** (block 29.50, control 38.14, api 50.97; block_v2 35.22).
  - CPU − CUDA on stock Q4_K_M: +0.53 [−0.19, +1.25], so the two backends tie, though they differ item by item (about 3% of block/control items are discordant).
  - Source: `runs/e21/backend-reruns.md` step 3.

**Pre-registered hypotheses** (Protocol, 2026-12-20):

| Hypothesis | Outcome | Verdict |
| --- | --- | --- |
| bf16 ≥ Q8_0 ≥ Q4_K_M; Q8_0 within noise of bf16 | Q8_0 − bf16 = +0.08 (infill) and +0.26 (standard), CIs include 0 | **Held** (Q8_0 and bf16 tie) |
| Q4_K_M lower by at most about 1–2 points | Q4_K_M − bf16 = −1.69 [−2.76, −0.62] (infill), −0.90 [−2.00, +0.20] (standard) | **Held** |
| 1.5B Q4_K_M clearly above every 0.5B variant | +12.1 to +13.9 points over the best 0.5B (infill), +13.9 to +15.0 (standard) | **Held** |
| block_v2 (post-cutoff) lower than block for every model | block_v2 is **higher** than block for all 4 models in both modes (e.g. bf16 infill 36.84 vs 30.16; 1.5B 46.88 vs 41.24) | **Refuted.** SRI-Coder's published numbers show the same (0.5B 30.5 vs 24.6). block_v2 is a different item draw, so "later than the cutoff" doesn't translate into "harder" here. |

**Against published numbers (bf16, `standard`, greedy FIM prompts):** our 0.5B bf16 scores 26.65 / 39.56 / 49.35, average **38.52**, against C³-Bench's 24.3 / 37.9 / 49.7 (37.3) and SRI-Coder's 24.6 / 37.2 / 47.7 (36.5). Ours is 1.2–2.0 points higher on the average: about +2 on block and control, and within api's ±5.5-point interval. block_v2 32.36 vs SRI-Coder's 30.5. For 1.5B, our Q4\_K\_M (39.53 / 52.61 / 65.81, average 52.65) matches SRI-Coder's bf16 (38.9 / 52.6 / 64.8, 52.1); C³-Bench's 1.5B control score (39.6) is 13 points below both and looks like an outlier. The setups differ (runtime llama-server vs vLLM, 128 vs 256 or 1,024 new tokens, no truncation vs unstated), so we read this as agreement within about 2 points, with our harness on the generous side. Nothing suggests a harness error.

**Other observations:**
- Q8_0 is free and Q4_K_M costs about 1–2 points on SAFIM. That is the quantization cost the student's target already includes.
- llama.vscode's display filter costs 0.5–0.9 points of average pass@1 in infill mode.
- With 8 server slots, a quarter of greedy outputs change with batch composition (Slots, above). Any greedy llama-server benchmark that batches requests has run-to-run noise of a few tenths of a point on top of sampling error.
- The fast subset is fit for sweeps that look for ≥ 2-point differences; finer comparisons need the full set (Fast-subset tracking, above).

## Other metrics

Owned by the eval-sets harness. Definitions and construction are in [eval-sets.md](../eval-sets.md). The models are the four baseline GGUFs listed under [SAFIM → Environment](#environment) (workstation builds, D023).

**Status (2026-12-23):** done for all four models. The sets were rebuilt post-fix (twice, identical hashes; the ring-16 variants are byte-identical to the pre-fix v1 files). Own-repo and abstain use the 8-chunk `-v2` sets (D021). `realfim hf-check` is still queued (below).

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

All four models (2026-12-22 22:38 – 2026-12-23 08:44 UTC, workstation, CUDA `6a72ead81`, `-np 1`). Runs: `runs/realfim/<model>-baseline/`, `runs/ownrepo/<model>-full/`, `runs/abstain/<model>-full/`. The 0.5B Q4\_K\_M Real-FIM run used `-c 65536` and the default host cache (flags shown not to matter, see Deviations). Intervals are 95%: Wilson for rates, percentile bootstrap over items for mean perplexity. Real-FIM: add 995 items scored per model (5 middles over 4,096 tokens skipped), edit 1,000. Table: `uv run python -m tercel.eval.e01_report other`.

| Model | Real-FIM add ppl (mean) | Real-FIM edit ppl (mean) | Own-repo EM strict, editor / argmax | EM normalized, editor | Suppression, editor | Unwanted (abstain), editor / argmax |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5B bf16 | 1.350 [1.327, 1.378] (median 1.247, pooled 1.216) | 1.274 [1.257, 1.294] (median 1.211, pooled 1.216) | 27.50 [24.5, 30.7] / 27.62 [24.6, 30.8] | 27.62 [24.6, 30.8] | 3.38 [2.3, 4.9] (argmax 0.75) | 28.00 [25.0, 31.2] (own 30.0, public 26.0) / 45.62 [42.2, 49.1] (own 55.5, public 35.8) |
| 0.5B Q8\_0 | 1.351 [1.327, 1.379] (median 1.248, pooled 1.216) | 1.275 [1.258, 1.295] (median 1.211, pooled 1.216) | 27.12 [24.2, 30.3] / 27.12 [24.2, 30.3] | 27.12 [24.2, 30.3] | 4.25 [3.1, 5.9] (argmax 0.88) | 28.75 [25.7, 32.0] (own 32.2, public 25.2) / 46.12 [42.7, 49.6] (own 55.8, public 36.5) |
| 0.5B Q4\_K\_M | 1.358 [1.333, 1.386] (median 1.256, pooled 1.221; 995 scored, 5 middles > 4,096 tokens skipped) | 1.280 [1.262, 1.299] (median 1.220, pooled 1.220; 1,000) | 24.00 [21.2, 27.1] / 24.25 [21.4, 27.3] | 24.00 [21.2, 27.1] | 5.62 [4.2, 7.4] (argmax 1.12) | 29.62 [26.6, 32.9] (own 32.2, public 27.0) / 48.00 [44.6, 51.5] (own 58.2, public 37.8) |
| 1.5B Q4\_K\_M | 1.297 [1.278, 1.320] (median 1.210, pooled 1.186) | 1.235 [1.219, 1.254] (median 1.175, pooled 1.184) | 36.38 [33.1, 39.8] / 36.50 [33.2, 39.9] | 36.38 [33.1, 39.8] | 4.25 [3.1, 5.9] (argmax 0.25) | 17.75 [15.3, 20.6] (own 20.2, public 15.2) / 42.00 [38.6, 45.5] (own 48.5, public 35.5) |

By position type (editor mode, unwanted %): `eol` 40.0 / 41.2 / 40.2 / 24.7 and `close` 7.7 / 7.7 / 11.7 / 6.0 for bf16 / Q8\_0 / Q4\_K\_M / 1.5B.

**`realfim hf-check`** (HF transformers vs the server's forced-decode log-probs, 50 items, bf16): queued since 08:44 UTC on 2026-12-23 behind another agent's GPU job (`bench_throughput.py configs/bench_e16_…`), which took the GPU lock first. It runs automatically when the lock frees; result in `runs/e01-20261222/hf-check.log` and `runs/realfim/qwen2.5-coder-0.5b-bf16-baseline/hf_check.jsonl`. Not yet measured.

### Deviations from protocol

- **Sets:** own-repo `ownrepo-v2.jsonl` and abstain `abstain-v2.jsonl` (8-chunk ring, D021) instead of the v1 files named above (16 chunks); same items and cursors, only the extra context differs.
- **Server:** `-np 1` (the D015 measurement under SAFIM → Slots), `-c 16384` and `--cache-ram 0` (after the OOM stop; see SAFIM → Deviations) instead of `-np 8 -c 65536`. 16,384 tokens hold every prompt: the largest measured is 10,809 (abstain ring 16), and /infill keeps up to 15,104 tokens of extra context. The 0.5B Q4_K_M Real-FIM baseline run was made with `-c 65536` and the default cache before the change; a re-run of its 200-item fast subset with the new flags gave bit-identical log-probs (200/200), and own-repo ring 16 gave identical outputs for 800/800 items in both modes.
- **First launch bug:** the ring-8 own-repo and abstain runs failed once (they looked for a nonexistent `-ring0` file because `--ring-chunks` defaulted to 0); fixed and re-run in the restarted queue.

### Takeaways

Pre-registered hypotheses (Protocol above):
- **bf16 ≥ Q8\_0 ≥ Q4\_K\_M:** held. Real-FIM perplexity orders 1.350 / 1.351 / 1.358 (add; bf16 and Q8\_0 tie) and own-repo EM 27.50 / 27.12 / 24.00. Q4\_K\_M loses about 3.5 points of own-repo EM against bf16, more than on SAFIM.
- **1.5B Q4\_K\_M clearly best:** held. Lowest perplexity (1.297 add, 1.235 edit) and own-repo EM 36.38, 9–12 points above the 0.5B models.
- **`editor` unwanted rate far below `argmax`:** held. 28–30% vs 46–48% for the 0.5B models, 17.8% vs 42.0% for 1.5B. Most of it is at `eol` positions (25–41%); at `close` positions it is 6–12%.
- The editor's abstention costs little: suppression on own-repo items is 3.4–5.6% (argmax 0.3–1.1%), and editor and argmax EM differ by at most 0.25 points.
- The student's two success criteria are set: own-repo EM (editor, strict) ≥ **24.00** and unwanted rate (editor) ≤ **29.62%**, both from 0.5B Q4\_K\_M.
