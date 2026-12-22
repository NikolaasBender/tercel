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

Not started. The harness smoke test of 2026-12-20 (CPU build, untrusted GGUF, 24 items per mode) is in the [SafimBaselines worklog](../journal/worklogs/2026-12-20-SafimBaselines.md). It is not a result.

| Field | Value |
| --- | --- |
| Date started | — |
| Git commit | — |
| Machine | 3090 workstation (after the RAM fix) |
| GPU, driver, CUDA | RTX 3090, 570.195.03, CUDA build of llama.cpp against CUDA 12.6.3 |
| torch / transformers | not used by this experiment |
| llama.cpp commit | `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (build 13559) |
| Command | `uv run python -m tercel.eval.safim run --model <name> --mode infill` (then `--mode standard`) |
| Run dir | `runs/safim/<model>/<mode>/<split>/` |

Baseline GGUFs. **Source of truth: the laptop builds by EvalSets** (`nick@100.100.56.103:~/tercel/models/`, `SHA256SUMS`, built by `src/tercel/eval/latency_build_gguf.sh`). Each file was built twice with byte-identical results, and the inputs were checked against their HF LFS sha256. They will be copied to `data/gguf/` and re-hashed once the workstation is fixed, so quality and latency use byte-identical files. EvalSets reported on 2026-12-20 that the laptop bf16 has the same tensor data as the workstation's second and third conversions (`runs/safim/convcheck/c2.gguf`, `1d3d70fe…`): all 290 tensors are byte-identical (per-tensor sha256 via GGUFReader). Only the `general.*` metadata differs, because the workstation converted from the HF snapshot directory (name = revision, plus the README model-card fields).

| File | Bytes | sha256 (laptop build) | Verification |
| --- | --- | --- | --- |
| qwen2.5-coder-0.5b-bf16.gguf | 994,156,320 | `8341701b56616c83895a1f51d022a5987c6e4b0ad6e8bbbf97866e8a3328f8ec` | 2 identical builds; tensors equal to workstation c2 |
| qwen2.5-coder-0.5b-q8_0.gguf | 531,073,312 | `138d774e9ab6090d580ffb2f2ba70c3a0d72b74f31ecc61f28fecf780dc4bfe3` | 2 identical builds |
| qwen2.5-coder-0.5b-q4_k_m.gguf | 397,813,024 | `0f962456ff91117847ef3e772840732c092ad62935a77bdd18808dea641c4709` | 2 identical builds |
| qwen2.5-coder-1.5b-q4_k_m.gguf | 986,054,592 | `0c9953e66faf331776b8753b945410486730eeb2d0a473fffadb41b1d569de6d` | 2 identical builds (from a bf16 intermediate `b54c19da2e2b210495e4363570b926446f8d775cbb75bf9d32727cd5c152125d`, 3,093,668,928 B); the laptop's HF download matched LFS `535485b2…`, which the workstation's two downloads did not |

### Results

None yet. These tables are filled in once the runs finish; every cell will carry a date, commit and run directory.

| Model | Mode | block | control | api | **avg(b,c,a)** | block_v2 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5B bf16 | infill | | | | | |
| 0.5B Q8_0 | infill | | | | | |
| 0.5B Q4_K_M | infill | | | | | |
| 1.5B Q4_K_M | infill | | | | | |
| 0.5B bf16 | standard | | | | | |
| 0.5B Q8_0 | standard | | | | | |
| 0.5B Q4_K_M | standard | | | | | |
| 1.5B Q4_K_M | standard | | | | | |

**Fast-subset tracking** (`configs/fast_eval_safim.json`, 1,060 ids; `python -m tercel.eval.safim_fast track`): fast estimate ± SE against the full score for each model and split, and the model-to-model gaps under both. To be filled from the same runs.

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
- **From the plan:** quality is measured on the workstation, not the XPS (D009). The run is postponed until the workstation's RAM is fixed.

### Takeaways

None yet.

## Other metrics

Owned by the EvalSets harness. Definitions and construction are in [eval-sets.md](../eval-sets.md). The models are the four baseline GGUFs listed under [SAFIM → Environment](#environment) (laptop builds, copied to `data/gguf/` after the RAM fix).

**Status: blocked by the workstation RAM fault (2026-12-20).** No baseline numbers have been produced. The eval sets were built on the workstation before the fault was found. They were built twice with byte-identical outputs, and their sha256 values are recorded in the [EvalSets worklog](../journal/worklogs/2026-12-20-EvalSets.md), Section 4. After the fix, rebuild them and compare against those hashes before any run.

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

None yet (blocked; see Status).

| Model | Real-FIM add ppl (mean) | Real-FIM edit ppl (mean) | Own-repo EM strict, editor / argmax | EM normalized, editor | Suppression, editor | Unwanted (abstain), editor / argmax |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5B bf16 | – | – | – | – | – | – |
| 0.5B Q8\_0 | – | – | – | – | – | – |
| 0.5B Q4\_K\_M | – | – | – | – | – | – |
| 1.5B Q4\_K\_M | – | – | – | – | – | – |

### Deviations from protocol

None yet.
