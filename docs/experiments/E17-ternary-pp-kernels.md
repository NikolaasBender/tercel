# E17: Ternary prompt-processing kernels on the laptop

- **Status:** done, except the laptop half of the logits comparison (see Deviations). Protocol fixed 2026-12-23 ~04:31 EST, before the measurements below; development measurements taken while the kernel was written are in the [Kernel2 work log](../journal/worklogs/2026-12-23-Kernel2.md) and are not results.
- **Phase:** 0 ([plan](../plan.md))
- **Paper:** [C04](../../paper/claims.md#c04) (latency criterion), [C15](../../paper/claims.md#c15) (editor latency is prompt processing), [C17](../../paper/claims.md#c17) (the student's prompt processing was slower than Q4\_K\_M's); [D030](../decisions.md#d030-gate-0-status-serving-passed-parity-waits-for-e16-prompt-processing-speed-is-now-the-main-risk)

## Question

Can an int8 × ternary GEMM for prompt batches make the ternary student process prompts on the laptop at least as fast as 0.5B Q4\_K\_M, without changing a single bit of the per-row int8 path's results? If it can, prompt processing stops being the risk for C04 (D030); if not, the bottleneck decides the next kernel step.

## Protocol (fix before running)

- **Hypothesis / expected result:**
  - Profile of the per-row path (development, laptop, pp512, 4 threads): ternary `MUL_MAT` is ~91% of the graph time and runs the TQ2\_0/Q2\_0 `vec_dot` one dot product at a time at ~100 GMAC/s on 4 cores; the laptop's AVX512-VNNI peak is 64 int8 MAC per cycle per core.
  - A GEMM that unpacks each ternary weight panel once and multiplies with `vpdpbusd` should run the matmuls several times faster, so pp512 of the student should be **well above** Q4\_K\_M (prediction: ≥ 2×), with tg unchanged (tg keeps the `vec_dot` path).
  - Falsified if the student's pp512 at 4 threads stays below Q4\_K\_M's.
- **Model(s):** student `e03-student-tq2_0.gguf` (sha256 `d3141d8afc6466dbec217ca9d1d1f312640b7a78d43b1e28061bee6eb7aa9a5b`; TQ2\_0 + Q2\_0, Q8\_0 embedding, `qwen2.activation_int8_per_token = true`; the 608-step E03 student, not a quality model); baseline `qwen2.5-coder-0.5b-q4_k_m.gguf` (sha256 `0f962456ff91117847ef3e772840732c092ad62935a77bdd18808dea641c4709`). Both checked with `sha256sum` on the laptop before the run. No reconversion: the per-row path and the GEMM read the same file format.
- **Builds** (laptop, gcc 13.3, `-DGGML_NATIVE=ON`, CMake flags as in the [runbook](../runbook.md#laptop-xps-13-9310-i7-1185g7)), each recorded with commit and tree hash:
  - **old**: the fork before the per-row path, `~/tercel/third_party/llama.cpp-tercel/build` (patches 0001–0004, tree `8352ccb0…`), the build of D030's numbers;
  - **row**: per-row int8 path, `~/tercel/third_party/llama.cpp-tercel-rowq/build` (patches 0001–0006 applied with `git am`, tree `305601d9…` = fork `10a613c56`);
  - **gemm**: this experiment, `~/tercel/third_party/llama.cpp-tercel-pp/build` (patches 0001–0006 + the exported 0007+ applied with `git am`; tree = fork branch `tercel/pp-wip`);
  - **upstream** `~/tercel/third_party/llama.cpp/build` (`6a72ead8`), for Q4\_K\_M only (E02's runtime).
- **Speed:** `llama-bench -m <gguf> -p 512,1024 -n 128 -r 5 -t 4,8 -o jsonl` (llama-bench defaults otherwise: `-b 2048 -ub 512`, flash attention auto, F16 KV), plus the editor's batch shape `-p 1024 -n 0 -ub 1024 -b 1024 -r 5 -t 4,8`.
  - Runs: student × {old, row, gemm}, Q4\_K\_M × {upstream, gemm}.
  - **Two rounds**, the second in reverse order, by the committed script [`scripts/e17_laptop_bench.sh`](../../scripts/e17_laptop_bench.sh). Each round starts once the 1-minute load average is below 0.5; invocations are 60 s apart (the load average still carries the previous invocation, so it cannot gate each one). Recorded per invocation, before and after: `/proc/loadavg`, `MemAvailable`, swap use, CPU governor, mean CPU MHz (`/proc/cpuinfo`) and package temperature.
  - Reported: mean ± SD over the 5 repeats per round (llama-bench's), for both rounds.
- **Exactness:**
  1. Unit test `tests/test_act_i8_gemm.py` (numpy int64 reference, and every GEMM row against the same row computed alone on the `vec_dot` path, bit for bit) on the laptop (AVX512-VNNI kernel) and the workstation (AVX2 kernel); `tests/test_parity_rowquant.py` on the workstation.
  2. Full-vocabulary logits of **gemm** vs **row**, bit for bit, on the parity prompts (`configs/parity_prompts.jsonl`; all 200, or the first 20 if 200 does not fit the time), Gate 0 llama settings of `configs/parity_e04_kernel.json` (`-c 4096 -b 4096 -ub 1024 -ctk f16 -ctv f16 -fa auto`), with `scripts/logits_hash.py` (sha256 of every prompt's logits): on the laptop (4 threads, inside `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0`: its swap is full but ~8.6 GB are available; the 3,728-token prompt needs a ~2.3 GB output buffer plus ~0.6 GB of compute buffer; if that does not fit, the prompts of ≤ 2,048 tokens with `-b 2048`) and on the workstation (AVX2, 8 threads, 8 GB scope).
  3. `scripts/parity_regression.py` on stock Qwen2.5-Coder-0.5B F32: upstream vs the gemm fork build, bit-identical required (workstation).
- **Metric and the threshold that decides:** student pp512 at 4 threads (the D030 setting), **gemm** vs Q4\_K\_M, same round: "reaches" if the student's mean is ≥ Q4\_K\_M's, "beats" if the two ± SD intervals do not overlap. Exactness is pass/fail: any differing bit in (1)–(3) fails the kernel.
- **Optional:** E02's replay (8 ring chunks, D021) for the student on the gemm build's `llama-server`, under the laptop lock, to turn the pp gain into time to suggestion. The student is not a quality model, so its suggestions (and hence request mix) differ from a trained student's; the number is indicative only.
- **Budget:** about 30 min of laptop time for the benches, 15–30 min for the laptop logits run; workstation runs in 8 GB scopes at ≤ 8 threads.

## Environment

| Field | Value |
| --- | --- |
| Date started | 2026-12-23 04:31:48 EST (laptop bench and workstation regression) |
| Git commit | tercel `daa67e3` (dirty: E17 files, `scripts/logits_hash.py`, `scripts/e17_*`, `tests/test_act_i8_gemm.py`, patch 0007 uncommitted; synced to the laptop with scp) |
| Machine | laptop XPS 13 9310 (i7-1185G7, 4C/8T, AVX512-VNNI; Ubuntu 24.04, kernel 7.0.0-44, governor `powersave`, swap full at 4.1 GB, ~8.6 GB available); workstation 3950X (AVX2) for the AVX2 checks |
| llama.cpp | old: `79aa10894` (tree `8352ccb0…`, build 13563); row: `7a2872dc1` (tree `305601d9…` = fork `10a613c56`, build 13565); gemm: `644a7a3aa` (tree `b8595587…` = fork `5920ed90d` on `tercel/pp-wip`, build 13566); upstream `6a72ead81` (build 13559). Laptop builds gcc 13.3.0; workstation gcc 14.2.0 |
| Command | `scripts/e17_laptop_bench.sh ~/tercel/runs/kernel2/e17`; `runs/kernel2/laptop_hash.sh`; `runs/kernel2/ws_chain.sh` (commands in the [work log](../journal/worklogs/2026-12-23-Kernel2.md)) |
| Run dir | laptop `~/tercel/runs/kernel2/e17/`, copied to workstation `runs/kernel2/e17/`; `runs/kernel2/hash-*.json`; `runs/parity/regression-pp/` |

## Results
### Speed (laptop, 2026-12-23 04:31–05:09 EST)

Tables made by `python3 scripts/e17_summarize.py runs/kernel2/e17` from the `llama-bench` JSONL; tok/s, mean ± SD of
5 repeats, round 1 / round 2 (round 2 in reverse order). Round 1 started at load 0.39 with 8.6 GB available; between
invocations the 1-minute load was 0.5–2.3 (our own previous invocation), the package cooled to 40–48 °C, and it
reached 69–89 °C during the runs (the gemm student's pp tests ran hottest). Governor `powersave` throughout. All
model checksums OK.

**4 threads**

| run | pp512 | pp1024 | tg128 | pp1024 (`-ub 1024`) |
| --- | --- | --- | --- | --- |
| student, old | 271.0 ± 4.3 / 263.4 ± 2.6 | 219.2 ± 21.0 / 219.2 ± 19.5 | 81.7 ± 0.4 / 81.7 ± 0.4 | 246.3 ± 10.1 / 246.0 ± 8.6 |
| student, row | 301.1 ± 2.8 / 307.7 ± 7.3 | 253.5 ± 25.5 / 253.2 ± 21.9 | 93.4 ± 0.2 / 91.3 ± 2.2 | 280.5 ± 7.9 / 282.3 ± 10.7 |
| **student, gemm** | **1390.1 ± 4.3 / 1309.3 ± 16.2** | **1189.2 ± 3.9 / 1136.8 ± 11.7** | 110.5 ± 0.3 / 107.8 ± 0.5 | **1159.0 ± 2.1 / 1135.2 ± 12.6** |
| Q4\_K\_M, upstream | 471.0 ± 8.9 / 460.4 ± 2.8 | 413.5 ± 10.2 / 405.4 ± 7.9 | 80.4 ± 5.5 / 80.8 ± 5.2 | 422.7 ± 9.5 / 421.8 ± 8.4 |
| Q4\_K\_M, gemm build | 464.7 ± 1.7 / 470.3 ± 2.0 | 416.4 ± 10.5 / 426.1 ± 10.1 | 79.5 ± 5.0 / 80.7 ± 5.4 | 422.2 ± 8.1 / 421.1 ± 7.2 |

**8 threads**

| run | pp512 | pp1024 | tg128 | pp1024 (`-ub 1024`) |
| --- | --- | --- | --- | --- |
| student, old | 211.2 ± 15.1 / 218.1 ± 0.7 | 212.2 ± 1.6 / 211.6 ± 2.1 | 82.3 ± 2.0 / 82.8 ± 2.0 | 208.2 ± 1.9 / 208.3 ± 2.8 |
| student, row | 243.7 ± 4.6 / 243.8 ± 3.7 | 240.1 ± 1.3 / 234.9 ± 7.3 | 100.5 ± 1.8 / 97.5 ± 2.1 | 235.0 ± 0.9 / 234.5 ± 2.7 |
| **student, gemm** | **1408.0 ± 22.7 / 1365.0 ± 18.4** | **1220.4 ± 5.8 / 1191.9 ± 7.1** | 119.8 ± 2.4 / 118.6 ± 4.5 | **1201.6 ± 36.3 / 1186.4 ± 19.8** |
| Q4\_K\_M, upstream | 363.9 ± 1.8 / 364.5 ± 4.1 | 350.8 ± 1.2 / 351.7 ± 2.9 | 81.7 ± 4.7 / 84.3 ± 0.9 | 383.6 ± 36.1 / 383.9 ± 46.1 |
| Q4\_K\_M, gemm build | 360.6 ± 12.5 / 361.2 ± 8.5 | 352.4 ± 4.2 / 349.3 ± 8.5 | 83.5 ± 1.6 / 83.5 ± 2.7 | 384.9 ± 40.5 / 388.8 ± 41.5 |

**Student ÷ Q4\_K\_M (upstream), same round** (round 1 / round 2)

| student build | threads | pp512 | pp1024 | tg128 | pp1024 (`-ub 1024`) |
| --- | --- | --- | --- | --- | --- |
| old | 4 | 0.58 / 0.57 | 0.53 / 0.54 | 1.02 / 1.01 | 0.58 / 0.58 |
| row | 4 | 0.64 / 0.67 | 0.61 / 0.62 | 1.16 / 1.13 | 0.66 / 0.67 |
| **gemm** | **4** | **2.95 / 2.84** | **2.88 / 2.80** | 1.38 / 1.33 | **2.74 / 2.69** |
| old | 8 | 0.58 / 0.60 | 0.61 / 0.60 | 1.01 / 0.98 | 0.54 / 0.54 |
| row | 8 | 0.67 / 0.67 | 0.68 / 0.67 | 1.23 / 1.16 | 0.61 / 0.61 |
| **gemm** | **8** | **3.87 / 3.74** | **3.48 / 3.39** | 1.47 / 1.41 | **3.13 / 3.09** |

- **Verdict: the student's prompt processing now beats Q4\_K\_M** by 2.8–3.0× at 4 threads (pp512 1390 / 1309 vs
  471 / 460 tok/s; the ± SD intervals are far apart) and 3.1–3.9× at 8 threads, in every test and both rounds.
  Against the per-row path the GEMM is 4.3–4.6× (pp512, 4 threads).
- The gemm build leaves Q4\_K\_M where upstream has it (464.7 / 470.3 vs 471.0 / 460.4 at pp512, 4 threads): stock
  models do not reach the new code.
- Round 2 of the gemm student is 4–6% below round 1 at 4 threads; its runs reached the highest package temperatures
  (84–89 °C at the end), so this is probably thermal [inference]. The verdict holds in either round.
- **D030's baseline gap was understated.** In the same session, the old path's pp512 is 0.57–0.58× Q4\_K\_M at 4 threads,
  not the 0.76× (278.5 vs 364.8) of D030: the old path reproduces (271.0 / 263.4 vs 278.5), but Q4\_K\_M at 4 threads
  measures 460–471 here. D030's run (laptop `~/tercel/runs/bench-student/*.jsonl`) did use 4 threads (old fork build
  `79aa10894`), but Q4\_K\_M ran third, back to back with no pause, 37 s after the first student test started
  (08:50:58, 08:51:16, 08:51:35 UTC); its 364.8 equals this session's 8-thread value, and a power-limited CPU is the
  likely cause [inference]. D030's direction (student slower at pp) holds; the size was −42%, not −24%.
- tg128 is not a kernel result here: generation (one src1 row) takes the unchanged `vec_dot` path in the row and gemm
  builds, yet gemm's tg128 is 16–19% higher. In each invocation tg128 follows the pp tests, which take 4–5× longer on
  the row build, so the CPU enters tg128 hotter and deeper into its power limits [inference]. A tg-only check is
  below.

### Exactness

| check | machine / kernel | result |
| --- | --- | --- |
| `tests/test_act_i8_gemm.py` (int64 reference; every GEMM row vs the same row alone on `vec_dot`; block scale 2 → fallback) | laptop, AVX512-VNNI (final build, standalone `python3`) | 20/20 checks passed |
| same + `tests/test_parity_rowquant.py` | workstation, AVX2 (`5920ed90d`, clean build) | 28 passed |
| mutation: AVX2 pack ignores zero-scale blocks (development build, before the commit) | workstation | 7 TQ2\_0 cases fail (the test catches it); restored |
| stock Qwen2.5-Coder-0.5B F32, upstream vs gemm fork (`scripts/parity_regression.py`, 200 prompts, 4 threads) | workstation | **155,134 / 155,134 positions bit-identical** (`runs/parity/regression-pp/summary.json`) |
| student logits, row (`10a613c56`) vs gemm (`5920ed90d`), 200 prompts, Gate 0 settings, 8 threads (`scripts/logits_hash.py`) | workstation, AVX2 | **200 / 200 prompts bit-identical (155,134 positions)**; wall 737 s (row) vs 435 s (gemm) |
| student logits, row vs gemm on the laptop (AVX512-VNNI), 200 prompts, 4 threads | laptop | **pending, laptop offline 2026-12-23** (the row pass was stopped at 130/200 prompts at 05:20 EST; no hashes JSON was written; the gemm pass never ran) |

## Deviations from protocol

- **Pending, laptop offline 2026-12-23:** the laptop half of the logits comparison (exactness item 2). The row pass was
  stopped at 130/200 prompts at 05:20 EST and never wrote its JSON, so the AVX512-VNNI kernel has no whole-model logits
  comparison yet. Its exactness rests on the unit test (20/20 on the final laptop build, including every GEMM row
  against the `vec_dot` row bit for bit). The AVX2 kernel has the full 200-prompt comparison. To finish: run
  `runs/kernel2/laptop_hash.sh` on the laptop with the `e17.out` wait line removed.
- **Pending, laptop offline 2026-12-23:** the optional E02 replay (`runs/kernel2/laptop_replay.sh`) and the tg-only
  follow-up (`runs/kernel2/laptop_tgcheck.sh`). Both were queued and cancelled before they started.
- **Laptop state at the end:** every job was killed by PID at 05:20 EST, and a check right after showed no llama or
  `laptop_*` processes, so the `flock` holders were gone and `~/tercel/laptop.lock` was free. The laptop went offline
  before a second check and the pull of `~/tercel/runs/kernel2/` (ssh timed out). Copied earlier: the whole bench
  directory `e17/` (JSONL, `.err`, `env.tsv`, `builds.txt`, `models.sha256check`). Not copied (they stay on the laptop):
  the unit-test output (printed, "20 checks passed", recorded here and in the work log), the partial row-hash log,
  the development profiles `prof-*` and the quick benches `quick-*` (their numbers are in the work log).
- Added after the protocol: the laptop memory cap went from 3 to 4 GB before the run, and the per-invocation load
  gate became a per-round gate with 60 s gaps between invocations (both written into the protocol before the
  measurements began).

## Takeaways

- **Prompt processing is no longer a risk for C04.** On the laptop the ternary student now processes prompts
  2.8–3.0× faster than 0.5B Q4\_K\_M at 4 threads and 3.1–3.9× faster at 8, and it still generates faster. The
  per-row path gave the same results more slowly; on the AVX2 kernel this is shown bit for bit over 200 prompts.
- The ternary matmuls now run at the VNNI peak (285 GMAC/s on one core). What remains in pp512 is shared with Q4\_K\_M:
  flash attention ~24%, RMS norm ~8% (the student's 4 norms per layer, including the 4,864-wide SubLN), SwiGLU ~5%.
  Further gains would come from those upstream ops, not from the ternary kernel.
- D030's "−24%" baseline was a power-limited Q4\_K\_M measurement; the same-session gap of the old path was −42%.
- Time to suggestion (C04) still needs E12's back-to-back replay with a trained student. The GEMM build
  (`llama.cpp-tercel-pp`) is the one to use for it.
