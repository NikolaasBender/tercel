# After the RAM fix: regeneration checklist

Everything produced on the workstation on 2026-12-20 is **pre-fix and untrusted** ([D012](decisions.md#d012-artifact-integrity-checks-after-silent-bit-flips-on-the-workstation)). Code and tests carry over. This list is merged from the five agents' final reports; their work logs in [journal/worklogs/](journal/worklogs/) have the details.

## 0. Clear the hardware

- [x] XMP off (2026-12-21). It did **not** fix the RAM: 15 recurring bad words at bits 44/46/47 ([D020](decisions.md#d020-xmp-off-didnt-fix-the-ram-one-chip-on-one-dimm-is-bad)).
- [x] Find the bad DIMM with `scripts/dimm_check.sh` (2026-12-22): the TEAMGROUP 32 GB stick from channel A DIMM 1 is bad and was removed ([D022](decisions.md#d022-the-bad-dimm-one-teamgroup-ud4-3200-32-gb-stick-pending-a-swap-check)).
- [x] Final check on the 48 GB layout: PASS in Nick's 2-round sudo run and the parent's 3-round run ([D023](decisions.md#d023-hardware-cleared-48-gb-without-the-bad-stick-d012-restrictions-lifted)).

### Finding the bad DIMM

`scripts/dimm_check.sh "<label>"` fills about 85% of free RAM with 8 parallel pattern testers, keeps the other CPU threads busy (the chip failed under load), and repeats for 2 rounds by default, about 10–20 minutes in all. It prints **PASS** or **FAIL** and appends one line per run to `runs/ramtest/dimm-hunt.tsv`, which is the history across DIMM layouts.

Run it with `sudo` to get two extras: the installed DIMMs from `dmidecode` (slot, size, speed, part number), and the physical address of each bad word. Repeated physical addresses mean the same cells are failing.

1. **Baseline, all four DIMMs:** `sudo scripts/dimm_check.sh "all 4"`. Expect FAIL with flips in byte lane 5 (bits 40–47). The output also lists the DIMMs, which settles the 82 GB total that doesn't add up to 2×16 + 2×32. Note which round the failure appeared in: if it showed up in round 1, two clean rounds in a later layout are reasonable evidence; if it only showed up late, use `ROUNDS=4`.
2. **Halve:** power off and keep only one pair, say the two 32 GB sticks, in the slots the board manual recommends for two DIMMs (usually A2/B2). Run `sudo scripts/dimm_check.sh "only 32GB pair (A2+B2)"`. FAIL means the bad stick is in this pair; PASS means it's in the other pair.
3. **Split the guilty pair:** test each stick of that pair alone (one DIMM in A2), labelling each run with the stick, e.g. `"32GB stick #1 alone"`. The stick that FAILs is the bad one. Write down its label or serial from `dimms.txt` in the log dir.
4. Put back every stick except the bad one, run step 0's final check, and add the layout and verdict to [decisions.md](decisions.md).

If you have to run on the bad stick for a while, `sudo` runs list the bad physical pages. The kernel's `memmap=` option can hide those from Linux as a stopgap (escape `$` in GRUB). Treat that as temporary: weak cells it doesn't cover can still flip.

- [ ] Run `uv run pytest` twice; both runs pass.

## 1. Inputs

- [ ] Stack download finished (1164/1164 files on 2026-12-21). Run `uv run python -m tercel.data.verify_download --quarantine` to check every parquet against its HF sha256.
- [ ] Re-download the HF models and check each against its LFS sha256. The 1.5B safetensors in the cache is corrupt. Don't use the shared cache's blob filenames as expected hashes: they are xetHashes.
- [ ] Copy the laptop-built baseline GGUFs into `data/gguf/` and check them against `~/tercel/models/SHA256SUMS` (commands in [eval-safim.md](eval-safim.md)).
- [ ] Delete every GGUF in `checkpoints/gguf/` and reconvert it; both stock F32 conversions had flipped bits.

## 2. Builds and services

- [ ] Rebuild llama.cpp on the workstation (CPU and CUDA builds, and the fork's CUDA build; the fork's current CUDA build predates the activation quantizer). Accept a build only if two O_DIRECT hashes of the binaries agree.
- [ ] Rebuild the ExecEval image (`patches/safim/execeval/0001`). Then re-run SAFIM's `setup_tree_sitter.bash`, the ExecEval gold check, the tree-sitter parity check and the harness smoke tests.

## 3. Data (Phase 1)

In this order, from `configs/data.toml`:

- [ ] Rebuild the eval index (`python -m tercel.data.build index --config configs/data.toml`) and compare it with the pre-fix npz sha256 `48374e06…`.
- [ ] Run `verify_infill` on the CPU build.
- [ ] Build the pilot twice; the two runs must be byte-identical to each other. Compare them with the pre-fix manifest sha256 `8d3fcf4e…` as well.
- [ ] Full build: the `scan`, `build`, `report` and `validate` stages. Re-measure how many FIM examples have no extra-context chunks (54% in the pilot).

## 4. Eval sets

- [ ] Rebuild the own-repo set, the abstain set, the fast-subset ids, the latency sessions and the manifest. Compare their hashes with EvalSets' work log (§4–5).

## 5. Experiments

- [ ] **E03:**
  - Re-run the three sweep configs, each under the GPU lock with nothing else on the GPU.
  - Then the 30-minute run (`configs/bench_distill_30min.toml`). It also exports the briefly trained student used for E04.
  - Re-run the 0.5B bf16-cast study: `uv run python -m tercel.student.bf16_cast --lrs 1e-6,1e-5,3e-5,1e-4 --steps 1,10,100,1000` (claim C12).
- [ ] **E04:**
  - `uv run python scripts/parity.py --variant e03-tq2_0-q8emb-cpu` gives the Gate 0 number. Run the other `e03-*` variants too.
  - Then `scripts/parity_regression.py` on a fresh, verified stock F32 GGUF.
- [ ] **E01:** full SAFIM for 4 models × 2 modes (about 16–24 h, estimate), then `safim_fast track`, then the "Other metrics" commands. Don't wrap `client.py` runs in `flock`: the client takes the GPU lock itself. `realfim hf-check` does need `flock`.
- [ ] Measure 1-slot vs 8-slot greedy agreement on the fast subset ([D015](decisions.md#d015-evaluation-protocol-details)).

## 6. Laptop (not affected by the fault, but needs a clean state)

- [ ] Free RAM (stop `ollama serve`; swap was full), then re-run E02 for all four models. The 1.5B run was OOM-killed.
- [ ] Run llama-bench for the dummy student with the activation quantizer on and off ([D013](decisions.md#d013-ternary-storage-in-gguf-and-subln-as-optional-tensors-on-qwen2)).

## Cleanup

- Delete `runs/safim/smoke-untrusted-*` and `convcheck/`.
- Keep `data/quarantine/` until the paper's threats-to-validity section is written.
