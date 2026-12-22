# After the RAM fix: regeneration checklist

Everything produced on the workstation on 2026-12-20 is **pre-fix and untrusted** ([D012](decisions.md#d012-artifact-integrity-checks-after-silent-bit-flips-on-the-workstation)). Code and tests carry over. This list is merged from the five agents' final reports; their work logs in [journal/worklogs/](journal/worklogs/) have the details.

## 0. Clear the hardware

- [x] XMP off (2026-12-21). It did **not** fix the RAM: 15 recurring bad words at bits 44/46/47 ([D020](decisions.md#d020-xmp-off-didnt-fix-the-ram-one-chip-on-one-dimm-is-bad)).
- [ ] memtest86+: record the failing physical addresses and bit masks, then remove or replace the bad stick. Record the final DIMM layout in [decisions.md](decisions.md).
- [ ] `uv run python scripts/ramtest.py --gb 48 --passes 6` reports `TOTAL bad words: 0`. Run it while the machine is under the agents' normal kind of load, since the errors showed up under load.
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
