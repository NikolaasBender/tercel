# Claims ledger

Every claim the paper might make, written down before the evidence exists. Status is one of: `hypothesis` (stated before measuring), `supported`, `refuted`, `untested` (dropped or out of scope), `open` (no direction predicted). A claim only moves out of `hypothesis` with a link to an experiment page that has measured results. Refuted claims stay in the ledger and go into the paper as negative results.

C01–C12 were pre-registered on 2026-12-20, from [plan.md](../docs/plan.md).

| ID | Claim | Source in plan | Evidence | Status |
| --- | --- | --- | --- | --- |
| <a id="c01"></a>C01 | The ternary student's SAFIM pass@1 (mean of block, control, api) on the XPS is ≥ Qwen2.5-Coder-0.5B Q4\_K\_M | Success criteria | E01, E12 | hypothesis |
| <a id="c02"></a>C02 | Own-repo FIM exact match ≥ Q4\_K\_M | Success criteria | E01, E12 | hypothesis |
| <a id="c03"></a>C03 | Unwanted-suggestion rate on the abstain set ≤ Q4\_K\_M | Success criteria | E01, E12 | hypothesis |
| <a id="c04"></a>C04 | Median time to suggestion in llama.vscode on the laptop ≤ Q4\_K\_M | Success criteria | E02, E12 | hypothesis. Baseline: Q4\_K\_M 2,570 ms median ([E02](../docs/experiments/E02-latency.md) run 2). E12 must run baseline and student back to back in the same laptop state |
| <a id="c05"></a>C05 | The GGUF is about 200 MB, against about 400 MB for Q4\_K\_M | Scope (estimate) | E12; size known now from E04 and D013 | **partly supported**: the dummy student's TQ2\_0+Q2\_0 GGUF with a Q8\_0 embedding is 249.6 MB, against 397.8 MB for Q4\_K\_M (0.63×). The ~200 MB estimate didn't account for the Q8\_0 embedding. File sizes are deterministic, so the RAM fault doesn't affect them |
| <a id="c06"></a>C06 | llama.cpp ternary inference of Qwen2 with SubLN matches PyTorch fake-quant: top-1 agreement ≥ 99%, mean KL < 0.01 | Phase 0 | E04, E12 | hypothesis; to be judged on a trained student (D014). Pre-fix debugging runs show exact agreement with the activation quantizer off |
| <a id="c07"></a>C07 | BitDistill (CE + LD + AD) fits in 24 GB at 2–4k context with fused, chunked losses and a 1k relation window (12–17 GB) | 3090 budget | [E03](../docs/experiments/E03-throughput.md) | **supported, pre-fix**: 14.0 GiB reserved at 2048×8 and 4096×4; 5,759 tok/s. Re-confirm after the RAM fix (D012) |
| <a id="c08"></a>C08 | An AST-FIM bf16 fine-tune makes a better teacher than stock Qwen2.5-Coder-0.5B on SAFIM | Phase 2 | E06 | hypothesis |
| <a id="c09"></a>C09 | Without a warm-up, distillation on code gets the student within about 2 SAFIM points of the teacher (Gate 1 passes) | Phase 4 / 5 | E10, E11 | hypothesis |
| <a id="c10"></a>C10 | Later layers are better targets for attention-relation distillation on FIM | Phase 4 | E08 | hypothesis |
| <a id="c11"></a>C11 | Loss on the middle span only, compared with loss on all tokens | Open questions | E09 | open |
| <a id="c12"></a>C12 | Exporting ternary codes directly preserves updates that a bf16 cast at export would revert | Phase 3 | E12 (and an export A/B); `tercel.student.bf16_cast` | hypothesis. The tiny-model test shows the effect; the 0.5B study output was corrupted by the RAM fault (impossible counts near 2^46) and must be re-run |
| <a id="c13"></a>C13 | llama.cpp's TQ2\_0/TQ1\_0 can't store Qwen2.5-0.5B's ternary linears, because rows of 896 aren't a multiple of 256. Stock `llama-quantize` silently falls back to Q4\_0, which isn't exact for {−s, 0, +s}, so a ternary model needs a mixed storage scheme | Found in Phase 0 | [E04](../docs/experiments/E04-parity.md), [D013](../docs/decisions.md#d013-ternary-storage-in-gguf-and-subln-as-optional-tensors-on-qwen2) | supported (follows from the block format; fork converter uses TQ2\_0+Q2\_0) |
| <a id="c14"></a>C14 | An untrained student straight after surgery is numerically chaotic under per-token int8 activations, so logit-parity gates have to be judged on a trained student | Found in Phase 0 | E04, [D014](../docs/decisions.md#d014-gate-0-parity-is-judged-on-a-briefly-trained-student-not-the-untrained-dummy) | hypothesis, pre-fix evidence: fp32 vs fp64 PyTorch gives top-1 0.441, KL 0.526 |
| <a id="c15"></a>C15 | With llama.vscode as shipped, laptop time to suggestion at 0.5B is dominated by prompt processing, not the weight format | Found in Phase 0 | [E02](../docs/experiments/E02-latency.md) | supported for the baselines. Run 2 medians: 2.57 s (Q4\_K\_M), 2.70 s (Q8\_0), 3.02 s (bf16), with overlapping CIs. The order is the same in run 1 (2.80 / 2.95 / 3.00 s). For C04, the student has to win on prompt processing |
