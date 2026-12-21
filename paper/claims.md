# Claims ledger

Every claim the paper might make, written down before the evidence exists. Status is one of: `hypothesis` (stated before measuring), `supported`, `refuted`, `untested` (dropped or out of scope), `open` (no direction predicted). A claim only moves out of `hypothesis` with a link to an experiment page that has measured results. Refuted claims stay in the ledger and go into the paper as negative results.

C01–C12 were pre-registered on 2026-12-20, from [plan.md](../docs/plan.md).

| ID | Claim | Source in plan | Evidence | Status |
| --- | --- | --- | --- | --- |
| <a id="c01"></a>C01 | The ternary student's SAFIM pass@1 (mean of block, control, api) on the XPS is ≥ Qwen2.5-Coder-0.5B Q4\_K\_M | Success criteria | E01, E12 | hypothesis |
| <a id="c02"></a>C02 | Own-repo FIM exact match ≥ Q4\_K\_M | Success criteria | E01, E12 | hypothesis |
| <a id="c03"></a>C03 | Unwanted-suggestion rate on the abstain set ≤ Q4\_K\_M | Success criteria | E01, E12 | hypothesis |
| <a id="c04"></a>C04 | Median time to suggestion in llama.vscode on the XPS ≤ Q4\_K\_M | Success criteria | E02, E12 | hypothesis |
| <a id="c05"></a>C05 | The GGUF is about 200 MB, against about 400 MB for Q4\_K\_M | Scope (estimate) | E12 | hypothesis |
| <a id="c06"></a>C06 | llama.cpp ternary inference of Qwen2 with SubLN matches PyTorch fake-quant: top-1 agreement ≥ 99%, mean KL < 0.01 | Phase 0 | E04, E12 | hypothesis |
| <a id="c07"></a>C07 | BitDistill (CE + LD + AD) fits in 24 GB at 2–4k context with fused, chunked losses and a 1k relation window (12–17 GB) | 3090 budget | E03 | hypothesis |
| <a id="c08"></a>C08 | An AST-FIM bf16 fine-tune makes a better teacher than stock Qwen2.5-Coder-0.5B on SAFIM | Phase 2 | E06 | hypothesis |
| <a id="c09"></a>C09 | Without a warm-up, distillation on code gets the student within about 2 SAFIM points of the teacher (Gate 1 passes) | Phase 4 / 5 | E10, E11 | hypothesis |
| <a id="c10"></a>C10 | Later layers are better targets for attention-relation distillation on FIM | Phase 4 | E08 | hypothesis |
| <a id="c11"></a>C11 | Loss on the middle span only, compared with loss on all tokens | Open questions | E09 | open |
| <a id="c12"></a>C12 | Exporting ternary codes directly preserves updates that a bf16 cast at export would revert | Phase 3 | E12 (and an export A/B) | hypothesis |
