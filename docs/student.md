# Ternary student: design, formulas and choices

Code: [`src/tercel/student/`](../src/tercel/student/). Tests: [`tests/test_student.py`](../tests/test_student.py) (fast, tiny random Qwen2) and [`tests/test_student_slow.py`](../tests/test_student_slow.py) (real 0.5B). Written during Phase 0 ([D008](decisions.md#d008-surgery-code-is-written-in-phase-0-inside-this-repo)); the code moves to `creance` by Phase 3.

| Module | What it holds |
| --- | --- |
| `bitlinear.py` | quantizers, straight-through estimators, `BitLinear` (trainable), `FrozenBitLinear` (from codes), 2-bit pack/unpack |
| `surgery.py` | `surgery(model)`, SubLN insertion, `enable_gradient_checkpointing`, `bitlinears(model)` |
| `export.py` | `export_ternary_v1`, `load_ternary_v1`, `build_student_from_pretrained`, CLI `python -m tercel.student.export` |
| `fliprate.py` | `FlipRateTracker` |
| `losses.py` | fused chunked CE + KL, attention-relation loss, `BitDistillLoss`, `DistillConfig` |
| `bf16_cast.py` | the directed bf16-cast study for claim C12, CLI `python -m tercel.student.bf16_cast` |

## Architecture after surgery

`surgery(model)` works in place on a transformers 5.x `Qwen2ForCausalLM`. In each of the 24 decoder layers:

- `self_attn.{q,k,v,o}_proj` and `mlp.{gate,up,down}_proj` become `BitLinear` with fp32 latent weights copied from the checkpoint (the stock checkpoint is bf16, so the initial latents are exactly bf16-representable). q/k/v keep their biases (unquantized, in the caller's dtype); o/gate/up/down have none, as in Qwen2.
- Two SubLN RMSNorms are added: `self_attn.sub_norm` (dim 896) on the concatenated attention heads before `o_proj`, and `mlp.sub_norm` (dim 4864) on `act(gate(x)) * up(x)` before `down_proj`. Both are HF `Qwen2RMSNorm`, weight initialized to 1, eps = `config.rms_norm_eps` (1e-6), weights fp32.
- Untouched, full precision: `embed_tokens` (tied with `lm_head`), `input_layernorm`, `post_attention_layernorm`, `model.norm`, rotary embeddings.

This is BitDistill Eq. 4–5 for Qwen2. Ternarized parameters: 24 × (896·896 + 2·896·128 + 896·896 + 3·896·4864) = 357,826,560 (measured by the slow test; the plan says ~358M).

**How SubLN is wired.** The norm modules are registered on the attention/MLP modules so state-dict names match the export contract (C1), and `o_proj`/`down_proj` hold an *unregistered* reference to them (`pre_norm`), applied to their input before activation quantization. This avoids copying HF's attention forward into this repo, so transformers updates do not silently diverge from it. `copy.deepcopy` keeps the reference consistent (tested).

## Quantizers

Per-tensor absmean ternary weights (BitDistill Eq. 1–2):

$$\Delta = \max\big(\operatorname{mean}|W|,\ 10^{-5}\big), \qquad C = \operatorname{clip}\big(\operatorname{round}(W/\Delta), -1, 1\big), \qquad W_q = \Delta\, C$$

computed in fp32 from the fp32 latent. Per-token absmax int8 activations (Eq. 3):

$$g = \max\big(\max_j |x_j|,\ 10^{-5}\big), \qquad x_q = \operatorname{clip}\big(\operatorname{round}(127\,x/g), -128, 127\big)\cdot g/127$$

computed in fp32 and cast back to the input dtype. Then $y = x_q W_q^\top + b$.

Choices:
- **ε as a floor, not an additive term.** The paper writes `W/(Δ+ε)` and `127/(γ+ε)`; we clamp Δ and g at 1e-5 (as the BitNet reference code does). The difference is below fp32 resolution for any real tensor; the clamp keeps `Δ·C` exactly the dequantized weight stored in the export.
- **Rounding** is `torch.round` (round half to even). Ties have measure zero for real weights.
- **STE as custom autograd functions.** Forward returns exactly the quantized tensor; backward passes the gradient unchanged to the latent (and to the input for activations). The common `w + (q - w).detach()` idiom was not used because `w + (q - w)` is not bitwise `q` in floating point, which would break exact loader parity, and because it keeps extra tensors alive.
- **Under bf16 autocast** the fp32 `Δ·C` and `x_q` are cast to bf16 by `F.linear`. Codes are never computed from a bf16 value.

## Export format ternary-v1 (contract C1)

`export_ternary_v1(model, out_dir, tokenizer_dir=None)` writes:

- `config.json`: the model's Qwen2 config plus `"tercel": {"format": "ternary-v1", "subln": true, "weight_quant": "absmean-ternary-per-tensor", "act_quant": "absmax-int8-per-token"}`.
- `model.safetensors`: `<lin>.weight_codes` (int8, {-1,0,+1}, [out,in]) and `<lin>.weight_scale` (fp32, shape []) for the 168 ternary linears; q/k/v `.bias`; `self_attn.sub_norm.weight`, `mlp.sub_norm.weight`; embedding and norms under their HF names in the training dtype (fp32). No `lm_head.weight` (tied).
- Optionally the tokenizer files, so llama.cpp's converter can read the directory directly.

Codes come from `ternary_codes_and_scale(latent)`, the same function the training forward calls, so the exported codes are exactly the codes the student was trained with. Export **refuses** non-fp32 latents. There is no bf16 cast on this path ([claim C12](../paper/claims.md#c12)).

`load_ternary_v1(path, device="cpu", dtype=torch.float32)` returns an HF `Qwen2ForCausalLM` in eval mode whose linears are `FrozenBitLinear` (`weight_codes`, `weight_scale` buffers; `W = codes.float() * scale` in fp32). It cannot rebuild trainable latents from codes: re-quantizing `Δ·C` gives a different scale (`mean|Δ·C| = Δ · share of nonzero codes`). Its logits are **bitwise equal** to the in-memory student's on CPU fp32 and on CUDA under bf16 autocast (tests), because both paths run the same ops on the same values.

Untrained ("dummy") student for the parity work (E04): `uv run python -m tercel.student.export --out checkpoints/dummy-student-v1`.

**Note for llama.cpp (TQ2_0).** TQ2_0 stores per 256-element block `d = max|w|` in fp16 and codes `round(w/d)`. Fed `Δ·C`, it recovers `C` exactly (tested against `gguf.quants`), and the runtime weight is `C · fp16(Δ)`, a relative scale error of at most 2^-11.

**2-bit packing.** `pack_ternary`/`unpack_ternary` store `code + 1` in 2 bits, four codes per byte at bit offsets 0, 2, 4, 6. The round trip is exact (tested on all 81 four-code combinations). It is a reference layout for tests, not a GGUF type.

## Flip rate

`FlipRateTracker(model)` keeps the int8 codes of every `BitLinear` (1 byte per ternary weight: 358 MB for the 0.5B student, on the GPU) and `update()` returns the share of codes that changed since the last call. Call it after `optimizer.step()`; every k steps gives the k-step flip rate. Codes are computed with the same quantizer as the forward.

## Distillation loss

$$L = L_{CE} + \lambda L_{LD} + \gamma L_{AD}, \qquad \lambda = 1,\ \gamma = 10^3,\ \tau = 5$$

(plan, Phase 4: BitDistill's summarization settings). N is the number of predicted positions (labels ≠ −100).

$$L_{CE} = \frac1N \sum_t -\log \operatorname{softmax}(z^S_t)[y_t], \qquad L_{LD} = \frac1N \sum_t \mathrm{KL}\big(\operatorname{softmax}(z^T_t/\tau)\ \|\ \operatorname{softmax}(z^S_t/\tau)\big)$$

- **No τ² factor** on LD: BitDistill Eq. 8 has none, and λ, γ were tuned with it absent. (Hinton-style KD multiplies by τ²; with τ = 5 that would make LD 25× larger.)
- **Fused and chunked.** `fused_ce_kl` takes the final hidden states (after `model.norm`) of student and teacher and the two LM-head weights, and walks the positions in chunks (default 1024 in the benchmark, 512 in code). Per chunk it forms student and teacher logits (bf16 matmul, fp32 softmax), adds the loss, and computes the gradients on the spot: ∂/∂z^S = (softmax(z^S) − onehot(y))/N + (λ/τ)(softmax(z^S/τ) − softmax(z^T/τ))/N, then ∂/∂h = g W and ∂/∂W += gᵀ h (accumulated in fp32). Backward only rescales the stored gradients. So at most one chunk of [chunk, 151,936] logits exists at a time, and none is kept for backward. The gradient to `W` reaches the tied embedding. Matches the unfused reference to 1e-5 (values) and 1e-4 (gradients) in float64 (test).

### Attention-relation distillation (AD)

At one decoder layer ℓ (default: the last; the plan sweeps the last 3–4) the q, k, v projection outputs of student and teacher (pre-RoPE, bias included: BitDistill Eq. 6 defines Q = XW_Q) are captured by forward hooks, restricted to a W = 1024-token window [s, s+W). For X ∈ {Q, K, V} the D_X-dim vectors are split into A_r relation heads of size d_r:

$$R_{X,a} = \operatorname{softmax}\Big(\frac{\hat A_{X,a} \hat A_{X,a}^\top}{T}\Big)\in\mathbb R^{W\times W},\quad \hat A = \text{rows L2-normalized}, \qquad L_{AD} = \sum_{X\in\{Q,K,V\}} \frac{1}{B A_r W}\sum_{b,a,i} \mathrm{KL}\big(R^T_{X,b,a,i,:}\ \|\ R^S_{X,b,a,i,:}\big)$$

with T = 1, α = 1 for all three relations, and the softmax over all W positions (no causal mask).

What the paper leaves open, and what we chose:

1. **Eq. 12 vs Algorithm 1.** Eq. 12 (and MiniLMv2) uses `softmax(AAᵀ/√d_r)`; the paper's Algorithm 1 L2-normalizes the rows and divides by an undefined `temperature`. They give losses three orders of magnitude apart. Measured on the untrained student vs the bf16 teacher (2026-12-20, workstation before the RAM fix, so untrusted in detail per [D012](decisions.md), though the orders of magnitude are what matter here; 4×2048 code tokens, window [512,1536), layers 20–23): Eq. 12 gives L_AD ≈ 11–14 (γ·L_AD ≈ 13,000, swamping CE ≈ 12–16), Algorithm 1 with T = 1 gives 0.017–0.027 (γ·L_AD ≈ 17–27), and T = 0.1 gives 2.3–3.3. The noise floor (fp32 copy of the teacher vs the bf16 teacher) is ≈ 0.02–0.04 for Eq. 12 and ≈ 1.5–2.4e-5 for Algorithm 1 with T = 1. **We use Algorithm 1 with T = 1** (`DistillConfig.ad_normalize=True, ad_temperature=1.0`), because only at that scale do the paper's γ values (1e3 to 1e5) give a loss comparable to CE. Eq. 12 is available with `ad_normalize=False`. Proposed as a decision; worth a short sweep in Phase 4.
2. **Relation heads under GQA.** Qwen2.5-0.5B has 14 query heads and 2 KV heads (head dim 64), so D_Q = 896 and D_K = D_V = 128. We use the natural heads: A_r = 14 for Q and 2 for K and V (d_r = 64 throughout). This equals Algorithm 1 run on K/V expanded to 14 heads by `repeat_kv` with `split_heads = 14`: each KV head is just repeated 7 times and the mean over heads is unchanged. `ad_split_heads` overrides it with one A_r for all three.
3. **Pre- vs post-RoPE.** Pre-RoPE projections (Eq. 6). Post-RoPE relations would mix position into Q-Q and K-K similarity.
4. **No causal mask** in the relation softmax: student and teacher states at every position exist and both are causal, so the full W×W relation is well defined. MiniLM (bidirectional encoders) and Algorithm 1 have no mask either.
5. **Window placement.** The plan says "a 1k-token window around the middle span". `BitDistillLoss(..., window_start=s)` takes the start; the data pipeline should pass the FIM middle's position. The benchmark draws it uniformly.
6. **Numerics.** Relations in fp32 with `log_softmax` instead of Algorithm 1's `softmax(...).clamp(1e-8).log()`.
7. **Gradient checkpointing.** The hooks capture only between `start()` and `stop()`, so the recompute during backward does not capture again; gradients with and without checkpointing agree (test).

Memory: one relation tensor is B × A_r × W² fp32 = 14 × 1024² × 4 B = 59 MB per sequence for Q, a few of them alive at once.

## Gradient checkpointing

`enable_gradient_checkpointing(model, every_n_layers=1)` calls transformers 5's `activation_checkpointing_enable` with `use_reentrant=False`. In transformers 5 the checkpoint wraps the decoder layer's `forward`, so module hooks inside the layer re-run on recompute (handled as above).

## The bf16-cast study (claim C12)

`bf16_cast.directed_update_study(weights, lr, steps)` moves each latent by `steps · lr` in a fixed random direction (the size of `steps` Adam updates under a consistent gradient sign, before any bias correction) and compares `codes(W)` (direct export) with `codes(bf16(W))` (an exporter that casts to bf16 first, as TII's onebitllms does). The mechanism: the stock latents are bf16 values, and an update smaller than half a bf16 ulp of the weight (≈ 6e-5 for |w| ≈ 0.02) rounds straight back to the original value, so every code flip it caused is lost.

Pre-fix status (2026-12-20, superseded): only the tiny-model unit test (`test_bf16_cast_reverts_small_updates`) was trusted. In it, one step of 1e-5 flipped 0.059% of codes, and the bf16-cast export reverted 100% of those flips. The 0.5B run produced corrupted counts on the faulty RAM ([D012](decisions.md)); its output is kept in `runs/bf16-cast-prefix/`.

### Results on the real 0.5B (post-fix, 2026-12-22)

Command: `HF_HUB_OFFLINE=1 flock /tmp/tercel-gpu.lock uv run python -m tercel.student.bf16_cast --lrs 1e-6,1e-5,3e-5,1e-4 --steps 1,10,100,1000`. Setup: RTX 3090, git `156318f-dirty`, torch 2.14.1+cu126; 357,826,560 codes (all 168 q/k/v/o/gate/up/down weights of Qwen2.5-Coder-0.5B snapshot `8123ea2e`), seed 0, about 80 s per run. Output: `runs/bf16-cast/study-0.5b.jsonl`.

Integrity checks:
- Every count was taken two ways (`count_nonzero` and an int32→int64 sum), and the run raises on any disagreement. None occurred.
- The run was repeated (`study-0.5b.run2.jsonl`). Both outputs are byte-identical, sha256 `0b2784a1…`.
- The one pre-fix row that the RAM fault did not corrupt in an obvious way (lr 1e-6, 1 step) matches exactly.

The update is `W0 + steps·lr·d`, so the result depends only on the displacement `steps·lr`. Runs with equal products gave identical rows (for example, 1e-6×100, 1e-5×10 and 1e-4×1). The 16 runs therefore cover 10 distinct displacements:

| displacement steps·lr | runs (lr × steps) | flipped (direct export vs init) | differ (direct vs bf16-cast) | flips reverted by the cast |
| --- | --- | --- | --- | --- |
| 1e-6 | 1e-6×1 | 0.0055 % | 0.0055 % | **100 %** |
| 1e-5 | 1e-6×10, 1e-5×1 | 0.038 % | 0.038 % | **100 %** |
| 3e-5 | 3e-5×1 | 0.121 % | 0.036 % | 26.9 % |
| 1e-4 | 1e-6×100, 1e-5×10, 1e-4×1 | 0.410 % | 0.049 % | 6.3 % |
| 3e-4 | 3e-5×10 | 1.23 % | 0.020 % | 0.16 % |
| 1e-3 | 1e-6×1000, 1e-5×100, 1e-4×10 | 4.08 % | 0.045 % | 0.57 % |
| 3e-3 | 3e-5×100 | 12.2 % | 0.036 % | 0.24 % |
| 1e-2 | 1e-5×1000, 1e-4×100 | 38.1 % | 0.038 % | 0.03 % |
| 3e-2 | 3e-5×1000 | 65.3 % | 0.051 % | 0 % |
| 1e-1 | 1e-4×1000 | 66.7 % | 0.020 % | 0 % |

Reading for C12:
- **Small total movement is erased completely.** Up to a displacement of 1e-5, which is one Adam step at lr 1e-5 or ten at lr 1e-6, the bf16-cast export reverts every code flip that training caused. The latents start bf16-representable, and the move is below half a bf16 ulp.
- At 3e-5 it still erases about a quarter of the flips, and at 1e-4 about 6 %.
- Beyond that, the reverted share falls below 1 %. A floor remains: about 0.02–0.05 % of all codes (~70k–180k weights) differ between the two exports at every displacement, because bf16 rounding of the weight and of the absmean scale moves values across the ±Δ/2 thresholds in either direction.
- So a bf16-cast export is lossy for any student. It is catastrophic (100 % of training's effect lost) exactly in the low-lr / few-step regime of short fine-tunes and late-training updates. The direct fp32 export has no such loss by construction.
- Context from the 30-minute E03 run (lr 1e-5, warm-up 5, [E03](experiments/E03-throughput.md)): 0.22–0.34 % of codes flip per 100 steps.
