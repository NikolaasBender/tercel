"""Fast tests for the ternary student on a tiny random Qwen2 config (CPU, a few seconds)."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

from tercel.student import (
    BitLinear,
    FlipRateTracker,
    act_quant_int8,
    bitlinears,
    enable_gradient_checkpointing,
    export_ternary_v1,
    load_ternary_v1,
    pack_ternary,
    surgery,
    ternary_codes_and_scale,
    unpack_ternary,
)
from tercel.student.bf16_cast import directed_update_study
from tercel.student.losses import (
    BitDistillLoss,
    DistillConfig,
    attention_relation_loss,
    fused_ce_kl,
    reference_ce_kl,
    shift_labels,
)

VOCAB = 512


def tiny_config(**kw) -> Qwen2Config:
    base = dict(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=160,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
    )
    base.update(kw)
    return Qwen2Config(**base)


def tiny_student(seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    m = Qwen2ForCausalLM(tiny_config()).float()
    with torch.no_grad():  # nonzero biases so their path is exercised
        for layer in m.model.layers:
            for k in ("q_proj", "k_proj", "v_proj"):
                getattr(layer.self_attn, k).bias.normal_(0, 0.02)
    return surgery(m)


def ids(b=2, t=24, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (b, t), generator=g)


# --------------------------------------------------------------------------- quantizer


def test_codes_only_ternary():
    torch.manual_seed(0)
    for w in (torch.randn(37, 53), torch.randn(8, 8) * 1e4, torch.zeros(4, 4), torch.randn(16, 16) * 1e-8):
        codes, scale = ternary_codes_and_scale(w)
        assert set(codes.unique().tolist()) <= {-1.0, 0.0, 1.0}
        assert scale.dim() == 0 and scale.dtype == torch.float32 and scale > 0
    m = tiny_student()
    for name, mod in bitlinears(m):
        c, s = mod.codes_and_scale()
        assert c.dtype == torch.int8 and set(c.unique().tolist()) <= {-1, 0, 1}, name


def test_exported_codes_only_ternary(tmp_path):
    export_ternary_v1(tiny_student(), tmp_path)
    sd = load_file(str(tmp_path / "model.safetensors"))
    code_keys = [k for k in sd if k.endswith(".weight_codes")]
    assert len(code_keys) == 2 * 7
    for k in code_keys:
        assert sd[k].dtype == torch.int8 and set(sd[k].unique().tolist()) <= {-1, 0, 1}
        s = sd[k.replace("_codes", "_scale")]
        assert s.dtype == torch.float32 and s.shape == ()


def test_act_quant_matches_c1_formula():
    torch.manual_seed(0)
    x = torch.randn(3, 5, 64) * 3
    g = x.abs().amax(-1, keepdim=True)
    ref = torch.round(torch.clamp(x * 127 / g, -128, 127)) * g / 127
    torch.testing.assert_close(act_quant_int8(x), ref, rtol=0, atol=1e-6)
    q = torch.round(act_quant_int8(x) * 127 / g)  # dequantized values sit on the int8 grid
    assert q.abs().max() <= 127


# --------------------------------------------------------------------------- packing


def test_pack_unpack_roundtrip_exact():
    torch.manual_seed(0)
    w = torch.randn(128, 96)
    codes, _ = ternary_codes_and_scale(w)
    codes = codes.to(torch.int8)
    packed = pack_ternary(codes)
    assert packed.dtype == torch.uint8 and packed.numel() == codes.numel() // 4
    assert torch.equal(unpack_ternary(packed, codes.shape), codes)
    # every 4-code combination
    allc = torch.tensor(np.array(np.meshgrid(*[[-1, 0, 1]] * 4)).reshape(4, -1).T.copy(), dtype=torch.int8)
    assert torch.equal(unpack_ternary(pack_ternary(allc), allc.shape), allc)


def test_gguf_tq2_0_roundtrip_recovers_codes():
    """llama.cpp's TQ2_0 (block absmax d in fp16) recovers our codes exactly from scale*codes."""
    gguf_quants = pytest.importorskip("gguf.quants")
    from gguf import GGMLQuantizationType

    torch.manual_seed(0)
    w = torch.randn(64, 512) * 0.02
    codes, scale = ternary_codes_and_scale(w)
    deq = (codes * scale).numpy().astype(np.float32)
    q = gguf_quants.quantize(deq, GGMLQuantizationType.TQ2_0)
    back = gguf_quants.dequantize(q, GGMLQuantizationType.TQ2_0)
    d16 = np.float32(np.float16(scale.item()))
    assert np.array_equal(back, codes.numpy() * d16)
    assert np.array_equal(np.round(back / d16), codes.numpy())


# --------------------------------------------------------------------------- surgery / SubLN


def test_surgery_layout_and_subln_init():
    m = tiny_student()
    cfg = m.config
    names = {n for n, _ in bitlinears(m)}
    assert len(names) == cfg.num_hidden_layers * 7
    for i, layer in enumerate(m.model.layers):
        for k in ("q_proj", "k_proj", "v_proj"):
            assert getattr(layer.self_attn, k).bias is not None
        assert layer.self_attn.o_proj.bias is None
        for norm, size in ((layer.self_attn.sub_norm, cfg.hidden_size), (layer.mlp.sub_norm, cfg.intermediate_size)):
            assert norm.weight.shape == (size,) and torch.equal(norm.weight, torch.ones(size))
            assert norm.weight.dtype == torch.float32 and norm.variance_epsilon == cfg.rms_norm_eps
        assert layer.self_attn.o_proj.pre_norm is layer.self_attn.sub_norm
        assert layer.mlp.down_proj.pre_norm is layer.mlp.sub_norm
        assert all(p.dtype == torch.float32 for p in (layer.mlp.up_proj.weight, layer.self_attn.q_proj.weight))
    sd = m.state_dict()
    assert "model.layers.0.self_attn.sub_norm.weight" in sd and "model.layers.0.mlp.sub_norm.weight" in sd
    assert m.lm_head.weight is m.model.embed_tokens.weight


def test_surgery_forward_backward_finite():
    m = tiny_student()
    x = ids()
    out = m(x, labels=x)
    assert torch.isfinite(out.logits).all() and torch.isfinite(out.loss)
    out.loss.backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
    assert m.model.layers[0].mlp.up_proj.weight.grad.abs().sum() > 0  # STE passes gradient to latents
    assert m.model.layers[0].mlp.sub_norm.weight.grad.abs().sum() > 0


def test_subln_is_applied():
    """Changing a SubLN weight must change the output (it is wired in, not just registered)."""
    m = tiny_student().eval()
    x = ids()
    with torch.no_grad():
        a = m(x).logits
        m.model.layers[1].mlp.sub_norm.weight.mul_(2.0)
        b = m(x).logits
    assert not torch.allclose(a, b)


def test_ste_gradient_matches_dense_on_quantized_values():
    torch.manual_seed(0)
    lin = BitLinear(32, 16, bias=True)
    torch.nn.init.normal_(lin.weight, std=0.05)
    x = torch.randn(4, 32, requires_grad=True)
    y = lin(x)
    gy = torch.randn_like(y)
    y.backward(gy)
    codes, scale = ternary_codes_and_scale(lin.weight)
    xq = act_quant_int8(x.detach())
    torch.testing.assert_close(y, xq @ (codes * scale).T + lin.bias)
    torch.testing.assert_close(lin.weight.grad, gy.T @ xq)  # STE: dL/dW_latent = dL/dW_q
    torch.testing.assert_close(x.grad, gy @ (codes * scale))  # STE: dL/dx = dL/dx_q


# --------------------------------------------------------------------------- export / load parity


def test_export_load_logits_equal(tmp_path):
    """Tolerance: exact (torch.equal). Both paths compute W = codes.float()*scale in fp32 with the same
    activation quantizer and the same HF graph on CPU, so there is no reason for any rounding difference."""
    m = tiny_student().eval()
    export_ternary_v1(m, tmp_path)
    loaded = load_ternary_v1(tmp_path)
    x = ids(3, 40)
    with torch.no_grad():
        a = m(x).logits
        b = loaded(x).logits
    assert a.dtype == b.dtype == torch.float32 and a.shape == (3, 40, VOCAB)
    assert torch.equal(a, b)
    # export of the loaded model reproduces the same tensors
    export_ternary_v1(loaded, tmp_path / "again")
    s1, s2 = load_file(str(tmp_path / "model.safetensors")), load_file(str(tmp_path / "again" / "model.safetensors"))
    assert s1.keys() == s2.keys() and all(torch.equal(s1[k], s2[k]) for k in s1)


def test_export_tensor_names_follow_c1(tmp_path):
    m = tiny_student()
    export_ternary_v1(m, tmp_path)
    keys = set(load_file(str(tmp_path / "model.safetensors")))
    assert "lm_head.weight" not in keys and "model.embed_tokens.weight" in keys
    for i in range(2):
        p = f"model.layers.{i}."
        for k in ("q", "k", "v"):
            assert {p + f"self_attn.{k}_proj.{s}" for s in ("weight_codes", "weight_scale", "bias")} <= keys
        assert p + "self_attn.o_proj.bias" not in keys
        assert {p + "self_attn.sub_norm.weight", p + "mlp.sub_norm.weight", p + "input_layernorm.weight"} <= keys
        assert not any(k.startswith(p) and k.endswith(".weight") and "_proj." in k for k in keys)
    import json

    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["tercel"]["format"] == "ternary-v1" and cfg["tie_word_embeddings"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_export_load_logits_equal_cuda_autocast(tmp_path):
    m = tiny_student().cuda().eval()
    export_ternary_v1(m, tmp_path)
    loaded = load_ternary_v1(tmp_path, device="cuda")
    x = ids(2, 64).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        a = m(x).logits
        b = loaded(x).logits
    assert torch.equal(a, b)


def test_export_rejects_bf16_latents(tmp_path):
    m = tiny_student()
    m.model.layers[0].mlp.up_proj.weight.data = m.model.layers[0].mlp.up_proj.weight.data.bfloat16()
    with pytest.raises(ValueError, match="float32"):
        export_ternary_v1(m, tmp_path)


# --------------------------------------------------------------------------- bf16 cast (claim C12)


def test_bf16_cast_reverts_small_updates(capsys):
    """Latents start bf16-representable (as when loaded from a bf16 checkpoint). Small directed updates flip
    some codes; ternarizing after a bf16 cast loses those flips. Prints the measured fractions."""
    m = tiny_student()
    ws = []
    for _, mod in bitlinears(m):
        mod.weight.data = mod.weight.data.bfloat16().float()
        ws.append(mod.weight.data)
    rows = [directed_update_study(ws, lr, steps) for lr in (1e-5, 1e-4) for steps in (1, 10)]
    with capsys.disabled():
        for r in rows:
            print(f"\n[bf16-cast tiny] {r}")
    for r in rows:
        assert r["flipped"] > 0
    # 1 step of 1e-5 is below half a bf16 ulp for every weight of magnitude >= 2^-9: the cast reverts all flips
    first = rows[0]
    assert first["reverted_of_flipped"] > 0.9 and first["differ"] >= 0.9 * first["flipped"]
    # direct export keeps them by construction: codes(W) is what training used
    assert all(r["differ"] > 0 for r in rows)


# --------------------------------------------------------------------------- flip rate


def test_flip_rate_tracker():
    m = tiny_student()
    tr = FlipRateTracker(m, per_module=True)
    assert tr.update()["flips"] == 0
    lin = m.model.layers[0].mlp.up_proj
    codes, scale = ternary_codes_and_scale(lin.weight)
    with torch.no_grad():  # move exactly 3 zero-coded weights to +1 without changing the scale much
        idx = (codes.view(-1) == 0).nonzero()[:3].squeeze(-1)
        lin.weight.view(-1)[idx] = scale * 1.2
    # the scale moves slightly; count the flips that actually happened
    expected = int((ternary_codes_and_scale(lin.weight)[0] != codes).count_nonzero())
    r = tr.update()
    assert r["flips"] == expected >= 3
    assert r["per_module"]["model.layers.0.mlp.up_proj"] == expected / lin.weight.numel()
    assert tr.update()["flips"] == 0


# --------------------------------------------------------------------------- losses


@pytest.mark.parametrize("with_teacher", [False, True])
def test_fused_ce_kl_matches_reference(with_teacher):
    torch.manual_seed(0)
    n, d, v = 37, 16, 101
    h = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
    w = torch.randn(v, d, dtype=torch.float64, requires_grad=True)
    ht, wt = torch.randn(n, d, dtype=torch.float64), torch.randn(v, d, dtype=torch.float64)
    y = torch.randint(0, v, (n,))
    y[::5] = -100
    kw = dict(h_t=ht, w_t=wt) if with_teacher else {}
    stats = {}
    a = fused_ce_kl(h, w, y, chunk=8, compute_dtype=torch.float64, lam=1.0, tau=5.0, stats=stats, **kw)
    ga = torch.autograd.grad(a * 3.0, (h, w))
    b = reference_ce_kl(h, w, y, lam=1.0, tau=5.0, **kw)
    gb = torch.autograd.grad(b * 3.0, (h, w))
    torch.testing.assert_close(a.double(), b.double(), rtol=1e-5, atol=1e-6)
    for x1, x2 in zip(ga, gb):
        torch.testing.assert_close(x1.double(), x2.double(), rtol=1e-4, atol=1e-6)
    assert stats["n_tokens"] == (y != -100).sum()


def test_attention_relation_loss_zero_for_identical_and_positive_otherwise():
    torch.manual_seed(0)
    heads = {"q": 4, "k": 2, "v": 2}
    s = {"q": torch.randn(2, 10, 64), "k": torch.randn(2, 10, 32), "v": torch.randn(2, 10, 32)}
    assert attention_relation_loss(s, s, heads).abs() < 1e-6
    t = {k: v + 0.5 * torch.randn_like(v) for k, v in s.items()}
    assert attention_relation_loss(s, t, heads) > 0
    assert attention_relation_loss(s, t, heads, normalize=True, temperature=0.1) > 0
    assert attention_relation_loss(s, s, heads, normalize=False).abs() < 1e-6
    assert attention_relation_loss(s, t, heads, normalize=False) > 0


def _grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_bitdistill_loss_with_and_without_checkpointing_agree():
    teacher = Qwen2ForCausalLM(tiny_config()).float().eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    s1 = tiny_student().train()
    s2 = copy.deepcopy(s1)
    enable_gradient_checkpointing(s2)
    assert s2.model.layers[0].self_attn.o_proj.pre_norm is s2.model.layers[0].self_attn.sub_norm
    cfg = DistillConfig(ad_window=16, chunk=7, ad_layer=-1)
    x = ids(2, 32)
    y = shift_labels(x)
    out = []
    for s in (s1, s2):
        loss_fn = BitDistillLoss(s, teacher, cfg)
        loss, stats = loss_fn(x, y, window_start=8)
        loss.backward()
        assert {"ce", "ld", "ad"} <= stats.keys() and torch.isfinite(loss)
        out.append((loss.detach(), _grads(s)))
    torch.testing.assert_close(out[0][0], out[1][0])
    assert out[0][1].keys() == out[1][1].keys()
    for k in out[0][1]:
        torch.testing.assert_close(out[0][1][k], out[1][1][k], rtol=1e-4, atol=1e-6, msg=k)
    # the AD term reaches q/k/v of the distilled layer
    assert out[0][1]["model.layers.1.self_attn.k_proj.weight"].abs().sum() > 0
