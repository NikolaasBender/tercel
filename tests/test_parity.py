"""E04 parity tooling: metrics, and the fork's ternary-v1 → GGUF converter on a tiny synthetic export.

The converter test needs the fork worktree (third_party/llama.cpp-tercel) and the Qwen2.5-Coder tokenizer
files (from checkpoints/dummy-student-v1 or the HF cache); it is skipped when either is missing.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tercel.parity import position_metrics, summarize

ROOT = Path(__file__).resolve().parents[1]
FORK = ROOT / "third_party/llama.cpp-tercel"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def test_identical_logits_agree_with_zero_kl():
    x = torch.randn(7, 50, dtype=torch.float32)
    m = position_metrics(x, x.clone())
    assert m["agree"].all()
    assert torch.allclose(m["kl"], torch.zeros(7, dtype=torch.float64), atol=1e-12)


def test_kl_matches_closed_form():
    ref = torch.tensor([[0.0, 0.0]])  # p = (1/2, 1/2)
    test = torch.tensor([[np.log(3.0), 0.0]])  # q = (3/4, 1/4)
    m = position_metrics(ref, test)
    want = 0.5 * np.log(0.5 / 0.75) + 0.5 * np.log(0.5 / 0.25)
    assert m["kl"].item() == pytest.approx(want, rel=1e-12)
    assert m["margin"].item() == 0.0


def test_chunking_does_not_change_results():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(33, 64, generator=g), torch.randn(33, 64, generator=g)
    m1, m2 = position_metrics(a, b, chunk=4), position_metrics(a, b, chunk=1000)
    for k in m1:
        assert torch.equal(m1[k], m2[k])


def test_summary_thresholds_and_tie_counts():
    kl = np.array([0.0, 0.02, 0.0, 0.0])
    agree = np.array([True, False, True, True])
    margin = np.array([1.0, 0.005, 2.0, 3.0])
    s = summarize(kl, agree, margin, agree.copy(), np.ones(4), thresholds={"top1_agreement_min": 0.99, "mean_kl_max": 0.01})
    assert s["top1_agreement"] == 0.75 and s["mean_kl"] == pytest.approx(0.005)
    assert s["pass_kl"] and not s["pass_top1"] and not s["pass"]
    assert s["n_disagree_with_margin_lt_0.01"] == 1 and s["top1_agreement_margin_ge_0.01"] == 1.0


def _tokenizer_dir() -> Path | None:
    for d in [ROOT / "checkpoints/dummy-student-v1",
              *sorted(Path.home().glob(".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B/snapshots/*"))]:
        if all((d / f).exists() for f in TOKENIZER_FILES):
            return d
    return None


def _tiny_export(tmp: Path, tok_dir: Path, hidden: int, inter: int) -> dict[str, torch.Tensor]:
    """A 2-layer ternary-v1 export with random codes/scales, Qwen2.5-Coder vocab."""
    from safetensors.torch import save_file

    cfg = json.loads((tok_dir / "config.json").read_text()) if (tok_dir / "config.json").exists() else {}
    cfg.update({
        "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "hidden_size": hidden, "intermediate_size": inter,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 151936,
        "tie_word_embeddings": True, "rms_norm_eps": 1e-6, "max_position_embeddings": 1024, "layer_types": ["full_attention"] * 2,
        "tercel": {"format": "ternary-v1", "subln": True, "weight_quant": "absmean-ternary-per-tensor", "act_quant": "absmax-int8-per-token"},
    })
    (tmp / "config.json").write_text(json.dumps(cfg))
    for f in TOKENIZER_FILES:
        shutil.copy(tok_dir / f, tmp / f)
    g = torch.Generator().manual_seed(1)
    kv = hidden // 2
    t: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(151936, hidden, generator=g),
        "model.norm.weight": torch.rand(hidden, generator=g) + 0.5,
    }
    shapes = {"self_attn.q_proj": (hidden, hidden), "self_attn.k_proj": (kv, hidden), "self_attn.v_proj": (kv, hidden),
              "self_attn.o_proj": (hidden, hidden), "mlp.gate_proj": (inter, hidden), "mlp.up_proj": (inter, hidden),
              "mlp.down_proj": (hidden, inter)}
    for i in range(2):
        p = f"model.layers.{i}"
        t[f"{p}.input_layernorm.weight"] = torch.rand(hidden, generator=g) + 0.5
        t[f"{p}.post_attention_layernorm.weight"] = torch.rand(hidden, generator=g) + 0.5
        t[f"{p}.self_attn.sub_norm.weight"] = torch.rand(hidden, generator=g) + 0.5
        t[f"{p}.mlp.sub_norm.weight"] = torch.rand(inter, generator=g) + 0.5
        for n in ("q_proj", "k_proj", "v_proj"):
            t[f"{p}.self_attn.{n}.bias"] = torch.randn(shapes[f"self_attn.{n}"][0], generator=g)
        for n, shape in shapes.items():
            t[f"{p}.{n}.weight_codes"] = torch.randint(-1, 2, shape, generator=g, dtype=torch.int8)
            t[f"{p}.{n}.weight_scale"] = (torch.rand((), generator=g) * 0.05 + 1e-3).float()
    save_file(t, str(tmp / "model.safetensors"))
    return t


@pytest.mark.parametrize("outtype,want", [
    ("tq2_0", {256: "TQ2_0", 64: "Q2_0"}),
    ("tq1_0", {256: "TQ1_0", 128: "PTQ1_0"}),
])
def test_ternary_v1_converter_is_exact(tmp_path, outtype, want):
    tok_dir = _tokenizer_dir()
    if not (FORK / "convert_hf_to_gguf.py").exists() or tok_dir is None:
        pytest.skip("needs the llama.cpp fork worktree and the Qwen2.5-Coder tokenizer")
    # hidden 128 (not a multiple of 256: exercises the smaller-block type), intermediate 512 (multiple of 256)
    (tmp_path / "export").mkdir()
    src = _tiny_export(tmp_path / "export", tok_dir, hidden=128, inter=512)
    out = tmp_path / "tiny.gguf"
    subprocess.run([sys.executable, str(FORK / "convert_hf_to_gguf.py"), str(tmp_path / "export"), "--outtype", outtype,
                    "--outfile", str(out)], check=True, capture_output=True)

    # read it with the fork's gguf-py (the PyPI `gguf` in the venv predates Q2_0/PTQ1_0), then restore
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "gguf" or k.startswith("gguf.")}
    sys.path.insert(0, str(FORK / "gguf-py"))
    try:
        import gguf

        reader = gguf.GGUFReader(out)
        tensors = {t.name: t for t in reader.tensors}
        names = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
                 "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
        for i in range(2):
            for gname, hname in names.items():
                t = tensors[f"blk.{i}.{gname}.weight"]
                codes = src[f"model.layers.{i}.{hname}.weight_codes"].numpy()
                n_in = codes.shape[1]
                assert t.tensor_type.name == (want[256] if n_in % 256 == 0 else want[min(k for k in want if n_in % k == 0)])
                deq = gguf.quants.dequantize(t.data, t.tensor_type).reshape(codes.shape)
                assert np.array_equal(deq, codes.astype(np.float32)), f"blk.{i}.{gname}: codes changed"
                scale = np.asarray(tensors[f"blk.{i}.{gname}.scale"].data, dtype=np.float32)
                assert scale.size == 1 and scale[0] == src[f"model.layers.{i}.{hname}.weight_scale"].item()
            for sub, dim in (("attn_sub_norm", 128), ("ffn_sub_norm", 512)):
                t = tensors[f"blk.{i}.{sub}.weight"]
                assert t.tensor_type.name == "F32" and t.data.size == dim
            assert tensors[f"blk.{i}.attn_q.bias"].tensor_type.name == "F32"
        assert tensors["token_embd.weight"].tensor_type.name == "Q8_0"
        assert "output.weight" not in tensors
        field = reader.fields["qwen2.activation_int8_per_token"]
        assert bool(field.parts[field.data[0]][0])
    finally:
        sys.path.remove(str(FORK / "gguf-py"))
        for k in [k for k in sys.modules if k == "gguf" or k.startswith("gguf.")]:
            del sys.modules[k]
        sys.modules.update(saved)
