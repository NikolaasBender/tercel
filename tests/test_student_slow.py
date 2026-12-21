"""Slow test on the real Qwen2.5-Coder-0.5B (CPU, ~1 min). Skipped if the checkpoint is not in the local HF cache."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import load_file

from tercel.student import bitlinears, build_student_from_pretrained, export_ternary_v1, load_ternary_v1

MODEL = "Qwen/Qwen2.5-Coder-0.5B"


def _local_snapshot() -> str:
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(MODEL, local_files_only=True)
    except Exception:
        pytest.skip(f"{MODEL} not in the local HF cache")


@pytest.mark.slow
def test_real_05b_surgery_export_load_parity(tmp_path):
    base = _local_snapshot()
    student = build_student_from_pretrained(base).eval()
    cfg = student.config
    assert cfg.num_hidden_layers == 24 and cfg.hidden_size == 896 and cfg.intermediate_size == 4864
    mods = list(bitlinears(student))
    assert len(mods) == 24 * 7
    n_ternary = sum(m.weight.numel() for _, m in mods)
    assert 355e6 < n_ternary < 362e6  # plan: ~358M ternarized linear parameters

    export_ternary_v1(student, tmp_path, tokenizer_dir=base)
    sd = load_file(str(tmp_path / "model.safetensors"))
    for k, v in sd.items():
        if k.endswith(".weight_codes"):
            assert v.dtype == torch.int8 and set(v.unique().tolist()) <= {-1, 0, 1}, k
    assert sd["model.layers.0.self_attn.sub_norm.weight"].shape == (896,)
    assert sd["model.layers.23.mlp.sub_norm.weight"].shape == (4864,)

    loaded = load_ternary_v1(tmp_path)
    x = torch.randint(0, cfg.vocab_size, (1, 48), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a = student(x).logits
        b = loaded(x).logits
    assert torch.isfinite(a).all()
    assert torch.equal(a, b)  # exact; same fp32 ops on CPU (see test_export_load_logits_equal)
