"""Direct ternary export (format `ternary-v1`, contract C1) and the matching fake-quant loader.

Export computes codes and scales from the fp32 latent weights with the same function the training forward
uses (`ternary_codes_and_scale`), so the exported codes are exactly the codes the student trained with.
There is no bf16 cast anywhere on this path (paper claim C12).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM, Qwen2RotaryEmbedding

from .bitlinear import BitLinear, FrozenBitLinear
from .surgery import ATTN_PROJ, MLP_PROJ, add_subln, bitlinears, tercel_config

FORMAT = "ternary-v1"
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "generation_config.json",
)


def ternary_state_dict(model: Qwen2ForCausalLM) -> dict[str, torch.Tensor]:
    """The C1 tensor dict of a surgery'd model (BitLinear or FrozenBitLinear linears), on CPU."""
    out: dict[str, torch.Tensor] = {}
    ternary_prefixes = set()
    for name, mod in bitlinears(model):
        ternary_prefixes.add(name)
        if isinstance(mod, BitLinear):
            if mod.weight.dtype != torch.float32:
                raise ValueError(f"{name}: latent weight is {mod.weight.dtype}, expected float32 (no bf16 latents)")
            codes, scale = mod.codes_and_scale()
        else:
            codes, scale = mod.weight_codes, mod.weight_scale
        out[f"{name}.weight_codes"] = codes.to(torch.int8).cpu().contiguous()
        out[f"{name}.weight_scale"] = scale.to(torch.float32).reshape(()).cpu().contiguous()
        if mod.bias is not None:
            out[f"{name}.bias"] = mod.bias.detach().cpu().contiguous()
    for name, t in model.state_dict().items():
        if name == "lm_head.weight":  # tied to model.embed_tokens.weight
            continue
        prefix, _, leaf = name.rpartition(".")
        if prefix in ternary_prefixes:
            continue  # latent weight / codes / scale / bias already handled
        out[name] = t.detach().cpu().contiguous()
    return out


def canonicalize_safetensors_header(path: str | Path) -> None:
    """Sort the `__metadata__` keys of a safetensors header in place. safetensors serializes the metadata dict
    in hash-map order, which varies between calls, so two exports of the same model differed only there
    (worklog 2026-12-22-Student2). Tensor entries and data are untouched; the header length is unchanged."""
    with open(path, "r+b") as f:
        n = int.from_bytes(f.read(8), "little")
        raw = f.read(n)
        header = json.loads(raw)
        if "__metadata__" in header:
            header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
        new = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
        if len(new) != len(raw.rstrip(b" ")):
            raise RuntimeError(f"{path}: unexpected safetensors header layout")
        f.seek(8)
        f.write(new + b" " * (n - len(new)))


def export_ternary_v1(model: Qwen2ForCausalLM, out_dir: str | Path, tokenizer_dir: str | Path | None = None) -> Path:
    """Write `config.json` + `model.safetensors` (C1). Optionally copy tokenizer files from `tokenizer_dir`
    so the directory is self-contained for llama.cpp's converter."""
    if not model.config.tie_word_embeddings:
        raise ValueError("ternary-v1 assumes tied embeddings")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = ternary_state_dict(model)
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt", "tercel_format": FORMAT})
    canonicalize_safetensors_header(out / "model.safetensors")
    cfg = model.config.to_dict()
    cfg["tercel"] = tercel_config()
    cfg["architectures"] = ["Qwen2ForCausalLM"]
    (out / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    if tokenizer_dir is not None:
        for f in TOKENIZER_FILES:
            src = Path(tokenizer_dir) / f
            if src.exists():
                shutil.copy2(src, out / f)
    return out


def load_ternary_v1(path: str | Path, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> Qwen2ForCausalLM:
    """Build the fake-quant model from stored codes and scales.

    Returns an HF `Qwen2ForCausalLM` in eval mode whose linears are `FrozenBitLinear` (weight = scale*codes,
    computed in fp32) and whose SubLN norms are loaded from the file. Unquantized tensors (embedding, norms,
    biases, SubLN) are cast to `dtype`. Activation quantization always runs in fp32 and returns the input dtype.
    `model(input_ids).logits` is [B, T, vocab] in `dtype`.
    """
    path = Path(path)
    cfg_dict = json.loads((path / "config.json").read_text())
    if cfg_dict.get("tercel", {}).get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} export")
    config = Qwen2Config.from_dict(cfg_dict)
    sd = load_file(str(path / "model.safetensors"), device=str(device))

    with torch.device("meta"):
        model = Qwen2ForCausalLM(config)
    for i, layer in enumerate(model.model.layers):
        for parent, names in ((layer.self_attn, ATTN_PROJ), (layer.mlp, MLP_PROJ)):
            sub = "self_attn" if parent is layer.self_attn else "mlp"
            for n in names:
                key = f"model.layers.{i}.{sub}.{n}"
                bias = sd.get(f"{key}.bias")
                setattr(parent, n, FrozenBitLinear(
                    sd[f"{key}.weight_codes"],
                    sd[f"{key}.weight_scale"],
                    None if bias is None else bias.to(dtype),
                ))
    add_subln(model)  # creates real fp32 norms; their weights are overwritten below
    sd = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if m != "lm_head.weight"]
    if missing or unexpected:
        raise ValueError(f"{path}: missing={missing} unexpected={unexpected}")
    model.lm_head.weight = model.model.embed_tokens.weight
    model.model.rotary_emb = Qwen2RotaryEmbedding(config).to(device)
    # Re-point pre-norm references at the loaded norm modules (load_state_dict(assign=True) swaps Parameters,
    # not modules, so the references stay valid; this is a cheap guard).
    for layer in model.model.layers:
        layer.self_attn.o_proj.set_pre_norm(layer.self_attn.sub_norm)
        layer.mlp.down_proj.set_pre_norm(layer.mlp.sub_norm)
    leftover = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if leftover:
        raise RuntimeError(f"tensors left on meta device: {leftover}")
    model.config.tercel = cfg_dict["tercel"]
    return model.to(device).eval()


def build_student_from_pretrained(name_or_path: str, device: str | torch.device = "cpu") -> Qwen2ForCausalLM:
    """Stock HF checkpoint -> fp32 model -> surgery. The untrained ("dummy") student."""
    from .surgery import surgery

    model = Qwen2ForCausalLM.from_pretrained(name_or_path, dtype=torch.float32)
    return surgery(model).to(device)


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Export the untrained student (surgery on a stock checkpoint) as ternary-v1.")
    ap.add_argument("--base", default="Qwen/Qwen2.5-Coder-0.5B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from huggingface_hub import snapshot_download

    base_dir = snapshot_download(a.base)
    model = build_student_from_pretrained(base_dir)
    export_ternary_v1(model, a.out, tokenizer_dir=base_dir)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
