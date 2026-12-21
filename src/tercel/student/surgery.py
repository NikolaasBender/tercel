"""BitDistill stage-1 surgery on an HF `Qwen2ForCausalLM` (transformers 5.x module layout).

Layout touched, per decoder layer `model.model.layers[i]`:
  self_attn.{q,k,v,o}_proj  nn.Linear  -> BitLinear (q/k/v keep their biases)
  mlp.{gate,up,down}_proj   nn.Linear  -> BitLinear
  self_attn.sub_norm        new Qwen2RMSNorm(num_heads*head_dim), weight=1, eps=rms_norm_eps; applied before o_proj
  mlp.sub_norm              new Qwen2RMSNorm(intermediate_size),  weight=1, eps=rms_norm_eps; applied before down_proj
Untouched (full precision): embed_tokens (tied lm_head), input_layernorm, post_attention_layernorm, model.norm.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import nn
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM, Qwen2RMSNorm

from .bitlinear import BitLinear, FrozenBitLinear

ATTN_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJ = ("gate_proj", "up_proj", "down_proj")


def _layers(model: nn.Module) -> nn.ModuleList:
    inner = model.model if hasattr(model, "model") else model
    return inner.layers


def add_subln(model: Qwen2ForCausalLM) -> None:
    """Register SubLN norms (weight 1, fp32) and attach them as pre-norms of o_proj and down_proj.

    The linears must already be BitLinear/FrozenBitLinear.
    """
    cfg = model.config
    eps = cfg.rms_norm_eps
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    for layer in _layers(model):
        dev = layer.self_attn.o_proj.weight_codes.device if isinstance(layer.self_attn.o_proj, FrozenBitLinear) \
            else layer.self_attn.o_proj.weight.device
        attn_norm = Qwen2RMSNorm(cfg.num_attention_heads * head_dim, eps=eps).to(device=dev, dtype=torch.float32)
        mlp_norm = Qwen2RMSNorm(cfg.intermediate_size, eps=eps).to(device=dev, dtype=torch.float32)
        layer.self_attn.sub_norm = attn_norm
        layer.mlp.sub_norm = mlp_norm
        layer.self_attn.o_proj.set_pre_norm(attn_norm)
        layer.mlp.down_proj.set_pre_norm(mlp_norm)


def surgery(model: Qwen2ForCausalLM) -> Qwen2ForCausalLM:
    """In place: swap the 7 linears of every layer for BitLinear (fp32 latents) and insert SubLN. Returns model.

    Dtypes of untouched parameters are left as loaded; for training load the model in fp32
    (`torch_dtype=torch.float32`) and run under bf16 autocast.
    """
    if getattr(model.config, "tercel", None):
        raise ValueError("model already has tercel surgery applied")
    for layer in _layers(model):
        for name in ATTN_PROJ:
            setattr(layer.self_attn, name, BitLinear.from_linear(getattr(layer.self_attn, name)))
        for name in MLP_PROJ:
            setattr(layer.mlp, name, BitLinear.from_linear(getattr(layer.mlp, name)))
    add_subln(model)
    model.config.tercel = tercel_config()
    return model


def tercel_config() -> dict:
    return {
        "format": "ternary-v1",
        "subln": True,
        "weight_quant": "absmean-ternary-per-tensor",
        "act_quant": "absmax-int8-per-token",
    }


def bitlinears(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """(qualified name, module) for every BitLinear / FrozenBitLinear, in model order."""
    for name, mod in model.named_modules():
        if isinstance(mod, (BitLinear, FrozenBitLinear)):
            yield name, mod


def enable_gradient_checkpointing(model: Qwen2ForCausalLM, every_n_layers: int = 1) -> None:
    """Non-reentrant activation checkpointing of decoder layers (HF GradientCheckpointingLayer).

    `every_n_layers=k` checkpoints every k-th layer only (transformers >= 5 `activation_checkpointing_enable`).
    """
    model.activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False}, every_n_layers=every_n_layers
    )
    model.config.use_cache = False
