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


@torch.no_grad()
def measure_subln_input_rms(model: Qwen2ForCausalLM, inputs) -> tuple[list[float], list[float]]:
    """Mean per-token RMS of the tensors SubLN will normalise, per layer, in an FP model *before* surgery: the input
    of `self_attn.o_proj` (concatenated heads) and of `mlp.down_proj` (act(gate)·up).

    `inputs`: iterable of (input_ids [B,T], position_ids [B,T], mask [B,T] bool); only masked tokens count. The forward
    is the trainer's (attention_mask=None, use_cache=False, so the per-example reset applies). Returns (attn, mlp)
    lists of floats, one per layer; `set_subln_scales` turns them into the SubLN weights (ternary-convergence.md M3)."""
    layers = _layers(model)
    sums = {k: [0.0] * len(layers) for k in ("attn", "mlp")}
    state: dict = {"mask": None, "n": 0}

    def hook(kind: str, i: int):
        def fn(mod, args):
            x = args[0].float()
            rms = x.pow(2).mean(-1).sqrt()  # [B, T]
            sums[kind][i] += float(rms[state["mask"]].double().sum())

        return fn

    handles = []
    for i, layer in enumerate(layers):
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(hook("attn", i)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook("mlp", i)))
    try:
        for ids, pos, mask in inputs:
            dev = next(model.parameters()).device
            state["mask"] = mask.to(dev)
            state["n"] += int(mask.sum())
            model.model(input_ids=ids.to(dev), position_ids=pos.to(dev), attention_mask=None, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    n = max(1, state["n"])
    return [s / n for s in sums["attn"]], [s / n for s in sums["mlp"]]


@torch.no_grad()
def set_subln_scales(model: Qwen2ForCausalLM, attn: list[float], mlp: list[float]) -> None:
    """Set every element of layer i's `self_attn.sub_norm` / `mlp.sub_norm` weight to attn[i] / mlp[i], so each SubLN
    restores the mean RMS its input had in the FP model (instead of rescaling it to 1)."""
    for i, layer in enumerate(_layers(model)):
        layer.self_attn.sub_norm.weight.fill_(attn[i])
        layer.mlp.sub_norm.weight.fill_(mlp[i])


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
