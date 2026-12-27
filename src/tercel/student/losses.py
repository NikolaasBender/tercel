"""Distillation losses: fused chunked CE + logit KL over the tied LM head, and MiniLM-style attention relations.

Exact formulas are in `docs/student.md`. Summary, with N = number of predicted positions (labels != -100):

    L_CE = (1/N) sum_t  -log softmax(z_s,t)[y_t]
    L_LD = (1/N) sum_t  KL( softmax(z_t,t / tau) || softmax(z_s,t / tau) )        (no tau^2 factor, as in BitDistill Eq. 8)
    L_AD = sum_{X in Q,K,V} (1/(B*A_r*W)) sum_{b,a,i} KL( R^T_{X,b,a,i,:} || R^S_{X,b,a,i,:} ),
           R_X = softmax(cos(A_X, A_X) / T) over a W-token window (BitDistill Algorithm 1, default, T = 1), or
           R_X = softmax(A_X A_X^T / sqrt(d_r)) (BitDistill Eq. 12 / MiniLMv2); A_X split into A_r heads of size d_r
    L    = L_CE + lambda * L_LD + gamma * L_AD
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

IGNORE = -100


# --------------------------------------------------------------------------- fused chunked CE + KL


class _FusedLMHeadCEKL(torch.autograd.Function):
    """Computes CE (+ lambda*KL to a teacher) through the LM head chunk by chunk, never holding [N, V] logits.

    Gradients w.r.t. the student hidden states and LM-head weight are computed during forward (one chunk of
    logits alive at a time) and stored; backward only scales them by grad_output.
    """

    @staticmethod
    def forward(ctx, h_s, w_s, h_t, w_t, labels, lam, tau, chunk, compute_dtype, stats):
        n_valid = (labels != IGNORE).sum()
        denom = n_valid.clamp(min=1).to(torch.float32)
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_h = torch.zeros_like(h_s) if need_h else None
        grad_w = torch.zeros(w_s.shape, dtype=torch.float32, device=w_s.device) if need_w else None
        ws = w_s.detach().to(compute_dtype)
        wt = None if w_t is None else w_t.detach().to(compute_dtype)
        ce_sum = torch.zeros((), dtype=torch.float32, device=h_s.device)
        kl_sum = torch.zeros((), dtype=torch.float32, device=h_s.device)
        n = h_s.shape[0]
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            hs_c = h_s[a:b].detach().to(compute_dtype)
            y = labels[a:b]
            valid = y != IGNORE
            vf = valid.to(torch.float32).unsqueeze(-1)
            y_safe = torch.where(valid, y, torch.zeros_like(y))

            zs = (hs_c @ ws.T).float()  # [C, V]
            lse = torch.logsumexp(zs, dim=-1)
            tgt = zs.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)
            ce_sum += ((lse - tgt) * valid).sum()
            # dCE/dz = softmax(z) - onehot(y), masked, / N
            g = torch.exp(zs - lse.unsqueeze(-1))
            g.scatter_add_(-1, y_safe.unsqueeze(-1), -torch.ones_like(tgt).unsqueeze(-1))

            if wt is not None:
                ht_c = h_t[a:b].to(compute_dtype)
                zt = (ht_c @ wt.T).float()
                log_pt = torch.log_softmax(zt.div_(tau), dim=-1)
                del zt
                log_qs = torch.log_softmax(zs.div_(tau), dim=-1)
                pt = log_pt.exp()
                kl_sum += ((pt * (log_pt - log_qs)).sum(-1) * valid).sum()
                del log_pt
                # dKL/dz_s = (softmax(z_s/tau) - softmax(z_t/tau)) / tau
                g.add_(log_qs.exp_().sub_(pt), alpha=lam / tau)
                del pt, log_qs
            del zs
            g.mul_(vf).div_(denom)
            gc = g.to(compute_dtype)
            del g
            if need_h:
                grad_h[a:b] = (gc @ ws).to(h_s.dtype)
            if need_w:
                grad_w += (gc.T @ hs_c).float()
            del gc

        ce = ce_sum / denom
        kl = kl_sum / denom
        ctx.save_for_backward(grad_h if need_h else torch.empty(0), grad_w if need_w else torch.empty(0))
        ctx.need = (need_h, need_w)
        ctx.w_dtype = w_s.dtype
        if stats is not None:
            stats["ce"] = ce.detach()
            stats["ld"] = kl.detach()
            stats["n_tokens"] = n_valid.detach()
        return ce + lam * kl

    @staticmethod
    def backward(ctx, go):
        grad_h, grad_w = ctx.saved_tensors
        need_h, need_w = ctx.need
        gh = grad_h * go.to(grad_h.dtype) if need_h else None
        gw = (grad_w * go).to(ctx.w_dtype) if need_w else None
        return gh, gw, None, None, None, None, None, None, None, None


def fused_ce_kl(
    h_s: torch.Tensor,
    w_s: torch.Tensor,
    labels: torch.Tensor,
    h_t: torch.Tensor | None = None,
    w_t: torch.Tensor | None = None,
    lam: float = 1.0,
    tau: float = 5.0,
    chunk: int = 512,
    compute_dtype: torch.dtype = torch.bfloat16,
    stats: dict | None = None,
) -> torch.Tensor:
    """L_CE + lam * L_LD on flattened positions. h_s [N,d], w_s [V,d], labels [N] (IGNORE = -100).

    Without a teacher (h_t is None) this is chunked CE only. LM-head matmuls run in `compute_dtype`;
    softmax/log-softmax/KL in fp32. `stats` (if given) receives detached "ce", "ld", "n_tokens".
    """
    if h_t is None:
        lam = 0.0
    return _FusedLMHeadCEKL.apply(h_s, w_s, h_t, w_t, labels, float(lam), float(tau), int(chunk), compute_dtype, stats)


def reference_ce_kl(h_s, w_s, labels, h_t=None, w_t=None, lam=1.0, tau=5.0) -> torch.Tensor:
    """Unfused reference (materializes full logits) used by the tests."""
    zs = (h_s @ w_s.T).float()
    valid = labels != IGNORE
    ce = F.cross_entropy(zs, labels, ignore_index=IGNORE, reduction="sum") / valid.sum().clamp(min=1)
    if h_t is None:
        return ce
    zt = (h_t @ w_t.T).float()
    log_pt = torch.log_softmax(zt / tau, -1)
    log_qs = torch.log_softmax(zs / tau, -1)
    kl = ((log_pt.exp() * (log_pt - log_qs)).sum(-1) * valid).sum() / valid.sum().clamp(min=1)
    return ce + lam * kl


LD_KINDS = ("fkl", "rkl", "skl", "srkl")


def _divergence(log_pt: torch.Tensor, log_qs: torch.Tensor, kind: str, skew: float):
    """(D [C], G [C,V]) for p = teacher, q = student at temperature tau (log-probabilities given), with
    G = tau·dD/dz_s (the caller divides by tau). DistiLLM (Ko et al. 2024) skew divergences with a = skew:
        rkl:  KL(q || p),                 G = q·(s − D),           s = log q − log p
        skl:  KL(p || a·p + (1−a)·q),     G = (1−a)·(q·Σr − r),    r = p·q / m
        srkl: KL(q || a·q + (1−a)·p),     G = q·(u − Σ q·u),       u = log q − log m − a·q/m
    (fkl, KL(p || q), is handled in place by the caller.) skl at a = 0 is fkl and srkl at a = 0 is rkl."""
    q = log_qs.exp()
    if kind == "rkl":
        s = log_qs - log_pt
        d = (q * s).sum(-1)
        return d, q.mul_(s.sub_(d.unsqueeze(-1)))
    if kind == "skl":
        log_m = torch.logaddexp(log_pt + math.log(skew), log_qs + math.log1p(-skew)) if skew > 0 else log_qs
        d = (log_pt.exp() * (log_pt - log_m)).sum(-1)
        r = (log_pt + log_qs - log_m).exp_()
        return d, q.mul_(r.sum(-1, keepdim=True)).sub_(r).mul_(1 - skew)
    if kind == "srkl":
        log_m = torch.logaddexp(log_qs + math.log(skew), log_pt + math.log1p(-skew)) if skew > 0 else log_pt
        u = log_qs - log_m
        d = (q * u).sum(-1)
        if skew > 0:
            u.sub_((log_qs - log_m).exp_().mul_(skew))
        return d, q.mul_(u.sub_((q * u).sum(-1, keepdim=True)))
    raise ValueError(f"unknown ld_kind {kind!r}")


class _FusedLMHeadWeightedCEKL(torch.autograd.Function):
    """Like `_FusedLMHeadCEKL`, but with a weight per position for each term: returns
    sum_t ce_w[t]·CE_t + lam·sum_t kl_w[t]·D_t (D at temperature tau: forward KL(teacher || student) by default, or
    `kind` rkl / skl / srkl, see `_divergence`). The caller puts the normalisation into the weights (e.g. 1/N_middle on
    middle positions, ctx_weight/N_context on context ones), so CE and D can cover different positions. Positions with
    ce_w = 0 may carry IGNORE labels. One chunk of logits alive at a time; gradients computed in forward and rescaled
    in backward."""

    @staticmethod
    def forward(ctx, h_s, w_s, h_t, w_t, labels, ce_w, kl_w, lam, tau, chunk, compute_dtype, stats, kind, skew):
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_h = torch.zeros_like(h_s) if need_h else None
        grad_w = torch.zeros(w_s.shape, dtype=torch.float32, device=w_s.device) if need_w else None
        ws = w_s.detach().to(compute_dtype)
        wt = None if w_t is None else w_t.detach().to(compute_dtype)
        n = h_s.shape[0]
        ce_pos = torch.zeros(n, dtype=torch.float32, device=h_s.device)
        kl_pos = torch.zeros(n, dtype=torch.float32, device=h_s.device)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            hs_c = h_s[a:b].detach().to(compute_dtype)
            y = labels[a:b]
            cw = ce_w[a:b].float()
            y_safe = torch.where(y != IGNORE, y, torch.zeros_like(y))
            zs = (hs_c @ ws.T).float()  # [C, V]
            lse = torch.logsumexp(zs, dim=-1)
            ce_pos[a:b] = torch.where(cw != 0, lse - zs.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1), 0.0)
            # dCE/dz = softmax(z) - onehot(y), times the CE weight
            g = torch.exp(zs - lse.unsqueeze(-1))
            g.scatter_add_(-1, y_safe.unsqueeze(-1), -torch.ones_like(lse).unsqueeze(-1))
            g.mul_(cw.unsqueeze(-1))
            if wt is not None:
                kw = kl_w[a:b].float()
                zt = (h_t[a:b].to(compute_dtype) @ wt.T).float()
                log_pt = torch.log_softmax(zt.div_(tau), dim=-1)
                del zt
                log_qs = torch.log_softmax(zs.div_(tau), dim=-1)
                if kind == "fkl":
                    pt = log_pt.exp()
                    kl_pos[a:b] = (pt * (log_pt - log_qs)).sum(-1)
                    del log_pt
                    # dKL/dz_s = (softmax(z_s/tau) - softmax(z_t/tau)) / tau, times lam and the KL weight
                    g.add_(log_qs.exp_().sub_(pt).mul_(kw.unsqueeze(-1)), alpha=lam / tau)
                    del pt, log_qs
                else:
                    d, gd = _divergence(log_pt, log_qs, kind, skew)
                    del log_pt, log_qs
                    kl_pos[a:b] = d
                    g.add_(gd.mul_(kw.unsqueeze(-1)), alpha=lam / tau)
                    del gd
            del zs
            gc = g.to(compute_dtype)
            del g
            if need_h:
                grad_h[a:b] = (gc @ ws).to(h_s.dtype)
            if need_w:
                grad_w += (gc.T @ hs_c).float()
            del gc
        loss = (ce_pos * ce_w.float()).sum() + lam * (kl_pos * kl_w.float()).sum()
        ctx.save_for_backward(grad_h if need_h else torch.empty(0), grad_w if need_w else torch.empty(0))
        ctx.need = (need_h, need_w)
        ctx.w_dtype = w_s.dtype
        if stats is not None:
            stats["ce_pos"], stats["kl_pos"] = ce_pos, kl_pos
        return loss

    @staticmethod
    def backward(ctx, go):
        grad_h, grad_w = ctx.saved_tensors
        need_h, need_w = ctx.need
        gh = grad_h * go.to(grad_h.dtype) if need_h else None
        gw = (grad_w * go).to(ctx.w_dtype) if need_w else None
        return gh, gw, None, None, None, None, None, None, None, None, None, None, None, None


def fused_weighted_ce_kl(
    h_s: torch.Tensor,
    w_s: torch.Tensor,
    labels: torch.Tensor,
    ce_w: torch.Tensor,
    kl_w: torch.Tensor,
    h_t: torch.Tensor | None = None,
    w_t: torch.Tensor | None = None,
    lam: float = 1.0,
    tau: float = 5.0,
    chunk: int = 512,
    compute_dtype: torch.dtype = torch.bfloat16,
    stats: dict | None = None,
    kind: str = "fkl",
    skew: float = 0.1,
) -> torch.Tensor:
    """sum ce_w·CE + lam·sum kl_w·D over positions [N] (weights [N], already normalised by the caller); D is the
    divergence `kind` (fkl, rkl, skl, srkl; skew for the last two). `stats` receives the detached per-position
    "ce_pos" (0 where ce_w = 0) and "kl_pos" (D; 0 without a teacher)."""
    if kind not in LD_KINDS:
        raise ValueError(f"unknown ld_kind {kind!r}")
    if h_t is None:
        lam = 0.0
    return _FusedLMHeadWeightedCEKL.apply(h_s, w_s, h_t, w_t, labels, ce_w, kl_w, float(lam), float(tau), int(chunk),
                                          compute_dtype, stats, kind, float(skew))


# --------------------------------------------------------------------------- attention relation distillation


def _relation_log_probs(x: torch.Tensor, heads: int, normalize: bool, temperature: float) -> torch.Tensor:
    b, t, d = x.shape
    a = x.float().view(b, t, heads, d // heads).transpose(1, 2)  # [B, A_r, W, d_r]
    if normalize:
        a = F.normalize(a, dim=-1)
        scale = 1.0 / temperature
    else:
        scale = 1.0 / math.sqrt(d // heads)
    return torch.log_softmax((a @ a.transpose(-1, -2)) * scale, dim=-1)  # [B, A_r, W, W]


def attention_relation_loss(
    s_states: dict[str, torch.Tensor],
    t_states: dict[str, torch.Tensor],
    heads: dict[str, int],
    normalize: bool = True,
    temperature: float = 1.0,
) -> torch.Tensor:
    """MiniLMv2 Q-Q / K-K / V-V relation KL, summed over Q, K, V (alpha = 1), mean over (batch, head, row).

    s_states/t_states: {"q","k","v"} -> [B, W, D_X] projection outputs over the relation window.
    heads: relation heads per tensor (A_r); D_X must be divisible. normalize=True (default) follows BitDistill's
    Algorithm 1: L2-normalized rows, relation = cosine / temperature. normalize=False is BitDistill Eq. 12 /
    MiniLMv2: softmax(A A^T / sqrt(d_r)).
    """
    total = 0.0
    for k in ("q", "k", "v"):
        log_ps = _relation_log_probs(s_states[k], heads[k], normalize, temperature)
        with torch.no_grad():
            log_pt = _relation_log_probs(t_states[k], heads[k], normalize, temperature)
            pt = log_pt.exp()
        kl = (pt * (log_pt - log_ps)).sum(-1)  # [B, A_r, W]
        total = total + kl.mean()
    return total


class QKVCapture:
    """Forward hooks that capture q/k/v projection outputs (pre-RoPE, bias included) of one decoder layer,
    restricted to a token window. Active only between `start()` and `stop()`, so gradient-checkpoint
    recomputation during backward does not capture again."""

    def __init__(self, model: nn.Module, layer_idx: int) -> None:
        layers = (model.model if hasattr(model, "model") else model).layers
        attn = layers[layer_idx].self_attn
        self.active = False
        self.window: tuple[int, int] | None = None
        self.states: dict[str, torch.Tensor] = {}
        self.handles = [
            getattr(attn, f"{k}_proj").register_forward_hook(self._hook(k)) for k in ("q", "k", "v")
        ]

    def _hook(self, key: str):
        def fn(mod, inp, out):
            if not self.active or key in self.states:
                return
            self.states[key] = out if self.window is None else out[:, self.window[0] : self.window[1]]

        return fn

    def start(self, window: tuple[int, int] | None) -> None:
        self.states = {}
        self.window = window
        self.active = True

    def stop(self) -> dict[str, torch.Tensor]:
        self.active = False
        s, self.states = self.states, {}
        return s

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


# --------------------------------------------------------------------------- full BitDistill objective


@dataclass
class DistillConfig:
    lam: float = 1.0  # logit distillation weight (BitDistill summarization setting)
    gamma: float = 1e3  # attention-relation weight
    tau: float = 5.0  # logit temperature
    ad_layer: int = -1  # decoder layer for relation distillation (-1 = last)
    ad_window: int = 1024  # relation window length in tokens
    # True: Algorithm 1 (L2-normalized rows, / ad_temperature). False: Eq. 12 (scaled dot product). The default
    # follows Algorithm 1 because the paper's gamma (1e3..1e5) only makes sense at its loss scale; see docs/student.md.
    ad_normalize: bool = True
    ad_temperature: float = 1.0  # only used with ad_normalize
    ad_split_heads: int | None = None  # None: natural heads (Q: num_attention_heads, K/V: num_key_value_heads)
    chunk: int = 512  # LM-head chunk length (positions)
    ld_kind: str = "fkl"  # LD divergence (see `_divergence`); used by the weighted head (`fused_weighted_ce_kl`)
    ld_skew: float = 0.1  # skew a for skl / srkl


def relation_heads(config, split_heads: int | None) -> dict[str, int]:
    if split_heads is not None:
        return {"q": split_heads, "k": split_heads, "v": split_heads}
    return {"q": config.num_attention_heads, "k": config.num_key_value_heads, "v": config.num_key_value_heads}


class BitDistillLoss:
    """L = CE + lam*LD + gamma*AD for a student (trainable) and teacher (frozen) Qwen2ForCausalLM pair.

    Call with input_ids [B,T] and labels [B,T] (already aligned to input positions: labels[:, t] is the
    target for position t; use -100 to ignore). The relation window is [window_start, window_start+ad_window).
    """

    def __init__(self, student: nn.Module, teacher: nn.Module | None, cfg: DistillConfig) -> None:
        self.student, self.teacher, self.cfg = student, teacher, cfg
        n_layers = student.config.num_hidden_layers
        self.layer = cfg.ad_layer % n_layers
        self.use_ad = teacher is not None and cfg.gamma > 0
        if self.use_ad:
            self.s_cap = QKVCapture(student, self.layer)
            self.t_cap = QKVCapture(teacher, self.layer)
            self.heads = relation_heads(student.config, cfg.ad_split_heads)

    def __call__(self, input_ids: torch.Tensor, labels: torch.Tensor, window_start: int = 0) -> tuple[torch.Tensor, dict]:
        cfg = self.cfg
        t = input_ids.shape[1]
        win = (window_start, min(window_start + cfg.ad_window, t))
        h_t = t_states = None
        if self.teacher is not None:
            with torch.no_grad():
                if self.use_ad:
                    self.t_cap.start(win)
                h_t = self.teacher.model(input_ids=input_ids).last_hidden_state
                if self.use_ad:
                    t_states = self.t_cap.stop()
        if self.use_ad:
            self.s_cap.start(win)
        h_s = self.student.model(input_ids=input_ids).last_hidden_state
        s_states = self.s_cap.stop() if self.use_ad else None

        stats: dict = {}
        d = h_s.shape[-1]
        main = fused_ce_kl(
            h_s.reshape(-1, d),
            self.student.lm_head.weight,
            labels.reshape(-1),
            None if h_t is None else h_t.reshape(-1, d),
            None if self.teacher is None else self.teacher.lm_head.weight,
            lam=cfg.lam,
            tau=cfg.tau,
            chunk=cfg.chunk,
            stats=stats,
        )
        loss = main
        if self.use_ad:
            ad = attention_relation_loss(s_states, t_states, self.heads, cfg.ad_normalize, cfg.ad_temperature)
            stats["ad"] = ad.detach()
            loss = loss + cfg.gamma * ad
        return loss, stats


def shift_labels(input_ids: torch.Tensor) -> torch.Tensor:
    """labels[:, t] = input_ids[:, t+1]; last position ignored."""
    labels = torch.full_like(input_ids, IGNORE)
    labels[:, :-1] = input_ids[:, 1:]
    return labels
