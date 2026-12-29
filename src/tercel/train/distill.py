"""BitDistill distillation of the ternary student from a frozen bf16 teacher (Phase 4, E07 and later; Phase 5 warm-up
with `teacher = ""`).

    uv run python -m tercel.train.distill configs/train_e07_lr1e-4.toml [--until-tokens N]

Run it in a memory-capped scope (see src/tercel/train/e07.sh). On CUDA the trainer takes /tmp/tercel-gpu.lock itself
and holds it for its whole lifetime, so never wrap it in `flock` (that would deadlock on the same lock).

Models:
  - teacher: `teacher` (a directory, e.g. checkpoints/teacher-0.5b-sft, or an HF id at `revision`), bf16, frozen;
  - student: `student_init` (default: the teacher) loaded in fp32, then `tercel.student.surgery`: BitLinear on
    q/k/v/o/gate/up/down (absmean ternary weights, per-token int8 activations, STE), SubLN before o_proj and down_proj.
Both run with the per-example attention reset of `tercel.train.data` (position_ids restart at every DOC_START,
attention_mask=None, use_cache=False, D037).

Loss per optimizer step (`docs/student.md`, formulas there):
    L = CE + lam·LD + gamma·AD
  - CE and LD (KL at temperature tau, no tau² factor) on the LOSS-flagged targets only (FIM middle + end token, every
    token of L2R examples; `tercel.train.data`), pooled over the step's micro-batches. The LM heads of both models run
    only on those positions, through the fused chunked `tercel.student.losses.fused_ce_kl`.
  - AD: MiniLM-style Q/K/V relation KL (BitDistill Algorithm 1) at decoder layer `ad_layer`, over an `ad_window`-token
    window centred on a FIM middle target drawn from a generator seeded by (seed, step, micro-batch), so the choice
    needs no saved RNG state; mean over micro-batches.
Schedule as the teacher trainer: linear warmup, cosine to min_lr_ratio·lr at total_tokens, global grad-norm clipping.

Logged per step (train.jsonl): loss, ce, ld, ad, grad_norm (before clipping), lr, tok/s; every `flip_every` steps the
share of ternary codes that changed over those steps (`flip_rate`).

Every `ckpt_every_tokens` (and at the end of a run or `--until-tokens` segment, or at a STOP file in <out>):
  - validation CE of the student on `val_split`, all LOSS targets and split into FIM and L2R (D037) -> val.jsonl;
  - resumable state <out>/state/ (fp32 latents, optimizer, step, data position, flip-rate reference codes, the sha256 of
    the teacher and student-init weights, which must match on resume);
  - ternary-v1 export <out>/exports/step<N>-<M>M/, written twice and required to hash identically (D025);
  - with `gguf = true`, a student GGUF <out>/gguf/<name>-step<N>-<M>M-tq2_0.gguf with the fork converter
    (TQ2_0 + Q2_0, Q8_0 embedding), converted twice and checked tensor by tensor (`tercel.train.distill_gguf`)
  -> exports.jsonl.
Re-running the same config resumes from <out>/state; a run split into segments equals the uninterrupted run
(tests/test_distill.py checks this bit for bit).

Schedules (`schedule`): "cosine" (default; E07/E08: warmup, then cosine to min_lr_ratio·lr at total_tokens) or "wsd"
(E10; Hägele et al. 2024): the same linear warmup, a constant lr, then a (1 − sqrt) decay to min_lr_ratio·lr over the last
`decay_tokens`.

Cooldown branches (E10): a run with `branch_marks_tokens` ends a segment at each mark (with a checkpoint) and copies its
state to <out>/marks/step<N>-<M>M/ (+ SHA256SUMS). A branch is a separate run whose `init_state` is such a mark: it
starts from that state (weights, optimizer, data position, flip-rate codes), must equal the source config except in
`Config.BRANCH_FREE`, must have the same LR at every step before the mark, and (wsd) must not start its decay before
the mark: a cooldown branch starts it exactly at the mark, a continuation (E24: the confirmation's stable run extended
from its 250M mark to 1B) later. So it equals a run of the branch config from scratch, and the source run continues
unaffected (tests).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch

from tercel.data.fim import REAL
from tercel.student.losses import (DistillConfig, QKVCapture, attention_relation_loss, fused_ce_kl,
                                   fused_weighted_ce_kl, relation_heads)
from tercel.train.data import IGNORE, Batch, RowOrder, ShardRows, row_arrays, stack_rows
from tercel.train.finetune import REPO_ROOT, Trainer, lr_at, sha256_file, val_line
from tercel.train.gguf import verify_sums

STOCK = "Qwen/Qwen2.5-Coder-0.5B"
STOCK_REVISION = "8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301"


@dataclass
class Config:
    name: str
    out_dir: str
    teacher: str = "checkpoints/teacher-0.5b-sft"  # directory (relative to the repo root) or HF id; "" = no teacher
    student_init: str = ""  # "" = the teacher
    revision: str = STOCK_REVISION  # for HF ids
    train_split: str = "data/shards/distill"
    val_split: str = "data/shards/val"
    seed: int = 0
    lr: float = 1e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    total_tokens: int = 50_000_000
    micro_batch: int = 1
    grad_accum: int = 4
    weight_decay: float = 0.0
    betas: list[float] = field(default_factory=lambda: [0.9, 0.95])
    eps: float = 1e-8
    grad_clip: float = 1.0
    lam: float = 1.0
    gamma: float = 1e3
    tau: float = 5.0
    ad_layer: int = -1
    ad_window: int = 1024
    chunk: int = 1024
    grad_ckpt: bool = True
    ckpt_every_n_layers: int = 1
    flip_every: int = 100  # 0 = off
    ckpt_every_tokens: int = 50_000_000
    val_rows: int = 0  # 0 = every val row
    val_micro_batch: int = 1
    val_at_start: bool = True
    attn: str = "flex_attention"
    device: str = "cuda"
    verify_shards: bool = True
    gguf: bool = True
    gguf_args: list[str] = field(default_factory=lambda: ["--outtype", "tq2_0"])
    schedule: str = "cosine"  # "cosine" | "wsd" (see the module docstring)
    decay_tokens: int = 0  # wsd: length of the final (1 − sqrt) decay
    branch_marks_tokens: list[int] = field(default_factory=list)  # save the state here for cooldown branches
    init_state: str = ""  # start from another run's mark (a cooldown branch), e.g. runs/e10/main/marks/step15259-250M
    # E20 (D049): which positions get the logit distillation term. "loss" (default): the LOSS targets, as CE.
    # "real": every REAL next-token position of each example (`data.real_labels`); LD is then a mean over those.
    ld_positions: str = "loss"
    # E20/D041 arm C: context positions (REAL but not LOSS) also get CE, and LD when ld_positions = "loss", at this
    # weight; middle and context terms are each normalised by their own counts. 0 = off.
    ctx_weight: float = 0.0
    # E20 (D049): LD = LD_mid + ld_ctx_weight·LD_ctx (each a mean over its own positions; CE still follows
    # ctx_weight). When > 0 it replaces ctx_weight as the LD context weight; needs ld_positions = "loss". 0 = off.
    ld_ctx_weight: float = 0.0
    # SubLN weight at surgery: "one" (default) or "calibrated" = per layer, the mean per-token RMS of the FP input it
    # normalises, measured on `subln_calib_rows` seeded train rows (ternary-convergence.md M3).
    subln_init: str = "one"
    subln_calib_rows: int = 8
    # E23: the LD divergence, "fkl" (default, forward KL(teacher || student)), "rkl", "skl", "srkl" (DistiLLM skew
    # variants with skew ld_skew); every LD term (middle and context) uses it. Non-fkl runs take the weighted head path.
    ld_kind: str = "fkl"
    ld_skew: float = 0.1

    # settings that do not change the trajectory (resuming with other values is allowed)
    NOT_TRAJECTORY = ("device", "val_rows", "val_micro_batch", "val_at_start", "verify_shards", "out_dir", "gguf",
                      "gguf_args", "branch_marks_tokens")
    # fields added after E07: in the fingerprint only when set, so E07/E08 states keep their fingerprints
    LATE_DEFAULTS = {"schedule": "cosine", "decay_tokens": 0, "init_state": "", "ld_positions": "loss",
                     "ctx_weight": 0.0, "ld_ctx_weight": 0.0, "subln_init": "one", "subln_calib_rows": 8,
                     "ld_kind": "fkl", "ld_skew": 0.1}
    # what a cooldown branch may change relative to the run whose mark it starts from: its own schedule length, and
    # (E23) loss-only fields, which change neither the state's layout nor the data order
    BRANCH_FREE = ("name", "total_tokens", "decay_tokens", "ckpt_every_tokens", "init_state")
    BRANCH_LOSS_FREE = ("lam", "gamma", "tau", "ld_kind", "ld_skew", "ld_positions", "ctx_weight", "ld_ctx_weight")

    @property
    def dense(self) -> bool:
        """True when the per-position weighted head is needed: CE/LD cover more than the LOSS targets, or LD is not the
        forward KL of `fused_ce_kl`."""
        return self.ld_positions == "real" or self.ctx_weight > 0 or self.ld_ctx_weight > 0 or self.ld_kind != "fkl"

    @property
    def ld_context_weight(self) -> float:
        """Weight of LD on context positions when ld_positions = "loss"."""
        return self.ld_ctx_weight if self.ld_ctx_weight > 0 else self.ctx_weight

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls(**tomllib.loads(Path(path).read_text())["run"])

    def fingerprint(self) -> str:
        keep = {k: v for k, v in asdict(self).items() if k not in self.NOT_TRAJECTORY
                and not (k in self.LATE_DEFAULTS and v == self.LATE_DEFAULTS[k])}
        return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()

    @property
    def rows_per_step(self) -> int:
        return self.micro_batch * self.grad_accum


def wsd_decay_start(cfg: Config, total_steps: int, tokens_per_step: int) -> int:
    """First step of the wsd decay: the last round(decay_tokens / tokens_per_step) steps decay."""
    return total_steps - round(cfg.decay_tokens / tokens_per_step)


def schedule_lr(cfg: Config, step: int, total_steps: int, tokens_per_step: int) -> float:
    """LR of optimizer step `step` (0-based) in a run of `total_steps`.

    cosine: `finetune.lr_at`, unchanged (E05/E07/E08 reproduce). wsd: the same linear warmup (step 0 gets lr/warmup),
    then lr until the decay start D, then lo + (lr − lo)·(1 − sqrt((step − D) / (total_steps − D))), lo = min_lr_ratio·lr.
    The (1 − sqrt) shape is Hägele et al. 2024's best cooldown (beats linear at equal length; 20 % of the run suffices).
    """
    if cfg.schedule == "cosine":
        return lr_at(cfg, step, total_steps)
    if cfg.schedule != "wsd":
        raise ValueError(f"unknown schedule {cfg.schedule!r}")
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    start = wsd_decay_start(cfg, total_steps, tokens_per_step)
    if step < start:
        return cfg.lr
    lo = cfg.lr * cfg.min_lr_ratio
    return lo + (cfg.lr - lo) * (1 - math.sqrt(min(1.0, (step - start) / (total_steps - start))))


def resolve(name: str, revision: str, root: Path) -> Path:
    """A local directory (absolute or relative to `root`) or an HF id at `revision`."""
    p = Path(name) if Path(name).is_absolute() else root / name
    if p.is_dir():
        return p
    if Path(name).is_absolute() or name.startswith(("checkpoints/", "runs/", "./")):
        raise SystemExit(f"{p}: model directory not found")
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, revision=revision))


def model_record(d: Path, root: Path) -> dict:
    """Path and weight sha256 of a model directory; its SHA256SUMS, if any, must verify."""
    if (d / "SHA256SUMS").exists():
        verify_sums(d)
    return {"path": str(d.relative_to(root)) if d.is_relative_to(root) else str(d),
            "model_sha256": sha256_file(d / "model.safetensors")}


def mark_name(step: int, tokens_per_step: int) -> str:
    return f"step{step:05d}-{step * tokens_per_step / 1e6:.0f}M"


def copy_state_to_mark(state_dir: Path, marks_dir: Path, step: int, tokens_per_step: int) -> Path:
    """Copy a trainer state saved at `step` to <marks_dir>/step<N>-<M>M/ with SHA256SUMS, the form a cooldown branch
    loads through `init_state` (idempotent). The source hashes are taken after the copy and must equal the copy's, and
    the source must still be at `step` afterwards, so a save that replaced the state mid-copy is caught."""
    dst = marks_dir / mark_name(step, tokens_per_step)
    if (dst / "SHA256SUMS").exists():
        return dst

    def at_step() -> bool:
        return json.loads((state_dir / "trainer.json").read_text())["step"] == step

    if not at_step():
        raise RuntimeError(f"{state_dir} is not at step {step}")
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(state_dir, tmp)
    src = {p.name: sha256_file(p) for p in sorted(state_dir.iterdir())}
    if {p.name: sha256_file(p) for p in sorted(tmp.iterdir())} != src or not at_step():
        shutil.rmtree(tmp)
        raise RuntimeError(f"{tmp}: copy of {state_dir} differs (or the state moved on during the copy)")
    (tmp / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in src.items()))
    tmp.rename(dst)
    print(f"mark: state at step {step} ({step * tokens_per_step / 1e6:.1f}M tokens) -> {dst}", flush=True)
    return dst


def export_ternary_checked(student, exp_dir: Path, tokenizer_dir) -> str:
    """Export ternary-v1 twice from the same in-memory student; the two must hash identically (D012 practice).
    Writes <exp_dir>/SHA256SUMS and returns the sha256 of model.safetensors. (Moved from scripts/bench_throughput.py,
    which E03/E16 used, unchanged.)"""
    from tercel.student import export_ternary_v1

    check = exp_dir.with_name(exp_dir.name + ".check")
    sums = []
    for d in (exp_dir, check):
        export_ternary_v1(student, d, tokenizer_dir=tokenizer_dir)
        sums.append(subprocess.run(["sha256sum", *sorted(p.name for p in d.iterdir() if p.name != "SHA256SUMS")],
                                   cwd=d, capture_output=True, text=True, check=True).stdout)
    if sums[0] != sums[1]:
        raise RuntimeError(f"export not reproducible:\n{sums[0]}\n{sums[1]}")
    shutil.rmtree(check)
    (exp_dir / "SHA256SUMS").write_text(sums[0])
    return next(l.split()[0] for l in sums[0].splitlines() if l.endswith(" model.safetensors"))


# --------------------------------------------------------------------------- objective


def hidden(model, ids: torch.Tensor, pos: torch.Tensor | None) -> torch.Tensor:
    """Final hidden states (after model.norm). position_ids restarting at DOC_START + attention_mask=None give the
    per-example attention reset; use_cache=False is required for it (D037)."""
    return model.model(input_ids=ids, position_ids=pos, attention_mask=None, use_cache=False).last_hidden_state


class DistillObjective:
    """CE + lam·LD on the target positions and the AD term of one micro-batch, for a student and an optional frozen
    teacher. Returns (ce + lam·ld, ad or None, stats); `BitDistillLoss` (E03/E16) is the same objective without target
    selection or attention reset (tests/test_distill.py checks they agree exactly)."""

    def __init__(self, student, teacher, cfg: DistillConfig) -> None:
        self.student, self.teacher, self.cfg = student, teacher, cfg
        self.layer = cfg.ad_layer % student.config.num_hidden_layers
        self.use_ad = teacher is not None and cfg.gamma > 0
        if self.use_ad:
            self.s_cap = QKVCapture(student, self.layer)
            self.t_cap = QKVCapture(teacher, self.layer)
            self.heads = relation_heads(student.config, cfg.ad_split_heads)

    def __call__(self, ids, pos, labels, window_start: int = 0, weights=None):
        """Default: CE + lam·LD as means over the LOSS targets `labels`. With `weights` = (ce_w, kl_w) [B,T]
        (normalisation included), `labels` are the REAL-position labels and the head runs on every position with a
        non-zero weight (`fused_weighted_ce_kl`); stats then carry per-position "ce_pos"/"kl_pos" and "sel"."""
        cfg = self.cfg
        win = (window_start, min(window_start + cfg.ad_window, ids.shape[1]))
        sel = labels != IGNORE if weights is None else (weights[0] > 0) | (weights[1] > 0)
        h_t = t_states = None
        if self.teacher is not None:
            with torch.no_grad():
                if self.use_ad:
                    self.t_cap.start(win)
                h_t = hidden(self.teacher, ids, pos)[sel]
                if self.use_ad:
                    t_states = self.t_cap.stop()
        if self.use_ad:
            self.s_cap.start(win)
        h_s = hidden(self.student, ids, pos)
        s_states = self.s_cap.stop() if self.use_ad else None
        stats: dict = {}
        w_t = None if self.teacher is None else self.teacher.lm_head.weight
        if weights is None:
            main = fused_ce_kl(h_s[sel], self.student.lm_head.weight, labels[sel], h_t, w_t,
                               lam=cfg.lam, tau=cfg.tau, chunk=cfg.chunk, stats=stats)
        else:
            main = fused_weighted_ce_kl(h_s[sel], self.student.lm_head.weight, labels[sel], weights[0][sel],
                                        weights[1][sel], h_t, w_t, lam=cfg.lam, tau=cfg.tau, chunk=cfg.chunk,
                                        stats=stats, kind=cfg.ld_kind, skew=cfg.ld_skew)
            stats["sel"] = sel
        ad = None
        if self.use_ad:
            ad = attention_relation_loss(s_states, t_states, self.heads, cfg.ad_normalize, cfg.ad_temperature)
            stats["ad"] = ad.detach()
        return main, ad, stats


def window_start(b: Batch, window: int, seed: int, step: int, micro: int) -> int:
    """Start of the AD window: centred on a FIM target (an L2R target if the batch has none) drawn by a generator
    seeded with (seed, step, micro), clipped to the row."""
    t = b.input_ids.shape[1]
    if t <= window:
        return 0
    tgt = b.labels != IGNORE
    cols = torch.nonzero(tgt & ~b.l2r)[:, 1]
    if cols.numel() == 0:
        cols = torch.nonzero(tgt)[:, 1]
    if cols.numel() == 0:
        return 0
    rng = np.random.default_rng([seed, step, micro])
    c = int(cols[int(rng.integers(cols.numel()))])
    return int(min(max(c - window // 2, 0), t - window))


# --------------------------------------------------------------------------- trainer


class DistillTrainer(Trainer):
    """`finetune.Trainer` with the student/teacher pair, the BitDistill loss, flip rate, ternary exports, the wsd
    schedule and cooldown branches; the run loop, data order, validation and state handling are the teacher trainer's."""

    def __init__(self, cfg: Config, root: Path = REPO_ROOT) -> None:
        from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

        from tercel.student import FlipRateTracker, enable_gradient_checkpointing, surgery
        from tercel.student.surgery import set_subln_scales

        self.cfg, self.root = cfg, root
        self.out = root / cfg.out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.dev = torch.device(cfg.device)
        self.lock_fd = None
        if self.dev.type == "cuda":
            from tercel.eval.client import acquire_gpu_lock

            self.lock_fd = acquire_gpu_lock()  # held until the process exits
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(cfg.seed)
        if not (cfg.teacher or cfg.student_init):
            raise SystemExit("need a teacher or a student_init")
        self.teacher_dir = resolve(cfg.teacher, cfg.revision, root) if cfg.teacher else None
        self.base = resolve(cfg.student_init, cfg.revision, root) if cfg.student_init else self.teacher_dir
        self.models = {"student_init": model_record(self.base, root),
                       "teacher": model_record(self.teacher_dir, root) if self.teacher_dir else None}

        if (cfg.ld_positions not in ("loss", "real") or cfg.subln_init not in ("one", "calibrated")
                or cfg.ctx_weight < 0 or cfg.ld_ctx_weight < 0
                or (cfg.ld_positions == "real" and cfg.ld_ctx_weight > 0)
                or cfg.ld_kind not in ("fkl", "rkl", "skl", "srkl") or not 0 <= cfg.ld_skew < 1):
            raise SystemExit(f"bad ld_positions {cfg.ld_positions!r}, subln_init {cfg.subln_init!r}, ctx_weight "
                             f"{cfg.ctx_weight}, ld_ctx_weight {cfg.ld_ctx_weight} (needs ld_positions 'loss'), "
                             f"ld_kind {cfg.ld_kind!r} or ld_skew {cfg.ld_skew}")
        self.train_rows = ShardRows(root / cfg.train_split, verify=cfg.verify_shards)
        student = Qwen2ForCausalLM.from_pretrained(self.base, dtype=torch.float32, attn_implementation=cfg.attn)
        scales = None
        fresh = not cfg.init_state and not (self.out / "state" / "trainer.json").exists()
        if cfg.subln_init == "calibrated" and fresh:
            student.to(self.dev)  # a resumed run or a branch gets its SubLN weights from the saved state instead
            scales = self._calibrate_subln(student)
        surgery(student)
        if scales is not None:
            set_subln_scales(student, scales["attn"], scales["mlp"])
        student.config.use_cache = False
        student.to(self.dev).train()
        if cfg.grad_ckpt:
            enable_gradient_checkpointing(student, every_n_layers=cfg.ckpt_every_n_layers)
        self.model = student
        self.teacher = None
        if self.teacher_dir is not None:
            self.teacher = Qwen2ForCausalLM.from_pretrained(self.teacher_dir, dtype=torch.bfloat16,
                                                            attn_implementation=cfg.attn)
            self.teacher.config.use_cache = False
            self.teacher.to(self.dev).eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        self.dcfg = DistillConfig(lam=cfg.lam, gamma=cfg.gamma, tau=cfg.tau, ad_layer=cfg.ad_layer,
                                  ad_window=cfg.ad_window, chunk=cfg.chunk, ld_kind=cfg.ld_kind, ld_skew=cfg.ld_skew)
        self.objective = DistillObjective(student, self.teacher, self.dcfg)

        self.params = [p for p in student.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, betas=tuple(cfg.betas), eps=cfg.eps,
                                     weight_decay=cfg.weight_decay, fused=True)
        self.tokens_per_step = cfg.rows_per_step * self.train_rows.seq_len
        self.total_steps = math.ceil(cfg.total_tokens / self.tokens_per_step)
        self.ckpt_every = max(1, round(cfg.ckpt_every_tokens / self.tokens_per_step))
        if cfg.schedule == "wsd":
            start = wsd_decay_start(cfg, self.total_steps, self.tokens_per_step)
            if not cfg.warmup_steps <= start < self.total_steps:
                raise SystemExit(f"wsd: decay start {start} must lie in [warmup_steps, total_steps)")
        self.mark_steps = sorted({math.ceil(m / self.tokens_per_step) for m in cfg.branch_marks_tokens})
        if any(not 0 < m < self.total_steps for m in self.mark_steps):
            raise SystemExit(f"branch marks {cfg.branch_marks_tokens} must lie inside the run")
        self.order = RowOrder(len(self.train_rows), cfg.seed)
        self.step = 0
        self._val_rows: ShardRows | None = None
        self.flips = FlipRateTracker(student) if cfg.flip_every else None
        self.state_dir = self.out / "state"
        if (self.state_dir / "trainer.json").exists():
            self.load_state()
        else:
            if cfg.init_state:
                self._start_from(root / cfg.init_state)
            (self.out / "models.json").write_text(json.dumps(self.models, indent=1) + "\n")

    def lr_for(self, step: int) -> float:
        return schedule_lr(self.cfg, step, self.total_steps, self.tokens_per_step)

    # ---- cooldown branches

    def _start_from(self, d: Path) -> None:
        """Start a branch from another run's mark `d` (checks in the module docstring)."""
        verify_sums(d)
        meta = json.loads((d / "trainer.json").read_text())
        names = {f.name for f in fields(Config)}
        src = Config(**{k: v for k, v in meta["config"].items() if k in names})
        if src.fingerprint() != meta["fingerprint"]:
            raise SystemExit(f"{d}: trainer.json's config does not match its fingerprint")
        a, b = asdict(src), asdict(self.cfg)
        free = Config.NOT_TRAJECTORY + Config.BRANCH_FREE + Config.BRANCH_LOSS_FREE
        diff = sorted(k for k in b if k not in free and a.get(k) != b[k])
        if diff:
            raise SystemExit(f"{d}: the branch config differs from its source in {diff}; only "
                             f"{Config.BRANCH_FREE + Config.BRANCH_LOSS_FREE} may differ")
        s0, tps = meta["step"], self.tokens_per_step
        src_total = math.ceil(src.total_tokens / tps)
        bad = next((s for s in range(s0) if schedule_lr(src, s, src_total, tps) != self.lr_for(s)), None)
        if bad is not None:
            raise SystemExit(f"{d}: the branch's LR differs from its source's at step {bad} < {s0}")
        if self.cfg.schedule == "wsd" and wsd_decay_start(self.cfg, self.total_steps, tps) < s0:
            raise SystemExit(f"{d}: the branch's decay starts at step "
                             f"{wsd_decay_start(self.cfg, self.total_steps, tps)}, before the mark (step {s0})")
        self.load_state(d, check_fingerprint=False)
        (self.out / "init_state.json").write_text(json.dumps(
            {"init_state": str(d.relative_to(self.root)) if d.is_relative_to(self.root) else str(d), "step": s0,
             "tokens": s0 * tps, "source_fingerprint": meta["fingerprint"],
             "source_sha256sums_sha256": sha256_file(d / "SHA256SUMS")}, indent=1) + "\n")
        print(f"branch: starting from {d} at step {s0} ({s0 * tps / 1e6:.1f}M tokens)", flush=True)

    def _save_mark(self) -> None:
        """Copy the state saved at this step to <out>/marks/step<N>-<M>M/ with SHA256SUMS (idempotent)."""
        copy_state_to_mark(self.state_dir, self.out / "marks", self.step, self.tokens_per_step)

    def run(self, until_tokens: int = 0) -> str:
        """The teacher trainer's run loop; with branch marks, split into segments that end at each mark (with a
        checkpoint), whose state is then copied by `_save_mark`."""
        if not self.mark_steps:
            return super().run(until_tokens)
        until = self.total_steps if until_tokens <= 0 else min(self.total_steps,
                                                                math.ceil(until_tokens / self.tokens_per_step))
        while True:
            if self.step in self.mark_steps:
                self._save_mark()  # also completes a copy interrupted by a crash
            nxt = min([m for m in self.mark_steps if self.step < m <= until] + [until])
            status = super().run(nxt * self.tokens_per_step)
            if self.step in self.mark_steps:
                self._save_mark()
            if status != "ok" or self.step >= until:
                return status

    # ---- state: flip-rate reference codes and the model hashes ride along

    def _save_extra(self, state_dir: Path) -> None:
        (state_dir / "models.json").write_text(json.dumps(self.models, indent=1) + "\n")
        if self.flips is not None:
            torch.save(self.flips.prev, state_dir / "flip_codes.pt")

    def _load_extra(self, state_dir: Path) -> None:
        saved = json.loads((state_dir / "models.json").read_text())
        if saved != self.models:
            raise SystemExit(f"{state_dir}: teacher or student init changed since the state was saved:\n"
                             f"{saved}\nnow {self.models}; refusing to resume")
        if self.flips is not None:
            self.flips.prev = torch.load(state_dir / "flip_codes.pt", map_location=self.dev)

    # ---- one optimizer step

    def train_step(self) -> dict:
        cfg = self.cfg
        lr = self.lr_for(self.step)
        for g in self.opt.param_groups:
            g["lr"] = lr
        rows = self.order.take(cfg.rows_per_step)
        batches = [stack_rows([self.train_rows.row(k) for k in rows[i : i + cfg.micro_batch]])
                   for i in range(0, len(rows), cfg.micro_batch)]
        losses = self._dense_losses(batches) if cfg.dense else self._loss_target_losses(batches)
        gnorm = torch.nn.utils.clip_grad_norm_(self.params, cfg.grad_clip)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        rec = {"step": self.step, "tokens": self.step * self.tokens_per_step, "lr": lr, **losses,
               "grad_norm": float(gnorm)}
        if self.flips is not None and self.step % cfg.flip_every == 0:
            rec["flip_rate"] = self.flips.update()["flip_rate"]
        return rec

    def _loss_target_losses(self, batches: list[Batch]) -> dict:
        """Forward/backward of one step, CE + LD on the LOSS targets (E07–E10): each micro-batch's mean weighted by
        its share of the step's targets; AD averaged over micro-batches."""
        cfg = self.cfg
        n_total = sum(b.n_targets() for b in batches)
        n_used = sum(1 for b in batches if b.n_targets())
        ce = ld = ad_sum = 0.0
        for i, b in enumerate(batches):
            n = b.n_targets()
            if n == 0:
                continue
            ws = window_start(b, cfg.ad_window, cfg.seed, self.step, i)
            ids = b.input_ids.to(self.dev, non_blocking=True)
            pos = b.position_ids.to(self.dev, non_blocking=True)
            labels = b.labels.to(self.dev, non_blocking=True)
            with torch.autocast(self.dev.type, dtype=torch.bfloat16):
                main, ad, stats = self.objective(ids, pos, labels, ws)
            loss = main * (n / n_total)
            if ad is not None:
                loss = loss + cfg.gamma * ad / n_used
                ad_sum += float(stats["ad"])
            loss.backward()
            ce += float(stats["ce"]) * n
            ld += float(stats["ld"]) * n
        ce, ld, ad_mean = ce / max(1, n_total), ld / max(1, n_total), ad_sum / max(1, n_used)
        lam = cfg.lam if self.teacher is not None else 0.0
        gamma = cfg.gamma if self.objective.use_ad else 0.0
        return {"loss": ce + lam * ld + gamma * ad_mean, "ce": ce, "ld": ld, "ad": ad_mean, "n_targets": n_total}

    def _dense_losses(self, batches: list[Batch]) -> dict:
        """Forward/backward of one step with `Config.dense`: the head runs on every REAL next-token position with a
        non-zero weight. Middle = LOSS targets, context = REAL positions that are not LOSS targets.
            CE = CE_mid + ctx_weight·CE_ctx
            LD = LD over all REAL positions (ld_positions = "real")  or  LD_mid + w·LD_ctx ("loss"; w =
                 `Config.ld_context_weight`: ld_ctx_weight if set, else ctx_weight)
        each term a mean over the step's own positions. Logged "ce"/"ld" stay the LOSS-target means (comparable with
        E07–E10); "ce_ctx", "ld_ctx", "ld_real" cover the rest."""
        cfg = self.cfg
        mids = [b.labels != IGNORE for b in batches]
        reals = [b.real_labels != IGNORE for b in batches]
        n_mid = sum(int(m.sum()) for m in mids)
        n_real = sum(int(r.sum()) for r in reals)
        n_ctx = n_real - n_mid
        used = [i for i, r in enumerate(reals) if bool(r.any())]
        s = dict.fromkeys(("loss", "ce_mid", "ce_ctx", "ld_mid", "ld_ctx", "ad"), 0.0)
        for i in used:
            b, mid, real = batches[i], mids[i], reals[i]
            ctx = real & ~mid
            per_mid = mid.float() / max(1, n_mid) + cfg.ctx_weight * ctx.float() / max(1, n_ctx)
            kl_w = (real.float() / max(1, n_real) if cfg.ld_positions == "real"
                    else mid.float() / max(1, n_mid) + cfg.ld_context_weight * ctx.float() / max(1, n_ctx))
            ws = window_start(b, cfg.ad_window, cfg.seed, self.step, i)
            ids = b.input_ids.to(self.dev, non_blocking=True)
            pos = b.position_ids.to(self.dev, non_blocking=True)
            labels = b.real_labels.to(self.dev, non_blocking=True)
            weights = (per_mid.to(self.dev), kl_w.to(self.dev))
            with torch.autocast(self.dev.type, dtype=torch.bfloat16):
                main, ad, stats = self.objective(ids, pos, labels, ws, weights)
            loss = main
            if ad is not None:
                loss = loss + cfg.gamma * ad / len(used)
                s["ad"] += float(stats["ad"])
            loss.backward()
            s["loss"] += float(main.detach())
            m = mid.to(self.dev)[stats["sel"]]
            s["ce_mid"] += float(stats["ce_pos"][m].sum())
            s["ce_ctx"] += float(stats["ce_pos"][~m].sum())
            s["ld_mid"] += float(stats["kl_pos"][m].sum())
            s["ld_ctx"] += float(stats["kl_pos"][~m].sum())
        ad_mean = s["ad"] / max(1, len(used))
        gamma = cfg.gamma if self.objective.use_ad else 0.0
        return {"loss": s["loss"] + gamma * ad_mean, "ce": s["ce_mid"] / max(1, n_mid),
                "ld": s["ld_mid"] / max(1, n_mid), "ad": ad_mean, "n_targets": n_mid,
                "ce_ctx": s["ce_ctx"] / max(1, n_ctx) if cfg.ctx_weight > 0 else None,
                "ld_ctx": s["ld_ctx"] / max(1, n_ctx), "ld_real": (s["ld_mid"] + s["ld_ctx"]) / max(1, n_real),
                "n_real": n_real}

    def _calibrate_subln(self, model) -> dict:
        """Measure the SubLN scales on the FP model (before surgery) over `subln_calib_rows` train rows drawn by a
        generator seeded with the run seed (independent of the training order); write <out>/subln_scales.json."""
        import random

        from tercel.student.surgery import measure_subln_input_rms

        cfg = self.cfg
        rows = sorted(random.Random(f"subln-calibration/{cfg.seed}").sample(range(len(self.train_rows)),
                                                                           cfg.subln_calib_rows))
        inputs = []
        for k in rows:
            t, f = self.train_rows.row(k)
            ids, pos, _ = row_arrays(t, f)
            inputs.append((torch.from_numpy(ids)[None], torch.from_numpy(pos)[None],
                           torch.from_numpy((f & REAL) != 0)[None]))
        attn, mlp = measure_subln_input_rms(model, inputs)
        rec = {"rows": rows, "split": cfg.train_split, "n_tokens": int(sum(int(m.sum()) for _, _, m in inputs)),
               "attn": attn, "mlp": mlp}
        (self.out / "subln_scales.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(f"subln: calibrated on rows {rows}: attn {min(attn):.3g}–{max(attn):.3g}, "
              f"mlp {min(mlp):.3g}–{max(mlp):.3g}", flush=True)
        return rec

    # ---- checkpoint = val + state + ternary export (+ GGUF)

    def checkpoint(self) -> None:
        import time

        from tercel.train.distill_gguf import convert_checked

        v = self.validate()
        with (self.out / "val.jsonl").open("a") as f:
            f.write(json.dumps(v) + "\n")
        print(f"val step {self.step}: {val_line(v)}", flush=True)
        t0 = time.perf_counter()
        self.save_state()
        tokens = self.step * self.tokens_per_step
        name = f"step{self.step:05d}-{tokens / 1e6:.0f}M"
        exp = self.out / "exports" / name
        if exp.exists():
            shutil.rmtree(exp)
        sha = export_ternary_checked(self.model, exp, self.base)
        rec = {"dir": str(exp.relative_to(self.root)), "step": self.step, "tokens": tokens, "model_sha256": sha,
               "double_checked": True, **{k: v[k] for k in ("val_ce_all", "val_ce_fim", "val_ce_l2r", "val_top1_all",
                                                            "val_top1_fim", "val_top1_l2r")}}
        if self.cfg.gguf:
            g = convert_checked(exp, self.out / "gguf" / f"{self.cfg.name}-{name}-tq2_0.gguf", self.cfg.gguf_args)
            rec.update({"gguf": g["gguf"], "gguf_sha256": g["sha256"], "gguf_checked": g["check"]["ok"]})
        rec["seconds"] = time.perf_counter() - t0
        with (self.out / "exports.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"checkpoint step {self.step} -> {exp} ({sha[:12]}), {rec['seconds']:.0f} s", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--until-tokens", type=float, default=0, help="end this segment after N tokens (resumable)")
    args = ap.parse_args(argv)
    tr = DistillTrainer(Config.load(args.config))
    status = tr.run(int(args.until_tokens))
    print(f"status {status}, step {tr.step}/{tr.total_steps}", flush=True)
    if status not in ("ok", "stopped"):
        sys.exit(1)


if __name__ == "__main__":
    main()
