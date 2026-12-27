"""Full bf16-autocast fine-tune of a Qwen2 causal LM on packed FIM shards (Phase 2 teacher, E05/E06).

    uv run python -m tercel.train.finetune configs/train_e05_lr1e-5.toml [--until-tokens N]

Run it under `flock /tmp/tercel-gpu.lock` and a memory-capped scope (see docs/experiments/E05-*.md).

Recipe: fp32 master weights, bf16 autocast, fused AdamW, linear warmup then cosine decay to `min_lr_ratio · lr`
at `total_tokens`, global grad-norm clipping. Loss = mean CE over the LOSS-flagged targets of an optimizer step
(all micro-batches pooled; `tercel.train.data` defines targets, positions and the per-example attention reset).
The LM head runs only on target positions (about 7.6% of teacher tokens), through the fused chunked CE of
`tercel.student.losses`.

Every `ckpt_every_tokens` (and at the end of the run or of a `--until-tokens` segment):
  - validation CE on `val_split` (all LOSS targets; also split into FIM and L2R targets) -> val.jsonl
  - resumable state <out>/state/ (fp32 weights, optimizer, step, data position, RNG); previous state replaced
  - HF export <out>/exports/tok<M>M/ (bf16 safetensors + config + tokenizer + SHA256SUMS), written twice and
    required to hash identically (D025) -> exports.jsonl

Re-running the same config resumes from <out>/state if present; data order, LR schedule and step count depend
only on the config, so a run split into segments equals the uninterrupted run (tests/test_train.py checks this).
`--until-tokens N` ends the process after the step that reaches N tokens (with a checkpoint), so evals can use
the GPU between segments. A file named STOP in <out> ends the run early at the next step, also with a checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from tercel.student.export import canonicalize_safetensors_header
from tercel.student.losses import fused_ce_kl
from tercel.train.data import IGNORE, Batch, RowOrder, ShardRows, stack_rows

REPO_ROOT = Path(__file__).resolve().parents[3]
HF_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
            "merges.txt", "special_tokens_map.json", "LICENSE")


@dataclass
class Config:
    name: str
    out_dir: str
    model: str = "Qwen/Qwen2.5-Coder-0.5B"
    revision: str = "8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301"
    train_split: str = "data/shards/teacher"
    val_split: str = "data/shards/val"
    seed: int = 0
    lr: float = 2e-5
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    total_tokens: int = 50_000_000
    micro_batch: int = 1
    grad_accum: int = 8
    weight_decay: float = 0.0
    betas: list[float] = field(default_factory=lambda: [0.9, 0.95])
    eps: float = 1e-8
    grad_clip: float = 1.0
    ckpt_every_tokens: int = 50_000_000
    val_rows: int = 0  # 0 = every val row
    val_micro_batch: int = 2
    val_at_start: bool = True
    attn: str = "sdpa"
    chunk: int = 1024
    device: str = "cuda"
    verify_shards: bool = True

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls(**tomllib.loads(Path(path).read_text())["run"])

    def fingerprint(self) -> str:
        """Hash of everything that determines the trajectory (not device or val settings)."""
        keep = {k: v for k, v in asdict(self).items() if k not in ("device", "val_rows", "val_micro_batch",
                                                                   "val_at_start", "verify_shards", "out_dir")}
        return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()

    @property
    def rows_per_step(self) -> int:
        return self.micro_batch * self.grad_accum


def lr_at(cfg: Config, step: int, total_steps: int) -> float:
    """Linear warmup over `warmup_steps` (step 0 gets lr/warmup), then cosine from lr to min_lr_ratio·lr."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    t = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
    t = min(1.0, t)
    lo = cfg.lr * cfg.min_lr_ratio
    return lo + 0.5 * (cfg.lr - lo) * (1 + math.cos(math.pi * t))


def resolve_model(cfg: Config) -> Path:
    p = Path(cfg.model)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(cfg.model, revision=cfg.revision))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def val_line(v: dict) -> str:
    """One-line summary of a `validate()` record: CE and teacher-forced argmax accuracy, all / FIM / L2R."""
    return (f"ce {v['val_ce_all']:.4f} (fim {v['val_ce_fim']:.4f}, l2r {v['val_ce_l2r']:.4f}), "
            f"top1 {v['val_top1_all']:.4f} (fim {v['val_top1_fim']:.4f}, l2r {v['val_top1_l2r']:.4f})")


def git_head() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True,
                               text=True).stdout.strip()
        return sha + (" (dirty)" if dirty else "")
    except OSError:
        return "unknown"


# --------------------------------------------------------------------------- export


def export_hf_once(model, base: Path, out: Path) -> dict[str, str]:
    """bf16 HF directory: model.safetensors (tied lm_head omitted, as in the base checkpoint), the base model's
    config/tokenizer files, SHA256SUMS. Returns {file: sha256}."""
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.state_dict().items()
          if not (k == "lm_head.weight" and model.config.tie_word_embeddings)}
    save_file(dict(sorted(sd.items())), str(out / "model.safetensors"), metadata={"format": "pt"})
    canonicalize_safetensors_header(out / "model.safetensors")
    for f in HF_FILES:
        if (base / f).exists():
            shutil.copyfile(base / f, out / f)
    sums = {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.name != "SHA256SUMS"}
    (out / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()))
    return sums


def export_hf_checked(model, base: Path, out: Path) -> str:
    """Export twice (to `out` and a sibling scratch dir); every file must hash identically (D025). Returns the
    model.safetensors sha256."""
    if out.exists():
        shutil.rmtree(out)
    a = export_hf_once(model, base, out)
    check = out.with_name(out.name + ".check")
    if check.exists():
        shutil.rmtree(check)
    b = export_hf_once(model, base, check)
    shutil.rmtree(check)
    if a != b:
        shutil.rmtree(out)
        raise RuntimeError(f"export {out}: the two writes differ: {a} vs {b}")
    return a["model.safetensors"]


# --------------------------------------------------------------------------- trainer


class Trainer:
    def __init__(self, cfg: Config, root: Path = REPO_ROOT) -> None:
        from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

        self.cfg, self.root = cfg, root
        self.out = root / cfg.out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.dev = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)
        if self.dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.base = resolve_model(cfg)
        self.model = Qwen2ForCausalLM.from_pretrained(self.base, dtype=torch.float32, attn_implementation=cfg.attn)
        self.model.config.use_cache = False
        self.model.to(self.dev).train()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, betas=tuple(cfg.betas), eps=cfg.eps,
                                     weight_decay=cfg.weight_decay, fused=True)
        self.train_rows = ShardRows(root / cfg.train_split, verify=cfg.verify_shards)
        self.tokens_per_step = cfg.rows_per_step * self.train_rows.seq_len
        self.total_steps = math.ceil(cfg.total_tokens / self.tokens_per_step)
        self.ckpt_every = max(1, round(cfg.ckpt_every_tokens / self.tokens_per_step))
        self.order = RowOrder(len(self.train_rows), cfg.seed)
        self.step = 0
        self._val_rows: ShardRows | None = None
        self.state_dir = self.out / "state"
        if (self.state_dir / "trainer.json").exists():
            self.load_state()

    # ---- state

    def save_state(self) -> None:
        tmp = self.out / "state.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        torch.save(self.model.state_dict(), tmp / "model.pt")
        torch.save(self.opt.state_dict(), tmp / "optimizer.pt")
        rng = {"torch": torch.get_rng_state()}
        if self.dev.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state(self.dev)
        torch.save(rng, tmp / "rng.pt")
        self._save_extra(tmp)
        meta = {"step": self.step, "tokens": self.step * self.tokens_per_step, "order": self.order.state(),
                "fingerprint": self.cfg.fingerprint(), "config": asdict(self.cfg), "time": time.time()}
        (tmp / "trainer.json").write_text(json.dumps(meta, indent=1) + "\n")
        old = self.out / "state.old"
        if self.state_dir.exists():
            self.state_dir.rename(old)
        tmp.rename(self.state_dir)
        if old.exists():
            shutil.rmtree(old)

    def load_state(self, state_dir: Path | None = None, check_fingerprint: bool = True) -> None:
        """Restore from `state_dir` (default: this run's). Without `check_fingerprint` the caller has checked that
        the saved config is compatible (a cooldown branch starting from another run's state)."""
        d = self.state_dir if state_dir is None else state_dir
        meta = json.loads((d / "trainer.json").read_text())
        if check_fingerprint and meta["fingerprint"] != self.cfg.fingerprint():
            raise SystemExit(f"{d}: saved under a different config; refusing to resume")
        self.model.load_state_dict(torch.load(d / "model.pt", map_location=self.dev))
        self.opt.load_state_dict(torch.load(d / "optimizer.pt", map_location=self.dev))
        rng = torch.load(d / "rng.pt")
        torch.set_rng_state(rng["torch"])
        if "cuda" in rng and self.dev.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], self.dev)
        o = meta["order"]
        self.order = RowOrder(o["n"], o["seed"], o["epoch"], o["pos"])
        self.step = meta["step"]
        self._load_extra(d)

    def _save_extra(self, state_dir: Path) -> None:
        """Subclass hook: write extra resumable state into `state_dir` (before it is renamed into place)."""

    def _load_extra(self, state_dir: Path) -> None:
        """Subclass hook: restore what `_save_extra` wrote."""

    # ---- forward pieces

    def _hidden(self, b: Batch) -> torch.Tensor:
        ids = b.input_ids.to(self.dev, non_blocking=True)
        pos = b.position_ids.to(self.dev, non_blocking=True)
        with torch.autocast(self.dev.type, dtype=torch.bfloat16):
            # use_cache=False matters: with a cache, transformers skips packed-sequence detection (no reset)
            return self.model.model(input_ids=ids, position_ids=pos, attention_mask=None,
                                    use_cache=False).last_hidden_state

    def train_step(self) -> dict:
        cfg = self.cfg
        lr = lr_at(cfg, self.step, self.total_steps)
        for g in self.opt.param_groups:
            g["lr"] = lr
        rows = self.order.take(cfg.rows_per_step)
        batches = [stack_rows([self.train_rows.row(k) for k in rows[i : i + cfg.micro_batch]])
                   for i in range(0, len(rows), cfg.micro_batch)]
        n_total = sum(b.n_targets() for b in batches)
        loss_sum = 0.0
        for b in batches:
            n = b.n_targets()
            if n == 0:
                continue
            h = self._hidden(b)
            labels = b.labels.to(self.dev, non_blocking=True)
            sel = labels != IGNORE
            with torch.autocast(self.dev.type, dtype=torch.bfloat16):
                loss = fused_ce_kl(h[sel], self.model.lm_head.weight, labels[sel], chunk=cfg.chunk)
            (loss * (n / n_total)).backward()
            loss_sum += float(loss.detach()) * n
        gnorm = torch.nn.utils.clip_grad_norm_(self.params, cfg.grad_clip)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        return {"step": self.step, "tokens": self.step * self.tokens_per_step, "lr": lr,
                "loss": loss_sum / max(1, n_total), "n_targets": n_total, "grad_norm": float(gnorm)}

    @torch.no_grad()
    def validate(self) -> dict:
        cfg = self.cfg
        if self._val_rows is None:
            self._val_rows = ShardRows(self.root / cfg.val_split, verify=cfg.verify_shards)
        vr = self._val_rows
        n_rows = len(vr) if cfg.val_rows <= 0 else min(cfg.val_rows, len(vr))
        self.model.eval()
        w = self.model.lm_head.weight.to(torch.bfloat16)
        sums = {"all": 0.0, "fim": 0.0, "l2r": 0.0}
        hits = {"all": 0, "fim": 0, "l2r": 0}
        counts = {"all": 0, "fim": 0, "l2r": 0}
        t0 = time.perf_counter()
        for i in range(0, n_rows, cfg.val_micro_batch):
            b = stack_rows([vr.row(k) for k in range(i, min(n_rows, i + cfg.val_micro_batch))])
            h = self._hidden(b)
            labels = b.labels.to(self.dev)
            sel = labels != IGNORE
            hs, ys, l2r = h[sel], labels[sel], b.l2r.to(self.dev)[sel]
            ce = torch.empty(ys.shape[0], dtype=torch.float32, device=self.dev)
            top1 = torch.empty(ys.shape[0], dtype=torch.bool, device=self.dev)
            for a in range(0, ys.shape[0], cfg.chunk):
                z = (hs[a : a + cfg.chunk].to(torch.bfloat16) @ w.T).float()
                ce[a : a + cfg.chunk] = torch.nn.functional.cross_entropy(z, ys[a : a + cfg.chunk], reduction="none")
                top1[a : a + cfg.chunk] = z.argmax(-1) == ys[a : a + cfg.chunk]  # teacher-forced argmax accuracy
            sums["all"] += float(ce.sum())
            sums["l2r"] += float(ce[l2r].sum())
            sums["fim"] += float(ce[~l2r].sum())
            hits["all"] += int(top1.sum())
            hits["l2r"] += int(top1[l2r].sum())
            hits["fim"] += int(top1[~l2r].sum())
            counts["all"] += int(ys.shape[0])
            counts["l2r"] += int(l2r.sum())
            counts["fim"] += int((~l2r).sum())
        self.model.train()
        out = {"step": self.step, "tokens": self.step * self.tokens_per_step, "val_rows": n_rows,
               "seconds": time.perf_counter() - t0}
        for k in sums:
            out[f"val_ce_{k}"] = sums[k] / max(1, counts[k])
            out[f"val_n_{k}"] = counts[k]
        for k in hits:
            out[f"val_top1_{k}"] = hits[k] / max(1, counts[k])
        return out

    # ---- checkpoint = val + state + export

    def checkpoint(self) -> None:
        v = self.validate()
        with (self.out / "val.jsonl").open("a") as f:
            f.write(json.dumps(v) + "\n")
        print(f"val step {self.step}: {val_line(v)}", flush=True)
        t0 = time.perf_counter()
        self.save_state()
        tokens = self.step * self.tokens_per_step
        name = f"step{self.step:05d}-{tokens / 1e6:.0f}M"
        exp = self.out / "exports" / name
        sha = export_hf_checked(self.model, self.base, exp)
        with (self.out / "exports.jsonl").open("a") as f:
            f.write(json.dumps({"dir": str(exp.relative_to(self.root)), "step": self.step, "tokens": tokens,
                                "model_sha256": sha, "double_checked": True, "val_ce_all": v["val_ce_all"],
                                "seconds": time.perf_counter() - t0}) + "\n")
        print(f"checkpoint step {self.step} -> {exp} ({sha[:12]}), {time.perf_counter() - t0:.0f} s", flush=True)

    def run(self, until_tokens: int = 0) -> str:
        cfg = self.cfg
        until_step = self.total_steps
        if until_tokens > 0:
            until_step = min(until_step, math.ceil(until_tokens / self.tokens_per_step))
        env = {"python": sys.version.split()[0], "torch": torch.__version__, "host": platform.node(),
               "tercel_commit": git_head(), "base": str(self.base), "pid": os.getpid()}
        if self.dev.type == "cuda":
            env["gpu"] = torch.cuda.get_device_name(self.dev)
        with (self.out / "segments.jsonl").open("a") as f:
            f.write(json.dumps({"start_step": self.step, "until_step": until_step, "total_steps": self.total_steps,
                                "tokens_per_step": self.tokens_per_step, "time": time.time(), **env}) + "\n")
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=1) + "\n")
        if self.step == 0 and cfg.val_at_start and not (self.out / "val.jsonl").exists():
            v = self.validate()
            with (self.out / "val.jsonl").open("a") as f:
                f.write(json.dumps(v) + "\n")
            print(f"val step 0: {val_line(v)}", flush=True)
        status = "ok"
        log = (self.out / "train.jsonl").open("a")
        t_last = time.perf_counter()
        try:
            while self.step < until_step:
                rec = self.train_step()
                if self.dev.type == "cuda":
                    torch.cuda.synchronize()
                now = time.perf_counter()
                rec["dt"] = now - t_last
                rec["tok_per_s"] = self.tokens_per_step / rec["dt"]
                t_last = now
                if self.dev.type == "cuda":
                    rec["mem_reserved_gib"] = torch.cuda.max_memory_reserved(self.dev) / 2**30
                log.write(json.dumps(rec) + "\n")
                if self.step % 20 == 0:
                    log.flush()
                    print(f"step {self.step}/{self.total_steps} tok {rec['tokens'] / 1e6:.1f}M loss {rec['loss']:.4f} "
                          f"gn {rec['grad_norm']:.3f} lr {rec['lr']:.2e} {rec['tok_per_s']:.0f} tok/s", flush=True)
                if not math.isfinite(rec["loss"]):
                    status = "nonfinite-loss"
                    break
                stop = (self.out / "STOP").exists()
                if self.step % self.ckpt_every == 0 or self.step == until_step or stop:
                    log.flush()
                    self.checkpoint()
                    t_last = time.perf_counter()
                if stop:
                    status = "stopped"
                    break
        finally:
            log.close()
        done = self.step >= self.total_steps
        (self.out / "status.json").write_text(json.dumps({"status": status if not done or status != "ok" else "done",
                                                          "step": self.step, "total_steps": self.total_steps,
                                                          "tokens": self.step * self.tokens_per_step,
                                                          "time": time.time()}, indent=1) + "\n")
        return status


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--until-tokens", type=float, default=0, help="end this segment after N tokens (resumable)")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    tr = Trainer(cfg)
    status = tr.run(int(args.until_tokens))
    print(f"status {status}, step {tr.step}/{tr.total_steps}", flush=True)
    if status not in ("ok", "stopped"):
        sys.exit(1)


if __name__ == "__main__":
    main()
