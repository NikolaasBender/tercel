"""Tests for the Phase 4 distillation trainer on tiny random Qwen2 models and tiny shards (CPU, seconds)."""

from __future__ import annotations

import importlib.util
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from test_train import SEQ, VOCAB, jsonl, tiny_model, write_split

from tercel.data.fim import Example
from tercel.data.pack import ShardWriter
from tercel.student import load_ternary_v1
from tercel.student.losses import BitDistillLoss, DistillConfig
from tercel.train.data import IGNORE, ShardRows, stack_rows
from tercel.train.distill import Config, DistillObjective, DistillTrainer, window_start
from tercel.train.distill_gguf import gguf_name
from tercel.train.finetune import Config as FtConfig
from tercel.train.finetune import Trainer

ROOT = Path(__file__).resolve().parents[1]
STEP_TOKENS = SEQ * 4  # micro_batch 2 x grad_accum 2 rows of SEQ tokens


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    """Tiny base model, toy splits and a teacher fine-tuned from the base on them (bf16 HF export, as E06 writes)."""
    r = tmp_path_factory.mktemp("distill")
    tiny_model().save_pretrained(r / "base")
    write_split(r / "train", 400, seed=1)
    write_split(r / "val", 60, seed=2)
    ft = Trainer(FtConfig(name="t", out_dir="teacher-run", model=str(r / "base"), train_split="train", val_split="val",
                          lr=1e-2, warmup_steps=3, total_tokens=STEP_TOKENS * 40, micro_batch=2, grad_accum=2,
                          ckpt_every_tokens=STEP_TOKENS * 40, device="cpu", val_at_start=False), root=r)
    assert ft.run() == "ok"
    (r / "teacher-run" / "exports").iterdir().__next__().rename(r / "teacher")
    return r


def cfg_for(root: Path, out: str, **kw) -> Config:
    base = dict(name=out, out_dir=out, teacher="teacher", train_split="train", val_split="val", seed=0, lr=3e-3,
                warmup_steps=3, total_tokens=STEP_TOKENS * 12, micro_batch=2, grad_accum=2, gamma=100.0, ad_window=16,
                chunk=32, flip_every=4, ckpt_every_tokens=STEP_TOKENS * 5, device="cpu", attn="sdpa",
                val_micro_batch=3, gguf=False)
    base.update(kw)
    return Config(**base)


# --------------------------------------------------------------------------- loss equivalence with the E03/E16 path


def load_bench():
    spec = importlib.util.spec_from_file_location("bench_throughput", ROOT / "scripts" / "bench_throughput.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_objective_matches_bench_script_path(tmp_path: Path):
    """On one full-row L2R example (no padding, one document: no reset, every next token a target), the trainer's
    objective (target selection, explicit positions, use_cache=False) gives the same CE, LD, AD and gradients as
    scripts/bench_throughput.py's path (its ShardBatches + BitDistillLoss, as run_one calls them). The LM-head chunk is
    SEQ-1 so both paths sum the same positions per chunk: the script also walks the ignored last position."""
    rng = random.Random(3)
    w = ShardWriter(tmp_path / "one", "b000", SEQ, pad_id=0, seqs_per_shard=8)
    w.add(Example([rng.randrange(VOCAB) for _ in range(SEQ)], 0), {"kind": "l2r"})
    w.close()
    bench = load_bench()
    bench.ROOT = tmp_path
    x, y = bench.ShardBatches(tmp_path / "one", 1, SEQ, 1, 0).next()
    b = stack_rows([ShardRows(tmp_path / "one").row(0)])
    assert torch.equal(b.input_ids, x) and torch.equal(b.labels, y)

    teacher = tiny_model(5).to(torch.bfloat16).eval()
    from tercel.student import surgery

    dcfg = DistillConfig(lam=1.0, gamma=1e3, tau=5.0, ad_layer=-1, ad_window=16, chunk=SEQ - 1)
    results = []
    for path in ("script", "trainer"):
        student = surgery(tiny_model(1))
        student.config.use_cache = False
        with torch.autocast("cpu", dtype=torch.bfloat16):
            if path == "script":
                loss, stats = BitDistillLoss(student, teacher, dcfg)(x, y, window_start=20)
            else:
                main, ad, stats = DistillObjective(student, teacher, dcfg)(b.input_ids, b.position_ids, b.labels, 20)
                loss = main + dcfg.gamma * ad
        loss.backward()
        results.append((loss.detach(), {k: v.detach() for k, v in stats.items()},
                        {n: p.grad.clone() for n, p in student.named_parameters()}))
    (la, sa, ga), (lb, sb, gb) = results
    assert sa.keys() == sb.keys() == {"ce", "ld", "ad", "n_tokens"}
    for k in sa:
        assert torch.equal(sa[k], sb[k]), (k, sa[k], sb[k])
    assert torch.equal(la, lb)
    for n in ga:
        assert torch.equal(ga[n], gb[n]), n


# --------------------------------------------------------------------------- pieces


def test_window_start_centres_on_fim_target(root: Path):
    rows = ShardRows(root / "train")
    b = stack_rows([rows.row(0), rows.row(1)])
    fim_cols = set(torch.nonzero((b.labels != IGNORE) & ~b.l2r)[:, 1].tolist())
    starts = [window_start(b, 16, 0, s, 0) for s in range(50)]
    assert starts == [window_start(b, 16, 0, s, 0) for s in range(50)]  # pure function of (seed, step, micro)
    assert len(set(starts)) > 3
    for s in starts:
        assert 0 <= s <= SEQ - 16
        assert any(s <= c < s + 16 for c in fim_cols)
    assert window_start(b, SEQ, 0, 0, 0) == 0


def test_gguf_names_cover_the_export(root: Path, tmp_path: Path):
    from tercel.student import export_ternary_v1, surgery

    export_ternary_v1(surgery(tiny_model()), tmp_path / "e")
    from safetensors.torch import load_file

    keys = load_file(tmp_path / "e" / "model.safetensors").keys()
    names = [gguf_name(k)[0] for k in keys]
    assert len(set(names)) == len(names)
    assert {gguf_name(k)[1] for k in keys} == {"codes", "scale", "f32", "embedding"}


# --------------------------------------------------------------------------- trainer


def test_distill_decreases_loss(root: Path):
    tr = DistillTrainer(cfg_for(root, "run", lr=1e-2, total_tokens=STEP_TOKENS * 40,
                                ckpt_every_tokens=STEP_TOKENS * 15), root=root)
    assert tr.run() == "ok"
    rec = jsonl(root / "run" / "train.jsonl")
    val = jsonl(root / "run" / "val.jsonl")
    assert len(rec) == tr.total_steps == 40
    first, last = np.mean([r["loss"] for r in rec[:3]]), np.mean([r["loss"] for r in rec[-3:]])
    assert last < 0.9 * first
    assert np.mean([r["ce"] for r in rec[-3:]]) < np.mean([r["ce"] for r in rec[:3]])
    assert all(r["ld"] > 0 and r["ad"] > 0 and r["grad_norm"] > 0 for r in rec)
    flips = [r for r in rec if "flip_rate" in r]
    assert [r["step"] for r in flips] == list(range(4, 41, 4)) and all(0 < r["flip_rate"] < 1 for r in flips)
    assert val[0]["step"] == 0 and val[-1]["step"] == 40
    assert val[-1]["val_ce_all"] < val[0]["val_ce_all"]
    assert val[-1]["val_n_fim"] > 0 and val[-1]["val_n_l2r"] > 0
    exports = jsonl(root / "run" / "exports.jsonl")
    assert [e["step"] for e in exports] == [15, 30, 40]
    assert all(e["double_checked"] for e in exports)
    models = json.loads((root / "run" / "models.json").read_text())
    assert models["teacher"]["path"] == "teacher" and models["student_init"] == models["teacher"]


def test_checkpoint_resume_reproduces_exactly(root: Path):
    full = DistillTrainer(cfg_for(root, "full"), root=root)
    full.run()
    # segments end at steps 3 and 8: both inside a 4-step flip-rate window
    for until in (3 * STEP_TOKENS, 8 * STEP_TOKENS, 0):
        seg = DistillTrainer(cfg_for(root, "seg"), root=root)
        seg.run(until_tokens=until)
    assert seg.step == full.step == 12
    sa, sb = full.model.state_dict(), seg.model.state_dict()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    keys = ("step", "loss", "ce", "ld", "ad", "grad_norm", "lr", "flip_rate")
    la = [tuple(r.get(k) for k in keys) for r in jsonl(root / "full" / "train.jsonl")]
    lb = [tuple(r.get(k) for k in keys) for r in jsonl(root / "seg" / "train.jsonl")]
    assert la == lb
    va = [(v["step"], v["val_ce_fim"], v["val_ce_l2r"]) for v in jsonl(root / "full" / "val.jsonl")]
    vb = {(v["step"], v["val_ce_fim"], v["val_ce_l2r"]) for v in jsonl(root / "seg" / "val.jsonl")}
    assert set(va) <= vb
    ea, eb = jsonl(root / "full" / "exports.jsonl")[-1], jsonl(root / "seg" / "exports.jsonl")[-1]
    assert ea["model_sha256"] == eb["model_sha256"]


def test_resume_refuses_other_config_or_teacher(root: Path, tmp_path: Path):
    DistillTrainer(cfg_for(root, "r"), root=root).run(until_tokens=2 * STEP_TOKENS)
    with pytest.raises(SystemExit):
        DistillTrainer(cfg_for(root, "r", lr=1e-3), root=root)
    # same config, but the teacher directory now holds other weights
    import shutil

    shutil.copytree(root / "teacher", root / "teacher2")
    DistillTrainer(cfg_for(root, "r2", teacher="teacher2"), root=root).run(until_tokens=2 * STEP_TOKENS)
    sd_path = root / "teacher2" / "model.safetensors"
    from safetensors.torch import load_file, save_file

    sd = load_file(sd_path)
    sd["model.norm.weight"] = sd["model.norm.weight"] * 2
    save_file(sd, str(sd_path), metadata={"format": "pt"})
    (root / "teacher2" / "SHA256SUMS").unlink()
    with pytest.raises(SystemExit, match="changed"):
        DistillTrainer(cfg_for(root, "r2", teacher="teacher2"), root=root)


def test_export_round_trips(root: Path):
    tr = DistillTrainer(cfg_for(root, "exp", total_tokens=STEP_TOKENS * 4, ckpt_every_tokens=STEP_TOKENS * 4),
                        root=root)
    tr.run()
    e = jsonl(root / "exp" / "exports.jsonl")[-1]
    d = root / e["dir"]
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=d, check=True)
    assert not d.with_name(d.name + ".check").exists()
    back = load_ternary_v1(d)
    ids = stack_rows([ShardRows(root / "val").row(0)])
    tr.model.eval()
    with torch.no_grad():
        a = tr.model(input_ids=ids.input_ids, position_ids=ids.position_ids, use_cache=False).logits
        b = back(input_ids=ids.input_ids, position_ids=ids.position_ids, use_cache=False).logits
    assert torch.equal(a, b)
    from safetensors.torch import load_file

    codes = [v for k, v in load_file(d / "model.safetensors").items() if k.endswith("weight_codes")]
    assert len(codes) == 7 * 2 and all(set(c.unique().tolist()) <= {-1, 0, 1} for c in codes)


def test_no_teacher_is_ce_only(root: Path):
    tr = DistillTrainer(cfg_for(root, "warm", teacher="", student_init="teacher", total_tokens=STEP_TOKENS * 3,
                                val_at_start=False, ckpt_every_tokens=STEP_TOKENS * 3), root=root)
    assert tr.teacher is None and tr.run() == "ok"
    rec = jsonl(root / "warm" / "train.jsonl")
    assert all(r["ld"] == 0 and r["ad"] == 0 and r["loss"] == r["ce"] for r in rec)


def test_objective_resets_attention_per_example():
    """CE + LD on a packed row of two examples equals the target-weighted mean of the two examples run alone, and
    differs without the restarted positions (the reset the trainer relies on, D037)."""
    from tercel.student import surgery

    torch.manual_seed(0)
    a, b = torch.randint(0, VOCAB, (1, 20)), torch.randint(0, VOCAB, (1, 14))
    student, teacher = surgery(tiny_model(1)).eval(), tiny_model(5).eval()
    obj = DistillObjective(student, teacher, DistillConfig(lam=1.0, gamma=0.0, tau=5.0, chunk=8))

    def lab(x):
        y = torch.full_like(x, IGNORE)
        y[:, :-1] = x[:, 1:]
        return y

    packed, ylab = torch.cat([a, b], 1), torch.cat([lab(a), lab(b)], 1)
    pos = torch.cat([torch.arange(20), torch.arange(14)]).unsqueeze(0)
    with torch.no_grad():
        mp, _, _ = obj(packed, pos, ylab)
        ma, _, _ = obj(a, torch.arange(20).unsqueeze(0), lab(a))
        mb, _, _ = obj(b, torch.arange(14).unsqueeze(0), lab(b))
        mx, _, _ = obj(packed, None, ylab)  # no restart: the second example attends to the first
    torch.testing.assert_close(mp, (19 * ma + 13 * mb) / 32, rtol=1e-5, atol=1e-5)
    assert not torch.allclose(mx, mp, atol=1e-3)


def test_e07_configs_differ_only_in_lr():
    arms = {p.stem: Config.load(p) for p in sorted((ROOT / "configs").glob("train_e07_lr*.toml"))}
    assert len(arms) == 5
    ref = arms["train_e07_lr1e-4"]
    for name, c in arms.items():
        lr = name.removeprefix("train_e07_lr")
        assert c.lr == float(lr) and c.name == f"e07-lr{lr}" and c.out_dir == f"runs/e07/lr{lr}"
        diff = {k for k, v in vars(c).items() if v != vars(ref)[k]}
        assert diff <= {"lr", "name", "out_dir"}, (name, diff)
    assert ref.teacher == "checkpoints/teacher-0.5b-sft" and ref.train_split == "data/shards/distill"
    assert ref.rows_per_step * 4096 == 16_384 and ref.ad_layer == -1 and ref.attn == "flex_attention"
    parity = json.loads((ROOT / "configs" / "parity_e07.json").read_text())
    for name, c in arms.items():
        v = parity["variants"][f"{c.name}-tq2_0-q8emb-cpu"]
        assert v["gguf"] == f"{c.out_dir}/gguf/{c.name}-step03052-50M-tq2_0.gguf"
        assert v["export"] == f"{c.out_dir}/exports/step03052-50M"
