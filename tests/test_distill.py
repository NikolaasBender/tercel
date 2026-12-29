"""Tests for the Phase 4 distillation trainer on tiny random Qwen2 models and tiny shards (CPU, seconds)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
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
from tercel.train.data import IGNORE, Batch, ShardRows, stack_rows
from tercel.train.distill import Config, DistillObjective, DistillTrainer, schedule_lr, window_start, wsd_decay_start
from tercel.train.distill_gguf import gguf_name
from tercel.train.finetune import Config as FtConfig
from tercel.train.finetune import Trainer, lr_at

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


# --------------------------------------------------------------------------- schedules and cooldown branches


def _lr_hash(xs: list[float]) -> str:
    return hashlib.sha256(json.dumps(xs).encode()).hexdigest()[:16]


def test_old_configs_keep_schedule_and_fingerprint():
    """E05/E07/E08 configs: the same LR at every step and the same state fingerprint as before WSD existed
    (hashes taken from the pre-WSD code on 2026-12-24; runs/e07/lr1e-4/state has d110c376…)."""
    c = Config.load(ROOT / "configs" / "train_e07_lr1e-4.toml")
    n = math.ceil(c.total_tokens / 16384)
    seq = [schedule_lr(c, s, n, 16384) for s in range(n)]
    assert seq == [lr_at(c, s, n) for s in range(n)]
    assert _lr_hash(seq) == "bf04cb96d9cc1ecd"
    assert c.fingerprint() == "d110c376ec0a3be2bade4ba18e919f374633a9051f7aac87be586e923f6567b5"
    assert Config.load(ROOT / "configs" / "train_e08_ad19.toml").fingerprint() == \
        "9b5954a4c550256e39d2c3cd80d96660edd32f0fd7ec214d49f6717ebbb8b097"
    for p in sorted((ROOT / "configs").glob("train_e0[78]*.toml")):
        c = Config.load(p)
        n = math.ceil(c.total_tokens / 16384)
        assert [schedule_lr(c, s, n, 16384) for s in range(n)] == [lr_at(c, s, n) for s in range(n)], p.name
    f = FtConfig.load(ROOT / "configs" / "train_e05_lr5e-6.toml")
    n = math.ceil(f.total_tokens / 32768)
    assert _lr_hash([lr_at(f, s, n) for s in range(n)]) == "c3cb2901166df3d4"
    assert f.fingerprint() == "08034e33c6aab9db4761ead0e2a6d24138ed73481ae7ff7ebe69d20a87b6c0f2"


def test_wsd_schedule():
    c = Config(name="x", out_dir="x", schedule="wsd", lr=1e-4, warmup_steps=10, min_lr_ratio=0.0,
               total_tokens=100 * 16384, decay_tokens=20 * 16384)
    lr = [schedule_lr(c, s, 100, 16384) for s in range(100)]
    assert wsd_decay_start(c, 100, 16384) == 80
    assert lr[0] == pytest.approx(1e-5) and lr[9] == pytest.approx(1e-4)
    assert lr[10:81] == [1e-4] * 71
    assert lr[95] == pytest.approx(1e-4 * (1 - math.sqrt(15 / 20)))
    assert lr[99] == pytest.approx(1e-4 * (1 - math.sqrt(19 / 20)))
    assert all(x >= y for x, y in zip(lr[10:], lr[11:]))
    c.min_lr_ratio = 0.1
    assert schedule_lr(c, 99, 100, 16384) == pytest.approx(1e-5 + 9e-5 * (1 - math.sqrt(19 / 20)))


def _same_run(a: Path, b: Path, ma, mb, skip_b: int = 0) -> None:
    keys = ("step", "loss", "ce", "ld", "ad", "grad_norm", "lr", "flip_rate")
    for k, v in ma.model.state_dict().items():
        assert torch.equal(v, mb.model.state_dict()[k]), k
    ra = [tuple(r.get(k) for k in keys) for r in jsonl(a / "train.jsonl")]
    rb = [tuple(r.get(k) for k in keys) for r in jsonl(b / "train.jsonl")][skip_b:]
    assert ra == rb
    assert jsonl(a / "exports.jsonl")[-1]["model_sha256"] == jsonl(b / "exports.jsonl")[-1]["model_sha256"]


def test_cooldown_branch_is_exact_and_leaves_main_unaffected(root: Path):
    T = STEP_TOKENS
    main_kw = dict(schedule="wsd", total_tokens=T * 20, decay_tokens=T * 4, min_lr_ratio=0.0)
    br_kw = dict(main_kw, total_tokens=T * 10, decay_tokens=T * 2, ckpt_every_tokens=T * 1000)
    ref = DistillTrainer(cfg_for(root, "wsd-ref", **main_kw), root=root)
    ref.run()
    # one call runs through the mark as two segments, leaves the mark's state behind and equals the reference
    first = DistillTrainer(cfg_for(root, "wsd-main", branch_marks_tokens=[T * 8], **main_kw), root=root)
    assert first.run() == "ok"
    mark = root / "wsd-main" / "marks" / "step00008-0M"
    assert (mark / "SHA256SUMS").exists() and json.loads((mark / "trainer.json").read_text())["step"] == 8
    seg = [s["until_step"] for s in jsonl(root / "wsd-main" / "segments.jsonl")]
    assert seg == [8, 20]
    _same_run(root / "wsd-ref", root / "wsd-main", ref, first)
    # the E10 order: main to the mark, the branch from the mark, then the rest of main in a new process
    import shutil

    shutil.rmtree(root / "wsd-main")
    DistillTrainer(cfg_for(root, "wsd-main", branch_marks_tokens=[T * 8], **main_kw), root=root).run(T * 8)
    br = DistillTrainer(cfg_for(root, "wsd-b8", init_state="wsd-main/marks/step00008-0M", **br_kw), root=root)
    assert br.step == 8 and br.run() == "ok" and br.step == 10
    assert [r["lr"] for r in jsonl(root / "wsd-b8" / "train.jsonl")] == \
        pytest.approx([3e-3, 3e-3 * (1 - math.sqrt(0.5))])
    main = DistillTrainer(cfg_for(root, "wsd-main", branch_marks_tokens=[T * 8], **main_kw), root=root)
    assert main.step == 8 and main.run() == "ok"
    _same_run(root / "wsd-ref", root / "wsd-main", ref, main)  # the branch left the main run bit-exact
    fresh = DistillTrainer(cfg_for(root, "wsd-fresh", **br_kw), root=root)
    fresh.run()
    _same_run(root / "wsd-b8", root / "wsd-fresh", br, fresh, skip_b=8)  # branch == its config run from scratch
    assert json.loads((root / "wsd-b8" / "init_state.json").read_text())["step"] == 8


def test_branch_refuses_incompatible_source(root: Path):
    T = STEP_TOKENS
    main_kw = dict(schedule="wsd", total_tokens=T * 12, decay_tokens=T * 2, min_lr_ratio=0.0)
    DistillTrainer(cfg_for(root, "wsd-src", branch_marks_tokens=[T * 4], **main_kw), root=root).run(T * 4)
    init = "wsd-src/marks/step00004-0M"
    ok = dict(main_kw, total_tokens=T * 6, decay_tokens=T * 2, init_state=init)
    with pytest.raises(SystemExit, match="differs from its source"):
        DistillTrainer(cfg_for(root, "bad-lr", **{**ok, "lr": 1e-3}), root=root)
    with pytest.raises(SystemExit, match="decay starts"):
        DistillTrainer(cfg_for(root, "bad-decay", **{**ok, "decay_tokens": T * 3}), root=root)
    with open(root / init / "rng.pt", "ab") as f:
        f.write(b"x")
    with pytest.raises(SystemExit, match="sha256 mismatch"):
        DistillTrainer(cfg_for(root, "bad-sums", **ok), root=root)


def test_e10_configs_branch_points():
    """The E10 configs: branches start their decay exactly at the main run's marks, keep its LR before them, and
    differ from it only where a branch may; the teacher-v1 variants differ from v2 only in teacher, names and paths."""
    from dataclasses import asdict

    tps = 4 * 4096
    e07 = asdict(Config.load(ROOT / "configs" / "train_e07_lr1e-4.toml"))
    for pre, root_dir in (("train_e10_", "runs/e10"), ("train_e10_tv1_", "runs/e10-tv1")):
        main = Config.load(ROOT / "configs" / f"{pre}main.toml")
        n_main = math.ceil(main.total_tokens / tps)
        assert main.schedule == "wsd" and main.lr == 1e-4 and n_main == 61036
        assert wsd_decay_start(main, n_main, tps) == 48829  # 800.0M tokens: the last 20 % decay
        d = {k for k, v in asdict(main).items() if v != e07[k]}
        assert d <= {"name", "out_dir", "teacher", "train_split", "total_tokens", "min_lr_ratio", "ckpt_every_tokens",
                     "schedule", "decay_tokens", "branch_marks_tokens"}, d
        marks = [math.ceil(m / tps) for m in main.branch_marks_tokens]
        for b, mark in zip(("b250", "b500"), marks):
            br = Config.load(ROOT / "configs" / f"{pre}{b}.toml")
            n = math.ceil(br.total_tokens / tps)
            assert wsd_decay_start(br, n, tps) == mark
            assert br.init_state == f"{root_dir}/main/marks/step{mark:05d}-{mark * tps / 1e6:.0f}M"
            assert abs((n - mark) * tps - 0.2 * mark * tps) < tps  # decays over the next 20 % of its tokens
            diff = {k for k, v in asdict(br).items() if v != asdict(main)[k]}
            assert diff <= set(Config.BRANCH_FREE) | {"out_dir", "branch_marks_tokens"}, diff
            assert all(schedule_lr(br, s, n, tps) == schedule_lr(main, s, n_main, tps) for s in range(mark))
    for f in ("main", "b250", "b500"):
        a = asdict(Config.load(ROOT / "configs" / f"train_e10_{f}.toml"))
        b = asdict(Config.load(ROOT / "configs" / f"train_e10_tv1_{f}.toml"))
        assert {k for k in a if a[k] != b[k]} <= {"teacher", "name", "out_dir", "init_state"}
        assert a["teacher"] == "checkpoints/teacher-0.5b-sft-v2" and b["teacher"] == "checkpoints/teacher-0.5b-sft"


def test_e10_stop_rule():
    from tercel.train.distill_report import e10_stop

    t = 0.78
    assert e10_stop({300: (4.0, 0.5)}, t)["stop"]  # gap 3.22 > 3.0 and SAFIM < 2
    assert not e10_stop({300: (4.0, 2.5)}, t)["stop"]  # SAFIM already moving
    assert not e10_stop({300: (3.5, 0.0)}, t)["stop"]  # gap 2.72 <= 3.0: on E07's trend, go on to 600M
    r = e10_stop({300: (2.78, 1.0), 600: (1.78, 5.0)}, t)  # gap 2.0 -> 1.0: alpha 1, 1B gap 0.6
    assert r["alpha"] == pytest.approx(1.0) and r["gap_1b_predicted"] == pytest.approx(0.6) and r["stop"]
    assert not e10_stop({300: (2.78, 1.0), 600: (1.78, 12.0)}, t)["stop"]  # SAFIM >= 10 at 600M
    assert not e10_stop({300: (2.78, 1.0), 600: (1.38, 5.0)}, t)["stop"]  # gap 2.0 -> 0.6: 1B gap ~0.33
    assert e10_stop({300: (2.0, 1.0), 600: (2.1, 3.0)}, t)["stop"]  # no progress: alpha < 0


# --------------------------------------------------------------------------- E20: dense LD, context weight, SubLN init


def test_weighted_head_matches_reference():
    """fused_weighted_ce_kl = Σ ce_w·CE + λ·Σ kl_w·KL with full logits, values and gradients; with the LOSS-target
    weights it equals fused_ce_kl."""
    from tercel.student.losses import fused_ce_kl, fused_weighted_ce_kl

    torch.manual_seed(0)
    n, d, v, tau, lam = 37, 16, 50, 2.0, 0.7
    h_s = torch.randn(n, d, requires_grad=True)
    w_s = torch.randn(v, d, requires_grad=True)
    h_t, w_t = torch.randn(n, d), torch.randn(v, d)
    labels = torch.randint(0, v, (n,))
    mid = torch.rand(n) < 0.3
    labels_mid = torch.where(mid, labels, torch.full_like(labels, IGNORE))
    ce_w = mid.float() / mid.sum() + 0.2 * (~mid).float() / (~mid).sum()
    kl_w = torch.full((n,), 1.0 / n)
    stats: dict = {}
    got = fused_weighted_ce_kl(h_s, w_s, labels, ce_w, kl_w, h_t, w_t, lam=lam, tau=tau, chunk=8,
                               compute_dtype=torch.float32, stats=stats)
    gh, gw = torch.autograd.grad(got, (h_s, w_s))
    zs, zt = h_s @ w_s.T, h_t @ w_t.T
    ce = torch.nn.functional.cross_entropy(zs, labels, reduction="none")
    lp_t, lp_s = torch.log_softmax(zt / tau, -1), torch.log_softmax(zs / tau, -1)
    kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1)
    ref = (ce * ce_w).sum() + lam * (kl * kl_w).sum()
    rh, rw = torch.autograd.grad(ref, (h_s, w_s))
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gh, rh, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(gw, rw, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(stats["kl_pos"], kl.detach(), rtol=1e-5, atol=1e-6)
    # LOSS-target weights reproduce the old loss
    w_mid = mid.float() / mid.sum()
    old = fused_ce_kl(h_s[mid], w_s, labels_mid[mid], h_t[mid], w_t, lam=lam, tau=tau, chunk=8,
                      compute_dtype=torch.float32)
    new = fused_weighted_ce_kl(h_s, w_s, labels_mid, w_mid, w_mid, h_t, w_t, lam=lam, tau=tau, chunk=8,
                               compute_dtype=torch.float32)
    torch.testing.assert_close(new, old, rtol=1e-6, atol=1e-7)


def test_real_labels_extend_loss_labels(root: Path):
    rows = ShardRows(root / "train")
    b = stack_rows([rows.row(i) for i in range(4)])
    mid, real = b.labels != IGNORE, b.real_labels != IGNORE
    assert bool((real | ~mid).all()) and int(real.sum()) > int(mid.sum())  # a strict superset (toy data: 240 vs 142)
    assert torch.equal(b.labels[mid], b.real_labels[mid])
    starts = b.position_ids == 0
    assert not bool(real[:, :-1][starts[:, 1:]].any())  # never predicts the next example's first token


def _manual_terms(student, teacher, b: Batch, tau: float):
    """Per-position CE and KL(teacher‖student) at tau with full logits, bf16 matmuls as the fused head."""
    from tercel.train.distill import hidden

    with torch.no_grad():
        hs = hidden(student, b.input_ids, b.position_ids)[0]
        ht = hidden(teacher, b.input_ids, b.position_ids)[0]
        zs = (hs.bfloat16() @ student.lm_head.weight.bfloat16().T).float()
        zt = (ht.bfloat16() @ teacher.lm_head.weight.bfloat16().T).float()
    y = b.real_labels[0]
    real = y != IGNORE
    ce = torch.nn.functional.cross_entropy(zs[real], y[real], reduction="none")
    lp_t, lp_s = torch.log_softmax(zt[real] / tau, -1), torch.log_softmax(zs[real] / tau, -1)
    kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1)
    return ce, kl, (b.labels[0] != IGNORE)[real]


@pytest.mark.parametrize("ld_positions,ctx_weight", [("real", 0.0), ("real", 0.2), ("loss", 0.2)])
def test_dense_objective_equals_manual(root: Path, ld_positions: str, ctx_weight: float):
    tr = DistillTrainer(cfg_for(root, f"dense-{ld_positions}-{ctx_weight}", ld_positions=ld_positions,
                                ctx_weight=ctx_weight, gamma=0.0, tau=1.0), root=root)
    tr.model.eval()
    b = stack_rows([tr.train_rows.row(0)])
    ce, kl, mid = _manual_terms(tr.model, tr.teacher, b, 1.0)
    n_mid, n_ctx, n_real = int(mid.sum()), int((~mid).sum()), mid.numel()
    assert n_real > n_mid > 0
    ce_w = mid.float() / n_mid + ctx_weight * (~mid).float() / n_ctx
    kl_w = torch.full((n_real,), 1 / n_real) if ld_positions == "real" else ce_w
    want = (ce * ce_w).sum() + (kl * kl_w).sum()
    real = b.real_labels != IGNORE
    m = b.labels != IGNORE
    w_ce = m.float() / n_mid + ctx_weight * (real & ~m).float() / n_ctx
    w_kl = real.float() / n_real if ld_positions == "real" else w_ce
    with torch.no_grad():
        main, _, stats = tr.objective(b.input_ids, b.position_ids, b.real_labels, 0, (w_ce, w_kl))
    torch.testing.assert_close(main, want, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(stats["kl_pos"], kl, rtol=1e-4, atol=1e-5)
    assert int(stats["sel"].sum()) == (n_real if ld_positions == "real" or ctx_weight > 0 else n_mid)


@pytest.mark.parametrize("ld_positions,ctx_weight,ld_ctx_weight",
                         [("loss", 0.0, 1.0), ("loss", 0.2, 0.0), ("loss", 0.2, 1.0), ("real", 0.0, 0.0)])
def test_dense_step_weights_equal_manual(root: Path, ld_positions: str, ctx_weight: float, ld_ctx_weight: float):
    """The trainer's step loss = CE_mid + ctx_weight·CE_ctx + LD, LD = LD_mid + w·LD_ctx (w = ld_ctx_weight if set,
    else ctx_weight) or the mean over all REAL positions; each term a mean over its own positions."""
    tr = DistillTrainer(cfg_for(root, f"step-{ld_positions}-{ctx_weight}-{ld_ctx_weight}", ld_positions=ld_positions,
                                ctx_weight=ctx_weight, ld_ctx_weight=ld_ctx_weight, gamma=0.0, tau=1.0), root=root)
    assert tr.cfg.dense
    tr.model.eval()
    b = stack_rows([tr.train_rows.row(0)])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ce, kl, mid = _manual_terms(tr.model, tr.teacher, b, 1.0)
    w = ld_ctx_weight if ld_ctx_weight > 0 else ctx_weight
    ld = kl.mean() if ld_positions == "real" else kl[mid].mean() + w * kl[~mid].mean()
    want = ce[mid].mean() + ctx_weight * ce[~mid].mean() + ld
    got = tr._dense_losses([b])
    assert got["loss"] == pytest.approx(float(want), rel=1e-4)
    assert got["ld"] == pytest.approx(float(kl[mid].mean()), rel=1e-4)
    assert got["ld_ctx"] == pytest.approx(float(kl[~mid].mean()), rel=1e-4)
    assert got["n_real"] == mid.numel() and got["n_targets"] == int(mid.sum())


def test_ld_ctx_weight_needs_loss_positions(root: Path):
    with pytest.raises(SystemExit, match="ld_ctx_weight"):
        DistillTrainer(cfg_for(root, "bad-ldctx", ld_positions="real", ld_ctx_weight=1.0), root=root)


def test_dense_training_logs_and_resumes_exactly(root: Path):
    kw = dict(ld_positions="real", ctx_weight=0.2, subln_init="calibrated", tau=1.0, lr=1e-2,
              total_tokens=STEP_TOKENS * 40, ckpt_every_tokens=STEP_TOKENS * 15)
    full = DistillTrainer(cfg_for(root, "dense-full", **kw), root=root)
    assert full.run() == "ok"
    rec = jsonl(root / "dense-full" / "train.jsonl")
    assert all(r["n_real"] > r["n_targets"] > 0 and r["ce_ctx"] > 0 and r["ld_real"] > 0 for r in rec)
    # the calibrated student starts close to the toy teacher (LD ~0.02 at step 1), so only middle CE has room to fall
    assert np.mean([r["ce"] for r in rec[-5:]]) < np.mean([r["ce"] for r in rec[:5]])
    val = jsonl(root / "dense-full" / "val.jsonl")
    assert val[-1]["val_ce_all"] < val[0]["val_ce_all"]
    for until in (13 * STEP_TOKENS, 27 * STEP_TOKENS, 0):
        seg = DistillTrainer(cfg_for(root, "dense-seg", **kw), root=root)
        seg.run(until_tokens=until)
    _same_run(root / "dense-full", root / "dense-seg", full, seg)
    keys = ("ce_ctx", "ld_ctx", "ld_real", "n_real")
    assert [tuple(r[k] for k in keys) for r in rec] == \
        [tuple(r[k] for k in keys) for r in jsonl(root / "dense-seg" / "train.jsonl")]
    # the old configs' fingerprint ignores the new fields at their defaults; set, they enter it
    assert Config(name="x", out_dir="x").fingerprint() != Config(name="x", out_dir="x", ctx_weight=0.2).fingerprint()


def test_calibrated_subln_restores_the_fp_function(root: Path, monkeypatch):
    """With quantization off, SubLN at 1 wrecks the FP student; calibrated SubLN brings it close to the model without
    SubLN (= the teacher's function), as M3 found on the real 0.5B."""
    from tercel.student.bitlinear import BitLinear

    monkeypatch.setattr(BitLinear, "forward",
                        lambda self, x: torch.nn.functional.linear(self._maybe_norm(x), self.weight, self.bias))
    ce = {}
    for init in ("one", "calibrated"):
        tr = DistillTrainer(cfg_for(root, f"subln-{init}", subln_init=init, val_rows=12), root=root)
        ce[init] = tr.validate()["val_ce_all"]
        if init == "calibrated":
            sc = json.loads((root / "subln-calibrated" / "subln_scales.json").read_text())
            assert len(sc["rows"]) == 8 and sc["n_tokens"] > 0
            layer = tr.model.model.layers[1]
            assert torch.equal(layer.self_attn.sub_norm.weight, torch.full_like(layer.self_attn.sub_norm.weight,
                                                                                 sc["attn"][1]))
            for layer in tr.model.model.layers:  # bypass SubLN: the FP function the calibration aims at
                layer.self_attn.o_proj.set_pre_norm(None)
                layer.mlp.down_proj.set_pre_norm(None)
            ce["fp"] = tr.validate()["val_ce_all"]
    assert ce["calibrated"] < ce["one"]
    assert ce["calibrated"] - ce["fp"] < 0.5 * (ce["one"] - ce["fp"]), ce


def test_e20_configs():
    """The E20 arms differ from the running tau1 arm only in the intended fields, and the new fields left at their
    defaults keep tau1's fingerprint (4fc067ea…, computed with the code before E20's fields existed)."""
    from dataclasses import asdict

    tau1 = Config.load(ROOT / "configs" / "train_e20_tau1.toml")
    assert tau1.fingerprint() == "4fc067ea9e09e5ab7b02d286864cc6e7a167d472b7a61235b609432a35c7b2ff"
    assert not tau1.dense and tau1.subln_init == "one"
    want = {"ldreal": {"ld_ctx_weight": 1.0}, "ctx02": {"ctx_weight": 0.2}, "subln": {"subln_init": "calibrated"}}
    assert not (ROOT / "configs" / "train_e20_ldreal_ctx02.toml").exists()
    for arm, fields_ in want.items():
        c = Config.load(ROOT / "configs" / f"train_e20_{arm}.toml")
        a, b = asdict(tau1), asdict(c)
        assert {k for k in a if a[k] != b[k]} == {"name", "out_dir", *fields_}, arm
        assert all(b[k] == v for k, v in fields_.items()) and c.out_dir == f"runs/e20/{arm}"


def test_snapshot_mark_copies_a_complete_save_only(root: Path):
    """snapshot_mark waits for a complete save at the step (no state.tmp / state.old), copies it like the trainer's own
    marks (a branch can start from it), refuses a save that is already past the step."""
    import shutil

    from tercel.train.snapshot_mark import complete_save_step, main as snap

    T = STEP_TOKENS
    kw = dict(schedule="wsd", total_tokens=T * 12, decay_tokens=T * 2, min_lr_ratio=0.0, ckpt_every_tokens=T * 4)
    DistillTrainer(cfg_for(root, "snap-src", **kw), root=root).run(T * 4)  # periodic save at step 4, no marks
    run = root / "snap-src"
    assert complete_save_step(run) == 4
    (run / "state.tmp").mkdir()
    assert complete_save_step(run) is None  # a save in progress
    shutil.rmtree(run / "state.tmp")
    snap([str(run), "--step", "4", "--poll", "0.01"])
    mark = run / "marks" / "step00004-0M"
    assert (mark / "SHA256SUMS").exists() and not (run / "marks" / "step00004-0M.tmp").exists()
    assert sorted(p.name for p in mark.iterdir()) == sorted([*(p.name for p in (run / "state").iterdir()), "SHA256SUMS"])
    br = DistillTrainer(cfg_for(root, "snap-br", **dict(kw, total_tokens=T * 6, decay_tokens=T * 2,
                                                         init_state="snap-src/marks/step00004-0M")), root=root)
    assert br.step == 4
    with pytest.raises(SystemExit, match="missed"):
        snap([str(run), "--step", "3", "--poll", "0.01"])


# --------------------------------------------------------------------------- E23: val top1, LD divergences, loss branches


def _div_ref(zs, zt, tau, kind, a):
    lq, lp = torch.log_softmax(zs / tau, -1), torch.log_softmax(zt / tau, -1)
    q, p = lq.exp(), lp.exp()
    if kind == "fkl":
        return (p * (lp - lq)).sum(-1)
    if kind == "rkl":
        return (q * (lq - lp)).sum(-1)
    if kind == "skl":
        return (p * (lp - torch.log(a * p + (1 - a) * q))).sum(-1)
    return (q * (lq - torch.log(a * q + (1 - a) * p))).sum(-1)  # srkl


@pytest.mark.parametrize("kind,skew", [("rkl", 0.1), ("skl", 0.1), ("srkl", 0.1), ("skl", 0.3), ("srkl", 0.3)])
def test_ld_kinds_match_reference(kind: str, skew: float):
    """The fused weighted head's D and its gradients equal the full-logit reference for every divergence (DistiLLM's
    SKL = KL(p || a·p + (1−a)·q), SRKL = KL(q || a·q + (1−a)·p))."""
    from tercel.student.losses import fused_weighted_ce_kl

    torch.manual_seed(1)
    n, d, v, tau, lam = 29, 16, 50, 1.5, 0.8
    h_s = torch.randn(n, d, requires_grad=True)
    w_s = torch.randn(v, d, requires_grad=True)
    h_t, w_t = torch.randn(n, d), torch.randn(v, d)
    labels = torch.randint(0, v, (n,))
    ce_w = torch.rand(n) / n
    kl_w = torch.rand(n) / n
    stats: dict = {}
    got = fused_weighted_ce_kl(h_s, w_s, labels, ce_w, kl_w, h_t, w_t, lam=lam, tau=tau, chunk=8,
                               compute_dtype=torch.float32, stats=stats, kind=kind, skew=skew)
    gh, gw = torch.autograd.grad(got, (h_s, w_s))
    zs = h_s @ w_s.T
    div = _div_ref(zs, h_t @ w_t.T, tau, kind, skew)
    ref = (torch.nn.functional.cross_entropy(zs, labels, reduction="none") * ce_w).sum() + lam * (div * kl_w).sum()
    rh, rw = torch.autograd.grad(ref, (h_s, w_s))
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(stats["kl_pos"], div.detach(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gh, rh, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(gw, rw, rtol=1e-4, atol=1e-6)


def test_skew_zero_reduces_to_plain_kls():
    from tercel.student.losses import fused_weighted_ce_kl

    torch.manual_seed(2)
    h_s, w_s, h_t, w_t = torch.randn(9, 8), torch.randn(20, 8), torch.randn(9, 8), torch.randn(20, 8)
    y, w = torch.randint(0, 20, (9,)), torch.full((9,), 1 / 9)

    def f(kind, skew):
        return fused_weighted_ce_kl(h_s, w_s, y, w, w, h_t, w_t, tau=1.0, chunk=4, compute_dtype=torch.float32,
                                    kind=kind, skew=skew)

    torch.testing.assert_close(f("skl", 0.0), f("fkl", 0.1), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(f("srkl", 0.0), f("rkl", 0.1), rtol=1e-6, atol=1e-7)


def test_ld_kind_step_equals_manual(root: Path):
    """A non-fkl run takes the weighted path even with LD on the LOSS targets only; the step loss is CE_mid + D_mid
    (+ D_ctx with ld_ctx_weight), D = srkl."""
    for ld_ctx in (0.0, 1.0):
        tr = DistillTrainer(cfg_for(root, f"srkl-{ld_ctx}", ld_kind="srkl", ld_skew=0.1, ld_ctx_weight=ld_ctx,
                                    gamma=0.0, tau=1.0), root=root)
        assert tr.cfg.dense
        tr.model.eval()
        b = stack_rows([tr.train_rows.row(0)])
        from tercel.train.distill import hidden

        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            zs = (hidden(tr.model, b.input_ids, b.position_ids)[0].bfloat16() @ tr.model.lm_head.weight.bfloat16().T)
            zt = (hidden(tr.teacher, b.input_ids, b.position_ids)[0].bfloat16() @
                  tr.teacher.lm_head.weight.bfloat16().T)
        zs, zt = zs.float(), zt.float()
        real = b.real_labels[0] != IGNORE
        mid = (b.labels[0] != IGNORE)[real]
        div = _div_ref(zs[real], zt[real], 1.0, "srkl", 0.1)
        ce = torch.nn.functional.cross_entropy(zs[real], b.real_labels[0][real], reduction="none")
        want = ce[mid].mean() + div[mid].mean() + ld_ctx * div[~mid].mean()
        got = tr._dense_losses([b])
        assert got["loss"] == pytest.approx(float(want), rel=1e-4)
        assert got["ld"] == pytest.approx(float(div[mid].mean()), rel=1e-4)


def test_validation_logs_argmax_accuracy(root: Path):
    tr = DistillTrainer(cfg_for(root, "val-top1", val_rows=5, val_micro_batch=2), root=root)
    v = tr.validate()
    from tercel.train.distill import hidden

    hits = {"fim": 0, "l2r": 0}
    n = {"fim": 0, "l2r": 0}
    tr.model.eval()
    for k in range(5):
        b = stack_rows([tr._val_rows.row(k)])
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            h = hidden(tr.model, b.input_ids, b.position_ids)[0]
        sel = b.labels[0] != IGNORE
        z = (h[sel].bfloat16() @ tr.model.lm_head.weight.bfloat16().T).float()
        ok, l2r = z.argmax(-1) == b.labels[0][sel], b.l2r[0][sel]
        hits["fim"] += int(ok[~l2r].sum())
        hits["l2r"] += int(ok[l2r].sum())
        n["fim"] += int((~l2r).sum())
        n["l2r"] += int(l2r.sum())
    assert v["val_top1_fim"] == pytest.approx(hits["fim"] / n["fim"])
    assert v["val_top1_l2r"] == pytest.approx(hits["l2r"] / n["l2r"])
    assert v["val_top1_all"] == pytest.approx((hits["fim"] + hits["l2r"]) / (n["fim"] + n["l2r"]))
    assert v["val_n_fim"] == n["fim"]


def test_branch_may_change_loss_fields_only(root: Path):
    T = STEP_TOKENS
    kw = dict(schedule="wsd", total_tokens=T * 12, decay_tokens=T * 2, min_lr_ratio=0.0, ld_ctx_weight=1.0, tau=1.0)
    DistillTrainer(cfg_for(root, "loss-src", branch_marks_tokens=[T * 4], **kw), root=root).run(T * 4)
    br_kw = dict(kw, total_tokens=T * 6, decay_tokens=T * 2, init_state="loss-src/marks/step00004-0M")
    for name, change in (("rkl", {"ld_kind": "rkl"}), ("srkl", {"ld_kind": "srkl", "ld_skew": 0.2}),
                         ("tau", {"tau": 0.5}), ("lam", {"lam": 0.5})):
        br = DistillTrainer(cfg_for(root, f"loss-br-{name}", **{**br_kw, **change}), root=root)
        assert br.step == 4
    br.run()
    assert br.step == 6
    with pytest.raises(SystemExit, match="differs from its source"):
        DistillTrainer(cfg_for(root, "loss-br-bad", **{**br_kw, "ad_window": 8}), root=root)


def test_e23_configs_branch_from_the_confirmation_250m_save():
    """E23 arms: branches of train_e20_confirm.toml from its 250M periodic save (step 15260 = 5 × 3,052), which the
    trainer's branch checks accept: only branch / loss fields differ, the LR equals the confirmation's at every earlier
    step, and the decay starts at the mark."""
    from dataclasses import asdict

    from tercel.train.distill import mark_name

    tps = 4 * 4096
    src = Config.load(ROOT / "configs" / "train_e20_confirm.toml")
    n_src = math.ceil(src.total_tokens / tps)
    mark = 5 * round(src.ckpt_every_tokens / tps)
    assert mark == 15260 and mark_name(mark, tps) == "step15260-250M"
    assert wsd_decay_start(src, n_src, tps) == 15259  # the confirmation's own decay
    # new fields at their defaults keep the running confirmation's fingerprint (its state/trainer.json: bc317a64…)
    assert src.fingerprint() == "bc317a64201012924eb2254ef5eb8712ebd4ea4774671c52ddea259e77f39e92"
    want = {"rkl": {"ld_kind": "rkl"}, "srkl": {"ld_kind": "srkl", "ld_skew": 0.1}, "tau05": {"tau": 0.5},
            "ce2": {"lam": 0.5}, "ctrl": {}}
    for arm, loss in want.items():
        c = Config.load(ROOT / "configs" / f"train_e23_{arm}.toml")
        a, b = asdict(src), asdict(c)
        diff = {k for k in a if a[k] != b[k]}
        changed = {k for k, v in loss.items() if a[k] != v}  # ld_skew 0.1 is also the default
        assert diff == {"name", "out_dir", "init_state", "ckpt_every_tokens", "total_tokens", "decay_tokens", *changed}
        assert diff <= set(Config.NOT_TRAJECTORY + Config.BRANCH_FREE + Config.BRANCH_LOSS_FREE)
        assert all(b[k] == v for k, v in loss.items())
        assert c.out_dir == f"runs/e23/{arm}" and c.init_state == f"runs/e20/confirm/marks/{mark_name(mark, tps)}"
        n = math.ceil(c.total_tokens / tps)
        assert wsd_decay_start(c, n, tps) == mark and n - mark == 3052  # the next 50.0M tokens
        assert all(schedule_lr(c, s, n, tps) == schedule_lr(src, s, n_src, tps) for s in range(mark))
        assert c.ckpt_every_tokens > c.total_tokens  # export at the end only


# --------------------------------------------------------------------------- E24: stable continuation from a mark


def test_stable_continuation_from_a_mark_is_exact(root: Path):
    """E24's shape on the tiny model: a short wsd run's stable-phase save (snapshot_mark) is continued by a longer run
    whose decay starts later; that equals the longer config run from scratch, bit for bit, and the continuation's own
    mark feeds a decay branch. A continuation whose decay would start before the mark is refused."""
    import shutil

    from tercel.train.snapshot_mark import main as snap

    T = STEP_TOKENS
    short = dict(schedule="wsd", total_tokens=T * 8, decay_tokens=T * 2, min_lr_ratio=0.0, ckpt_every_tokens=T * 3,
                 ld_ctx_weight=1.0, tau=1.0)
    DistillTrainer(cfg_for(root, "c-short", **short), root=root).run(T * 3)  # periodic save at step 3 (stable)
    snap([str(root / "c-short"), "--step", "3", "--poll", "0.01"])
    long = dict(short, total_tokens=T * 14, decay_tokens=T * 2, branch_marks_tokens=[T * 6])
    ref = DistillTrainer(cfg_for(root, "c-ref", **long), root=root)  # the long config from scratch
    assert ref.run() == "ok"
    cont = DistillTrainer(cfg_for(root, "c-cont", init_state="c-short/marks/step00003-0M", **long), root=root)
    assert cont.step == 3
    assert cont.run(T * 6) == "ok" and (root / "c-cont" / "marks" / "step00006-0M" / "SHA256SUMS").exists()
    br = DistillTrainer(cfg_for(root, "c-b6", init_state="c-cont/marks/step00006-0M",
                                **dict(long, total_tokens=T * 8, branch_marks_tokens=[])), root=root)
    assert br.run() == "ok" and br.step == 8
    cont = DistillTrainer(cfg_for(root, "c-cont", init_state="c-short/marks/step00003-0M", **long), root=root)
    assert cont.run() == "ok" and cont.step == 14
    for k, v in ref.model.state_dict().items():
        assert torch.equal(v, cont.model.state_dict()[k]), k
    keys = ("step", "loss", "ce", "ld", "ad", "grad_norm", "lr", "flip_rate")
    ra = [tuple(r.get(k) for k in keys) for r in jsonl(root / "c-ref" / "train.jsonl")][3:]
    rb = [tuple(r.get(k) for k in keys) for r in jsonl(root / "c-cont" / "train.jsonl")]
    assert ra == rb
    assert jsonl(root / "c-ref" / "exports.jsonl")[-1]["model_sha256"] == \
        jsonl(root / "c-cont" / "exports.jsonl")[-1]["model_sha256"]
    shutil.rmtree(root / "c-bad", ignore_errors=True)
    with pytest.raises(SystemExit, match="before the mark"):  # decay from step 5, the mark is at step 6
        DistillTrainer(cfg_for(root, "c-bad", init_state="c-cont/marks/step00006-0M",
                                **dict(long, total_tokens=T * 8, decay_tokens=T * 3, branch_marks_tokens=[])),
                       root=root)


def test_e24_configs():
    """E24: main = the confirmation continued from its 250M mark to 61,040 steps (1.000B tokens, one epoch of
    distill-v2, no repeats), decaying over its last 3,052 steps; b450 = a 50M decay branch from the main's 450M mark."""
    from dataclasses import asdict

    tps = 4 * 4096
    src = Config.load(ROOT / "configs" / "train_e20_confirm.toml")
    main = Config.load(ROOT / "configs" / "train_e24_main.toml")
    br = Config.load(ROOT / "configs" / "train_e24_b450.toml")
    a, m, b = asdict(src), asdict(main), asdict(br)
    assert {k for k in a if a[k] != m[k]} == {"name", "out_dir", "total_tokens", "decay_tokens", "branch_marks_tokens",
                                              "init_state"}
    assert {k for k in m if m[k] != b[k]} == {"name", "out_dir", "total_tokens", "branch_marks_tokens", "init_state"}
    n_src, n_main, n_br = (math.ceil(c.total_tokens / tps) for c in (src, main, br))
    assert n_main == 61040 and main.total_tokens == n_main * tps and n_main * 4 <= 248529  # rows of distill-v2
    assert wsd_decay_start(main, n_main, tps) == n_main - 3052 == 57988
    mark = math.ceil(main.branch_marks_tokens[0] / tps)
    assert mark == 27468 and mark % round(main.ckpt_every_tokens / tps) == 0  # a checkpoint step
    assert main.init_state == "runs/e20/confirm/marks/step15260-250M"
    assert br.init_state == "runs/e24/main/marks/step27468-450M"
    assert all(schedule_lr(main, s, n_main, tps) == schedule_lr(src, s, n_src, tps) for s in range(15260))
    assert wsd_decay_start(br, n_br, tps) == mark and n_br - mark == 3052
    assert all(schedule_lr(br, s, n_br, tps) == schedule_lr(main, s, n_main, tps) for s in range(mark))
