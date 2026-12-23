"""Tests for the Phase 2 trainer on a tiny random Qwen2 and tiny shards (CPU, seconds)."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

from tercel.data.fim import DOC_START, LOSS, REAL, Example
from tercel.data.pack import ShardWriter
from tercel.train.data import IGNORE, RowOrder, l2r_label_mask, row_arrays, stack_rows
from tercel.train.finetune import Config, Trainer, export_hf_checked, lr_at

VOCAB = 128
SEQ = 64


def tiny_model(seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      tie_word_embeddings=True, rms_norm_eps=1e-6)
    return Qwen2ForCausalLM(cfg).float()


def write_split(d: Path, n_examples: int, seed: int) -> None:
    """Learnable toy data: FIM-like examples (prompt, then a LOSS span that repeats the prompt's last tokens)
    and L2R examples (an arithmetic sequence mod VOCAB)."""
    rng = random.Random(seed)
    w = ShardWriter(d, "b000", SEQ, pad_id=0, seqs_per_shard=8)
    for i in range(n_examples):
        if i % 4 == 3:
            a, s, n = rng.randrange(VOCAB), rng.randrange(1, 5), rng.randrange(8, 24)
            w.add(Example([(a + s * k) % VOCAB for k in range(n)], 0), {"kind": "l2r"})
        else:
            p = [rng.randrange(3, VOCAB) for _ in range(rng.randrange(6, 16))]
            mid = p[-4:]
            w.add(Example(p + [1] + mid + [2], len(p) + 1), {"kind": "fim"})
    w.close()


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    tiny_model().save_pretrained(tmp_path / "base")
    write_split(tmp_path / "train", 400, seed=1)
    write_split(tmp_path / "val", 60, seed=2)
    return tmp_path


def cfg_for(root: Path, out: str, **kw) -> Config:
    base = dict(name=out, out_dir=out, model=str(root / "base"), train_split="train", val_split="val", seed=0,
                lr=3e-3, warmup_steps=3, total_tokens=SEQ * 2 * 2 * 12, micro_batch=2, grad_accum=2,
                ckpt_every_tokens=SEQ * 2 * 2 * 5, device="cpu", val_micro_batch=3)
    base.update(kw)
    return Config(**base)


def jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


# --------------------------------------------------------------------------- data


def test_row_arrays_targets_positions():
    # doc A: FIM, prompt 3 tokens, middle+end 2 tokens (LOSS); doc B: L2R, 3 tokens; then 2 pads
    toks = np.array([10, 11, 12, 13, 14, 20, 21, 22, 0, 0], dtype=np.uint32)
    f = np.array([REAL | DOC_START, REAL, REAL, REAL | LOSS, REAL | LOSS,
                  REAL | LOSS | DOC_START, REAL | LOSS, REAL | LOSS, 0, 0], dtype=np.uint8)
    ids, pos, lab = row_arrays(toks, f)
    assert ids.tolist() == toks.tolist()
    assert pos.tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    # position 2 predicts 13, 3 predicts 14; 4 must not predict B's first token; B: 5->21, 6->22
    assert lab.tolist() == [IGNORE, IGNORE, 13, 14, IGNORE, 21, 22, IGNORE, IGNORE, IGNORE]
    # only meaningful at target positions: A's targets (2, 3) are FIM, B's (5, 6) are L2R
    assert l2r_label_mask(f)[lab != IGNORE].tolist() == [False, False, True, True]


def test_row_order_resumable():
    a = RowOrder(17, seed=5)
    full = a.take(40)
    b = RowOrder(17, seed=5)
    first = b.take(13)
    st = b.state()
    c = RowOrder(st["n"], st["seed"], st["epoch"], st["pos"])
    assert first + c.take(27) == full
    assert sorted(full[:17]) == list(range(17)) and sorted(full[17:34]) == list(range(17))
    assert full[:17] != full[17:34]  # reshuffled per epoch


def test_packed_attention_reset_matches_separate_docs():
    m = tiny_model().eval()
    a = torch.randint(0, VOCAB, (1, 9))
    b = torch.randint(0, VOCAB, (1, 7))
    packed = torch.cat([a, b], 1)
    pos = torch.cat([torch.arange(9), torch.arange(7)]).unsqueeze(0)
    with torch.no_grad():
        hp = m.model(input_ids=packed, position_ids=pos, attention_mask=None, use_cache=False).last_hidden_state
        ha = m.model(input_ids=a, use_cache=False).last_hidden_state
        hb = m.model(input_ids=b, use_cache=False).last_hidden_state
        hx = m.model(input_ids=packed, use_cache=False).last_hidden_state  # no reset: B would see A
    torch.testing.assert_close(hp[:, :9], ha, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hp[:, 9:], hb, rtol=1e-5, atol=1e-5)
    assert not torch.allclose(hx[:, 9:], hb, atol=1e-3)


def test_lr_schedule():
    c = Config(name="x", out_dir="x", lr=1e-4, warmup_steps=10, min_lr_ratio=0.1)
    assert lr_at(c, 0, 100) == pytest.approx(1e-5)
    assert lr_at(c, 9, 100) == pytest.approx(1e-4)
    assert lr_at(c, 10, 100) == pytest.approx(1e-4)
    assert lr_at(c, 55, 100) == pytest.approx(0.55e-4)
    assert lr_at(c, 100, 100) == pytest.approx(1e-5)
    xs = [lr_at(c, s, 100) for s in range(10, 101)]
    assert all(x >= y for x, y in zip(xs, xs[1:]))


# --------------------------------------------------------------------------- trainer


def test_training_decreases_loss(root: Path):
    tr = Trainer(cfg_for(root, "run", lr=1e-2, total_tokens=SEQ * 4 * 40, ckpt_every_tokens=SEQ * 4 * 15), root=root)
    assert tr.run() == "ok"
    rec = jsonl(root / "run" / "train.jsonl")
    val = jsonl(root / "run" / "val.jsonl")
    assert len(rec) == tr.total_steps == 40
    assert np.mean([r["loss"] for r in rec[-3:]]) < 0.9 * np.mean([r["loss"] for r in rec[:3]])
    assert val[0]["step"] == 0 and val[-1]["step"] == 40
    assert val[-1]["val_ce_all"] < val[0]["val_ce_all"]
    assert val[-1]["val_n_fim"] > 0 and val[-1]["val_n_l2r"] > 0
    assert val[-1]["val_n_all"] == val[-1]["val_n_fim"] + val[-1]["val_n_l2r"]
    exports = jsonl(root / "run" / "exports.jsonl")
    assert [e["step"] for e in exports] == [15, 30, 40]  # every 15 steps and at the end
    assert all(e["double_checked"] for e in exports)


def test_checkpoint_resume_reproduces_exactly(root: Path):
    full = Trainer(cfg_for(root, "full"), root=root)
    full.run()
    # same config, split into segments ending at steps 3 and 8, each in a fresh Trainer
    for until in (3 * SEQ * 4, 8 * SEQ * 4, 0):
        seg = Trainer(cfg_for(root, "seg"), root=root)
        seg.run(until_tokens=until)
    assert seg.step == full.step == 12
    sa, sb = full.model.state_dict(), seg.model.state_dict()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    la = [(r["step"], r["loss"], r["grad_norm"], r["lr"]) for r in jsonl(root / "full" / "train.jsonl")]
    lb = [(r["step"], r["loss"], r["grad_norm"], r["lr"]) for r in jsonl(root / "seg" / "train.jsonl")]
    assert la == lb
    # the final exports are byte-identical
    ea, eb = jsonl(root / "full" / "exports.jsonl")[-1], jsonl(root / "seg" / "exports.jsonl")[-1]
    assert ea["model_sha256"] == eb["model_sha256"]


def test_resume_refuses_other_config(root: Path):
    Trainer(cfg_for(root, "r"), root=root).run(until_tokens=2 * SEQ * 4)
    with pytest.raises(SystemExit):
        Trainer(cfg_for(root, "r", lr=1e-3), root=root)


def test_export_is_bf16_and_deterministic(root: Path, tmp_path: Path):
    m = tiny_model(3)
    sha = export_hf_checked(m, root / "base", tmp_path / "exp")
    sd = load_file(tmp_path / "exp" / "model.safetensors")
    assert "lm_head.weight" not in sd  # tied, as in the stock checkpoint
    for k, v in m.state_dict().items():
        if k != "lm_head.weight":
            assert sd[k].dtype == torch.bfloat16 and torch.equal(sd[k], v.to(torch.bfloat16)), k
    sums = dict(reversed(l.split()) for l in (tmp_path / "exp" / "SHA256SUMS").read_text().splitlines())
    assert sums["model.safetensors"] == sha and "config.json" in sums
    assert not (tmp_path / "exp.check").exists()
    shutil.rmtree(tmp_path / "exp")
    assert export_hf_checked(m, root / "base", tmp_path / "exp") == sha
    # the export loads back as a model with the same bf16 weights
    back = Qwen2ForCausalLM.from_pretrained(tmp_path / "exp", dtype=torch.float32)
    assert torch.equal(back.model.embed_tokens.weight, m.model.embed_tokens.weight.to(torch.bfloat16).float())


def test_stack_rows_from_shards(root: Path):
    from tercel.train.data import ShardRows

    rows = ShardRows(root / "train")
    b = stack_rows([rows.row(0), rows.row(1)])
    assert b.input_ids.shape == (2, SEQ) and b.n_targets() > 0
    assert (b.position_ids[:, 0] == 0).all()
