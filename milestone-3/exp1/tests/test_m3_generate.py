"""Tests for m3_generate.py on the CPU, with a tiny random Stable Diffusion and a tiny encoder.

They check the parts that can break silently: the protocol check, the connector path through the
pipeline (same seed, same picture), shards that cover a split exactly once, resuming, and a log
that keeps one row per picture. Run:  python -m pytest -q test_m3_generate.py
Needs: torch, diffusers 0.42.1, transformers, pandas, pytest, and the group's protocol and splits
(set M3_PROTOCOL and M3_SPLITS, or keep milestone-2/protocol and milestone-2/splits beside this file).
"""
import csv
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "scripts")]     # beside this file, or the project's scripts/
import m3_generate as g  # noqa: E402


def first_existing(env, *candidates):
    if os.environ.get(env):
        return Path(os.environ[env])
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


# the group repo's layout, or this project's (src/w2w holds the same protocol file, Results/m2_splits the splits)
PROTOCOL = first_existing("M3_PROTOCOL", HERE / "milestone-2" / "protocol", HERE.parent / "src" / "w2w")
SPLITS = first_existing("M3_SPLITS", HERE / "milestone-2" / "splits", HERE.parent / "Results" / "m2_splits")


@pytest.fixture(scope="module")
def m2():
    return g.load_protocol(PROTOCOL)


@pytest.fixture(scope="module")
def tiny_pipe(m2):
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    torch.manual_seed(0)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
                                block_out_channels=(32, 64), down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                                up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), cross_attention_dim=768,
                                attention_head_dim=8, norm_num_groups=8)
    vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * 2,
                        up_block_types=("UpDecoderBlock2D",) * 2, block_out_channels=(16, 32), latent_channels=4,
                        norm_num_groups=8, sample_size=16)
    sch = DDIMScheduler.from_config(m2.sd15_scheduler_config())
    pipe = StableDiffusionPipeline(vae=vae, text_encoder=None, tokenizer=None, unet=unet, scheduler=sch,
                                   safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@pytest.fixture(scope="module")
def tiny_text(tmp_path_factory):
    from transformers import BertConfig, BertModel, BertTokenizer
    d = tmp_path_factory.mktemp("vocab")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "cat", "dog", "on", "the", "man", "with", "bench",
             "table", "of", "and", "in", "is", "sitting", "photo", "two", "red", "car", "street", "people"]
    (d / "vocab.txt").write_text("\n".join(words))
    tok = BertTokenizer(str(d / "vocab.txt"))
    torch.manual_seed(1)
    enc = BertModel(BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                               intermediate_size=64)).eval()
    net = g.connector_class()(32, layers=1, heads=4).eval()
    return g.ConnectorText(tok, enc, net, torch.zeros(77, 768), torch.ones(77, 768), "cpu")


def args_for(out, **kw):
    a = dict(model="connectors/bert", name="bert", split="eval_2000", seed_ids=[0, 1], guidance=7.5, sampler="ddim",
             schedule="leading", steps=3, shard=0, of=1, first=4, owner="Test", axis="test", out=str(out),
             protocol=str(PROTOCOL), splits_dir=str(SPLITS), device="cpu", every=0, notes="")
    a.update(kw)
    return SimpleNamespace(**a)


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_protocol_is_the_groups(m2):
    assert m2.protocol_sha() == g.PROTOCOL_SHA


def test_protocol_mismatch_is_refused(tmp_path):
    (tmp_path / "m2_protocol.py").write_text("x = 1\n")
    with pytest.raises(SystemExit):
        g.load_protocol(tmp_path)


def test_config_ids(m2):
    gen = m2.GenConfig()
    assert g.ModelConfig(gen, "clip").config_id == "ddim-leading-s30-g7.5"
    assert g.ModelConfig(gen, "bert").config_id == "bert-ddim-leading-s30-g7.5"
    assert g.ModelConfig(gen, "bert").unet_calls == 30


def test_encoder_kinds():
    assert g.encoder_kind("t5-base") == "t5"
    assert g.encoder_kind("google/t5-v1_1-base") == "t5"
    assert g.encoder_kind("sd-clip") == "clip"
    assert g.encoder_kind("bert-base-uncased") == "auto"


def test_shards_cover_each_row_once(m2):
    items = m2.load_split("eval_2000", root=SPLITS)
    seen = []
    for k in range(3):
        part, (lo, hi) = g.shard_rows(items, k, 3)
        assert len(part) == hi - lo
        seen += list(part.caption_idx)
    assert sorted(seen) == sorted(items.caption_idx) and len(seen) == len(set(seen)) == 2000


def test_connector_states_shape(tiny_text):
    s = tiny_text.states(["a cat on a bench", ""])
    assert tuple(s.shape) == (2, 77, 768) and s.dtype == torch.float16


def test_same_seed_same_picture(m2, tiny_pipe, tiny_text):
    pe, ne = tiny_text.states(["a cat on a bench"]), tiny_text.states([""])
    gen = m2.GenConfig("ddim", "leading", 3, 7.5)
    a, _, _ = g.generate_embeds(m2, tiny_pipe, pe.float(), ne.float(), gen, 1234)
    b, _, _ = g.generate_embeds(m2, tiny_pipe, pe.float(), ne.float(), gen, 1234)
    c, _, _ = g.generate_embeds(m2, tiny_pipe, pe.float(), ne.float(), gen, 1235)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(c))


def test_dpm_solver_runs(m2, tiny_pipe, tiny_text):
    pe, ne = tiny_text.states(["two dogs"]).float(), tiny_text.states([""]).float()
    img, flagged, dt = g.generate_embeds(m2, tiny_pipe, pe, ne, m2.GenConfig("dpmpp2m", "leading", 4, 3.0), 7)
    assert img.size == (16, 16) and flagged is False and dt > 0


class FloatText:
    """The tiny pipeline runs in float32 on the CPU; the real one runs in float16 on a GPU."""

    def __init__(self, t):
        self.t = t

    def states(self, texts):
        return self.t.states(texts).float()


def test_run_resume_and_log(m2, tiny_pipe, tiny_text, tmp_path):
    out = tmp_path / "run"
    row = g.run(args_for(out), pipe=tiny_pipe, text=FloatText(tiny_text), m2=m2)
    assert int(row["n_images"]) == 8
    files = sorted((out / "images" / "eval_2000" / "bert-ddim-leading-s3-g7.5").glob("*.png"))
    assert len(files) == 8 and not list(out.rglob("*.tmp.png"))
    rows = read_rows(out / "images.csv")
    assert len(rows) == 8 and {r["seed_id"] for r in rows} == {"0", "1"}
    first = int(rows[0]["key"])
    assert int(rows[0]["seed"]) == m2.seed_for(first, int(rows[0]["seed_id"]))
    # resume: nothing new, log unchanged
    row = g.run(args_for(out), pipe=tiny_pipe, text=FloatText(tiny_text), m2=m2)
    assert int(row["n_images"]) == 8 and len(read_rows(out / "images.csv")) == 8
    runs = read_rows(out / "runs.csv")
    assert len(runs) == 1 and runs[0]["config_id"] == "bert-ddim-leading-s3-g7.5"
    assert runs[0]["protocol_sha"] == g.PROTOCOL_SHA


def test_tidy_log(m2, tiny_pipe, tiny_text, tmp_path):
    out = tmp_path / "run"
    g.run(args_for(out, first=2, seed_ids=[0]), pipe=tiny_pipe, text=FloatText(tiny_text), m2=m2)
    rows = read_rows(out / "images.csv")
    # a repeated row and a row whose picture is gone, as a stopped run could leave them
    with open(out / "images.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=m2.IMAGE_COLUMNS, lineterminator="\n")
        w.writerow(rows[0])
    gone = out / "images" / rows[1]["file"]
    gone.unlink()
    assert g.tidy_log(m2, out) == 2
    left = read_rows(out / "images.csv")
    assert len(left) == 1 and left[0]["key"] == rows[0]["key"]
    # the resumed run remakes the missing picture and logs it once
    g.run(args_for(out, first=2, seed_ids=[0]), pipe=tiny_pipe, text=FloatText(tiny_text), m2=m2)
    assert len(read_rows(out / "images.csv")) == 2 and gone.exists()


def test_shards_write_separate_logs(m2, tiny_pipe, tiny_text, tmp_path):
    a = g.run(args_for(tmp_path / "s0", shard=0, of=2, seed_ids=[0]), pipe=tiny_pipe, text=FloatText(tiny_text), m2=m2)
    b = g.run(args_for(tmp_path / "s1", shard=1, of=2, seed_ids=[0]), pipe=tiny_pipe, text=FloatText(tiny_text), m2=m2)
    ka = {r["key"] for r in read_rows(tmp_path / "s0" / "images.csv")}
    kb = {r["key"] for r in read_rows(tmp_path / "s1" / "images.csv")}
    assert ka and kb and not ka & kb and int(a["n_images"]) + int(b["n_images"]) == 4


def test_connector_needs_a_name(m2, tiny_pipe, tiny_text, tmp_path):
    with pytest.raises(SystemExit):
        g.run(args_for(tmp_path / "x", name=None), pipe=tiny_pipe, text=FloatText(tiny_text), m2=m2)
