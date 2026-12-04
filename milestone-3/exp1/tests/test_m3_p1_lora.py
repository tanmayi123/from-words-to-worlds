"""E5 helpers (scripts/m3_p1_lora.py) on hand-made tables (CPU, no model)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m3_p1_lora as e5  # noqa: E402


def test_prompts_and_controls():
    assert e5.lora_prompt(0, "candle") == "a photo of sks candle"
    assert e5.control_prompt(0, "candle") == "a photo of candle"
    assert e5.control_prompt(4, "table fan") == "a photo of table fan next to a cup"
    assert all("sks" not in e5.control_prompt(p, "smartwatch") for p in range(len(e5.PROMPTS)))


def test_seed_rule_pairs_lora_and_control():
    assert e5.seed_for(0, 0) == 0 and e5.seed_for(3, 4) == 300004 and e5.seed_for(9, 2) == 900002
    seeds = {e5.seed_for(s, p) for s in e5.SEED_IDS for p in range(len(e5.PROMPTS))}
    assert len(seeds) == len(e5.SEED_IDS) * len(e5.PROMPTS)


def test_trainer_arguments_follow_the_task():
    a = e5.trainer_args("OBJ046")
    get = lambda k: a[a.index(k) + 1]
    assert get("--instance_prompt") == "a photo of sks smartwatch"
    assert (get("--resolution"), get("--rank"), get("--max_train_steps")) == ("512", "8", "800")
    assert (get("--learning_rate"), get("--train_batch_size"), get("--seed")) == ("0.0001", "1", "0")
    assert get("--mixed_precision") == "fp16" and "--gradient_checkpointing" in a
    assert "--with_prior_preservation" not in a and "--push_to_hub" not in a


def _per():
    rows = []
    for kind in ("lora", "control"):
        for s in range(4):
            rows.append({"object": "OBJ037", "kind": kind, "prompt_no": 0, "seed_id": s, "name": "candle",
                         "flagged": int(kind == "lora" and s == 3),
                         "recognized": int(kind == "lora" or s == 0)})
    return pd.DataFrame(rows)


def test_pairs_drop_blacked_out_pictures_on_either_side():
    t = e5.pairs_table(_per())
    assert sorted(t.seed_id) == [0, 1, 2]                     # seed_id 3's LoRA picture is blacked out
    r = e5.paired(t.recognized_lora, t.recognized_control)
    assert r["n_pairs"] == 3 and r["lora"] == 1.0 and r["control"] == pytest.approx(1 / 3, abs=1e-4)
    assert r["difference"] == pytest.approx(2 / 3, abs=1e-4) and r["ci95"][0] <= r["difference"] <= r["ci95"][1]
