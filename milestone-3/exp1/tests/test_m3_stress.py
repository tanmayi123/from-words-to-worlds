"""The stress benchmark's rules and analysis (scripts/m3_stress.py) on hand-made detections (CPU, no model)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m3_stress as st  # noqa: E402

# the hand-made detections the Milestone 2 notebook checks its rules on
D = [{"label": "dog", "score": .9, "box": [10, 200, 110, 300]}, {"label": "cat", "score": .8, "box": [300, 210, 400, 310]},
     {"label": "dog", "score": .7, "box": [150, 200, 220, 300]}]


def test_the_notebooks_own_checks():
    assert st.score_multi(D, ["dog", "cat", "bus"])["pass"] == 0 and st.score_multi(D, ["dog", "cat"])["pass"] == 1
    assert st.score_count(D, "dog", 2)["pass"] == 1 and st.score_count(D, "dog", 3)["off_by_one"] == 1
    assert st.score_spatial(D, "dog", "cat", "left")["pass"] == 1 and st.score_spatial(D, "dog", "cat", "right")["pass"] == 0
    assert st.score_spatial(D, "dog", "bus", "left")["both_present"] == 0
    assert st.colour_verdict("red", "blue", "red", "blue") == "correct"
    assert st.colour_verdict("blue", "red", "red", "blue") == "swapped"


def test_multi_object_pass_and_fail():
    ok = st.score_image("multi_object", ["dog", "cat"], {"present": ["dog", "cat"]}, D)
    bad = st.score_image("multi_object", ["dog", "cat", "bus"], {"present": ["dog", "cat", "bus"]}, D)
    assert ok == {"pass": 1.0, "objects_found": 1.0}
    assert bad["pass"] == 0.0 and bad["objects_found"] == pytest.approx(2 / 3)


def test_counting_pass_and_fail():
    ok = st.score_image("counting", ["dog"], {"count": {"dog": 2}}, D)
    near = st.score_image("counting", ["dog"], {"count": {"dog": 3}}, D)
    none = st.score_image("counting", ["bus"], {"count": {"bus": 4}}, D)
    assert ok == {"pass": 1.0, "off_by_one": 1.0, "present": 1.0, "counted": 2}
    assert near == {"pass": 0.0, "off_by_one": 1.0, "present": 1.0, "counted": 2}
    assert none == {"pass": 0.0, "off_by_one": 0.0, "present": 0.0, "counted": 0}


def test_spatial_pass_and_fail():
    e = {"first": "dog", "second": "cat"}
    assert st.score_image("spatial", ["dog", "cat"], {**e, "relation": "left"}, D) == {"pass": 1.0, "both_present": 1.0}
    assert st.score_image("spatial", ["dog", "cat"], {**e, "relation": "right"}, D) == {"pass": 0.0, "both_present": 1.0}
    # the best boxes' centres are 10 pixels apart in height, inside the margin of 0.05 x 512
    assert st.score_image("spatial", ["dog", "cat"], {**e, "relation": "above"}, D)["pass"] == 0.0
    assert st.score_image("spatial", ["dog", "bus"], {"first": "dog", "second": "bus", "relation": "left"}, D) == \
        {"pass": 0.0, "both_present": 0.0}


def test_spatial_uses_the_highest_scoring_box():
    dets = [{"label": "dog", "score": .6, "box": [400, 0, 500, 100]}, {"label": "dog", "score": .9, "box": [0, 0, 100, 100]},
            {"label": "cat", "score": .8, "box": [200, 0, 300, 100]}]
    assert st.score_spatial(dets, "dog", "cat", "left")["pass"] == 1.0


def test_colour_binding_pass_and_fail():
    e = {"colour": {"dog": "red", "cat": "blue"}}
    seen = []

    def reader(colours):
        def read(box, obj):
            seen.append((obj, box))
            return colours[obj]
        return read

    ok = st.score_image("colour_binding", ["dog", "cat"], e, D, read_colour=reader({"dog": "red", "cat": "blue"}))
    assert ok == {"pass": 1.0, "swapped": 0.0, "both_present": 1.0, "verdict": "correct", "colours_seen": "red/blue"}
    assert seen == [("dog", [10, 200, 110, 300]), ("cat", [300, 210, 400, 310])]      # each object's best box
    sw = st.score_image("colour_binding", ["dog", "cat"], e, D, read_colour=reader({"dog": "blue", "cat": "red"}))
    assert (sw["pass"], sw["swapped"], sw["verdict"]) == (0.0, 1.0, "swapped")
    other = st.score_image("colour_binding", ["dog", "cat"], e, D, read_colour=reader({"dog": "red", "cat": "green"}))
    assert (other["pass"], other["swapped"], other["both_present"], other["verdict"]) == (0.0, 0.0, 1.0, "other")
    miss = st.score_image("colour_binding", ["dog", "bus"], {"colour": {"dog": "red", "bus": "blue"}}, D,
                          read_colour=reader({"dog": "red"}))
    assert miss == {"pass": 0.0, "swapped": 0.0, "both_present": 0.0, "verdict": "missing", "colours_seen": "red/None"}


def test_colour_crop_is_padded_and_clipped():
    assert st.crop_box([100, 100, 200, 150], 512, 512) == (90, 90, 210, 160)
    assert st.crop_box([0, 0, 512, 100], 512, 512) == (0, 0, 512, 151.2)


def test_word_order_pass_and_fail():
    first = st.score_image("word_order", ["dog", "cat"], {"subject": "dog", "object": "cat", "verb": "chasing"}, D)
    assert np.isnan(first["pass"]) and first["both_present"] == 1.0
    assert st.score_image("word_order", ["dog", "bus"], {}, D)["both_present"] == 0.0
    assert st.word_order_verdict(0.31, 0.29) == {"pass": 1.0, "margin": pytest.approx(0.02)}
    assert st.word_order_verdict(0.29, 0.31)["pass"] == 0.0
    assert st.word_order_verdict(0.30, 0.30)["pass"] == 0.0          # a tie is not a pass


def test_three_way_split():
    assert st.three_way("counting", {"pass": 1.0, "present": 1.0}) == "correct"
    assert st.three_way("counting", {"pass": 0.0, "present": 1.0}) == "wrong"
    assert st.three_way("counting", {"pass": 0.0, "present": 0.0}) == "not_drawn"
    assert st.three_way("spatial", {"pass": 0.0, "both_present": 1.0}) == "wrong"
    assert st.three_way("colour_binding", {"pass": 0.0, "both_present": 0.0}) == "not_drawn"
    assert st.three_way("multi_object", {"pass": 0.0}) == "not_drawn"
    assert st.three_way("word_order", {"pass": 1.0, "both_present": 1.0}) == "unjudged"
    assert st.three_way("word_order", {"pass": 1.0, "both_present": 0.0}) == "not_drawn"


def test_limit_takes_prompts_in_turn_from_the_families():
    fams = ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    assert st.limit_rows(fams, None) == list(range(9))
    assert st.limit_rows(fams, 3) == [0, 3, 6]
    assert st.limit_rows(fams, 5) == [0, 1, 3, 4, 6]
    assert st.limit_rows(fams, 50) == list(range(9))


def test_bootstrap_keeps_a_prompts_seeds_together():
    # two prompts, three seeds each: one always passes, one never does
    df = pd.DataFrame({"prompt_id": ["p"] * 3 + ["q"] * 3, "seed_id": [0, 1, 2] * 2, "pass": [1.0] * 3 + [0.0] * 3})
    r = st.mean_over_prompts(df, "pass")
    assert (r["value"], r["lo"], r["hi"], r["prompts"]) == (0.5, 0.0, 1.0, 2)
    v = st.per_prompt_mean(df, "pass")
    idx = np.random.default_rng(st.BOOT_SEED).integers(0, 2, (st.N_BOOT, 2))
    assert set(np.unique(v.values[idx].mean(1))) == {0.0, 0.5, 1.0}      # whole prompts only, never single images
    s = st.share_of_images(df, df["pass"] == 1)
    assert (s["value"], s["lo"], s["hi"]) == (0.5, 0.0, 1.0)


def test_pass_rate_is_the_mean_of_prompt_means():
    # a blacked-out image is left out, so prompt p has two images and q has three
    df = pd.DataFrame({"prompt_id": ["p", "p", "q", "q", "q"], "seed_id": [0, 1, 0, 1, 2], "pass": [1, 1, 1, 0, 0]})
    assert st.mean_over_prompts(df, "pass")["value"] == pytest.approx((1 + 1 / 3) / 2)
    assert st.share_of_images(df, df["pass"] == 1)["value"] == pytest.approx(3 / 5)


def test_paired_difference_uses_only_shared_images():
    a = pd.DataFrame({"prompt_id": ["p", "p", "q"], "seed_id": [0, 1, 0], "pass": [1.0, 1.0, 0.0]})
    b = pd.DataFrame({"prompt_id": ["p", "q", "q"], "seed_id": [0, 0, 1], "pass": [0.0, 0.0, 1.0]})
    d = st.paired_difference(a, b, "pass")
    assert d["pairs"] == 2 and d["prompts"] == 2 and d["value"] == pytest.approx(0.5)


def test_generate_command_follows_the_task():
    cmd = st.generate_command(st.parse(["generate", "--model", "clip"]))
    assert cmd[1].endswith("m3_generate.py") and "--name" not in cmd
    for a, b in (("--model", "clip"), ("--split", "stress_prompts"), ("--owner", "Santhosh"), ("--axis", "m3 stress prompts"),
                 ("--notes", "M2 stress benchmark under the protocol")):
        assert cmd[cmd.index(a) + 1] == b
    i = cmd.index("--seed-ids")
    assert cmd[i + 1:i + 4] == ["0", "1", "2"]
    assert Path(cmd[cmd.index("--out") + 1]).parts[-3:] == ("data", "m3_stress", "clip")
    bert = st.generate_command(st.parse(["generate", "--model", "data/connectors/bert", "--name", "bert"]), rows=(40, 200))
    assert bert[bert.index("--name") + 1] == "bert" and Path(bert[bert.index("--out") + 1]).name == "bert"
    assert bert[bert.index("--shard") + 1] == "40" and bert[bert.index("--of") + 1] == "200"
