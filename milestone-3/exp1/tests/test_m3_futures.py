"""Possible futures (scripts/m3_futures.py) on hand-made tables (CPU, no image model)."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m3_futures as mf  # noqa: E402


# ------------------------------------------------------------------ the noise seed rule

def test_noise_seed_rule():
    assert mf.noise_seed(3, 15, 4, 2) == 9300015042
    assert mf.noise_seed(5, 99999, 12, 5) == 9599999125
    keys = list(itertools.product((3, 4, 5), (0, 7, 15, 150, 1234, 99999), mf.AT, range(mf.N_FUTURES)))
    seeds = [mf.noise_seed(*k) for k in keys]
    assert len(set(seeds)) == len(keys)
    for bad in ((10, 15, 4, 2), (3, 100000, 4, 2), (3, 15, 100, 2), (3, 15, 4, 10), (3, -1, 4, 2)):
        with pytest.raises(ValueError):
            mf.noise_seed(*bad)


# ------------------------------------------------------------------ select

def test_control_quota_follows_the_failing_distribution():
    q = mf.control_quota({1: 63, 2: 88, 3: 32, 4: 1}, 100)
    assert q == {1: 34, 2: 48, 3: 17, 4: 1} and sum(q.values()) == 100
    assert mf.control_quota({1: 1, 2: 1}, 3) == {1: 2, 2: 1}      # a tied remainder goes to fewer objects


def _paintings():
    rows, cap = [], 0
    def add(n, k, missing, flagged=0):
        nonlocal cap
        for _ in range(k):
            rows.append({"seed_id": 3 + cap % 3, "caption_idx": cap, "flagged": flagged, "n_objects": n,
                         "n_missing": missing, "caption": f"caption {cap}"})
            cap += 1
    add(1, 6, 1)          # failing: 6 with one object, 3 with two, 1 with three
    add(2, 3, 1)
    add(3, 1, 2)
    add(1, 2, 1, flagged=1)   # blacked out: never selected
    add(1, 30, 0)         # possible controls
    add(2, 20, 0)
    add(3, 5, 0)
    add(2, 4, 0, flagged=1)
    return pd.DataFrame(rows)


def test_select_picks_controls_with_the_right_counts():
    p = _paintings()
    sel = mf.choose(p, n_controls=20, seed=0)
    f, c = sel[sel.group == "failing"], sel[sel.group == "control"]
    assert len(f) == 10 and (f.flagged == 0).all() and (f.n_missing > 0).all()
    assert c.n_objects.value_counts().to_dict() == mf.control_quota({1: 6, 2: 3, 3: 1}, 20) == {1: 12, 2: 6, 3: 2}
    assert (c.n_missing == 0).all() and (c.flagged == 0).all()
    assert not sel.duplicated(mf.PAINT_KEY).any()
    again = mf.choose(p, n_controls=20, seed=0)
    pd.testing.assert_frame_equal(sel, again)
    assert list(sel.columns[:2]) == mf.PAINT_KEY and sel.equals(sel.sort_values(mf.PAINT_KEY).reset_index(drop=True))
    with pytest.raises(ValueError):
        mf.choose(p, n_controls=200, seed=0)                     # not enough possible controls


def test_keep_complete_leaves_paintings_beyond_the_limit(tmp_path):
    path = tmp_path / "judges.csv"
    rows = [{"seed_id": 3, "caption_idx": 1, "x": i} for i in range(5)] + \
           [{"seed_id": 3, "caption_idx": 2, "x": i} for i in range(3)] + \
           [{"seed_id": 4, "caption_idx": 9, "x": i} for i in range(2)]
    pd.DataFrame(rows).to_csv(path, index=False)
    good = mf.keep_complete(path, {(3, 1): 5, (3, 2): 4}, ["seed_id", "caption_idx", "x"])
    assert good == {(3, 1)}
    d = pd.read_csv(path)
    assert d.groupby(["seed_id", "caption_idx"]).size().to_dict() == {(3, 1): 5, (4, 9): 2}


# ------------------------------------------------------------------ analyze

def test_holm():
    adj = mf.holm({"H1": 0.01, "H2": 0.04, "H3": 0.03})
    assert adj == pytest.approx({"H1": 0.03, "H2": 0.06, "H3": 0.06})
    assert mf.holm({"H1": 0.5, "H2": float("nan"), "H3": 0.001})["H2"] == 1.0


def test_d_values():
    q = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 1, 0], [0.5, 0.5, 0.5, 0.5]], dtype=float)
    c = np.array([2, 6, 12, 1, 7])
    assert mf.d_values(q, c) == pytest.approx([1.0, 0.5, 1.0, 1 / 3, 0.0])


def _tables(q_of, commit=(2, 6, 10), n=36, fix_of=None, kept_of=None):
    """n missing objects (one per failing painting and caption), classes a and b, commit steps cycling
    through `commit`; 12 control paintings with one found object each, always present."""
    obj, fut = [], []
    for i in range(n):
        c = commit[i % len(commit)]
        row = {"seed_id": 3, "caption_idx": i, "category": "ab"[i % 2], "word_start": 0, "group": "failing",
               "missing": 1, "commit_08": c}
        row.update({col: q_of(a, c) for a, col in zip(mf.AT, mf.Q_COLS)})
        obj.append(row)
        for a in mf.AT:
            for f in range(mf.N_FUTURES):
                fut.append({"seed_id": 3, "caption_idx": i, "group": "failing", "at": a, "future": f,
                            "fix": (fix_of or (lambda a, c: q_of(a, c) > 0.5))(a, c),
                            "all_found": (fix_of or (lambda a, c: q_of(a, c) > 0.5))(a, c),
                            "kept": (kept_of or (lambda a: a >= 8))(a)})
    for i in range(n, n + 12):
        row = {"seed_id": 4, "caption_idx": i, "category": "c", "word_start": 1, "group": "control", "missing": 0,
               "commit_08": 5}
        row.update({col: 1.0 for col in mf.Q_COLS})
        obj.append(row)
        for a in mf.AT:
            for f in range(mf.N_FUTURES):
                fut.append({"seed_id": 4, "caption_idx": i, "group": "control", "at": a, "future": f, "fix": np.nan,
                            "all_found": True, "kept": a >= 4})
    return pd.DataFrame(obj), pd.DataFrame(fut)


def test_analyze_q_dropping_at_the_commit_step():
    obj, fut = _tables(lambda a, c: 1.0 if a < c else 0.0)
    s, curves, aligned = mf.analyze_tables(obj, fut, n_boot=300, n_shuffle=500)
    assert s["H2"]["estimate"] == pytest.approx(1.0) and s["H2"]["n_objects"] == 36
    assert s["H2"]["p_placebo"] < 0.05
    assert s["H2"]["placebo_mean"] < 0.9
    assert s["H1"]["estimate"] == pytest.approx(1.0) and s["H1"]["p_one_sided"] == 0
    assert s["H4"]["estimate"] == pytest.approx(1.0) and s["H4"]["n_objects"] == 12
    # fix = q > 0.5, kept from step 8 on: fix-and-keep is 1 after 8 steps only where c = 10, never from 0
    assert s["H3"]["a"]["estimate"] == pytest.approx(1 / 3, abs=1e-4)         # summaries keep 4 decimals
    assert s["H3"]["b"]["estimate"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["H3"]["b"]["p"] == 1.0 and s["H3"]["reading"] == "NOT_SUPPORTED"
    assert s["H1"]["reading"] == "SUPPORTED" and s["H2"]["reading"] == "SUPPORTED"
    al = curves[curves.x_kind == "rewind point minus commit step"]
    assert (al[al.x < 0]["mean"] == 1).all() and (al[al.x >= 0]["mean"] == 0).all()
    side = curves[curves.x_kind == "rewind point"]
    assert set(side.group) == {"failing", "control"}
    rows = curves[curves.unit == "painting"]                    # 4 failing and 2 control rates at 4 rewind points
    assert len(rows) == 24 and (rows.n > 0).all()
    kept = rows[(rows.series == "kept rate") & (rows.group == "control")].set_index("x")["mean"]
    assert kept.to_dict() == {0: 0.0, 4: 1.0, 8: 1.0, 12: 1.0}
    fixed = rows[(rows.series == "fix rate") & (rows.group == "failing")].set_index("x")["mean"]
    assert fixed.to_dict() == pytest.approx({0: 1.0, 4: 2 / 3, 8: 1 / 3, 12: 0.0}, abs=1e-4)


def test_analyze_q_that_never_changes():
    obj, fut = _tables(lambda a, c: 0.5)
    s, _, _ = mf.analyze_tables(obj, fut, n_boot=300, n_shuffle=200)
    assert s["H2"]["estimate"] == pytest.approx(0.0)
    assert s["H1"]["estimate"] == pytest.approx(0.0) and s["H1"]["reading"] == "NOT_SUPPORTED"
    assert s["H2"]["p_placebo"] == 1.0


def test_placebo_shuffles_within_class_only():
    # class a always commits at 2 and class b at 10: shuffling inside a class changes nothing, so every
    # placebo mean equals the observed one (a shuffle across classes would give p near 0)
    obj, fut = _tables(lambda a, c: 1.0 if a < c else 0.0, commit=(2, 10))
    assert set(obj[obj.group == "failing"].groupby("category").commit_08.nunique()) == {1}
    s, _, _ = mf.analyze_tables(obj, fut, n_boot=100, n_shuffle=200)
    assert s["H2"]["estimate"] == pytest.approx(1.0) and s["H2"]["p_placebo"] == 1.0


def test_bootstrap_resamples_whole_captions():
    df = pd.DataFrame({"caption_idx": [1] * 10 + [2] * 10, "v": [1.0] * 10 + [0.0] * 10})
    m, b = mf.boot_mean(df, "v", n_boot=400)
    vals = set(np.round(b, 9))
    assert m == 0.5 and vals <= {0.0, 0.5, 1.0} and {0.0, 1.0} <= vals     # rows of a caption move together
    r, rb = mf.boot_ratio(df.assign(w=1.0), "v", "w", n_boot=400)
    assert r == 0.5 and set(np.round(rb, 9)) <= {0.0, 0.5, 1.0}


def test_committor_and_fix_from_judged_futures():
    rows = []
    for at in mf.AT:
        for f in range(mf.N_FUTURES):
            dog = int(f < 6 - at // 4)          # the missing dog is present in 6, 5, 4 and 3 futures at 0, 4, 8, 12
            cat = int(f != 0)                   # the found cat is lost in future 0 at every rewind point
            rows += [{"seed_id": 3, "caption_idx": 1, "category": "dog", "word_start": 1, "at": at, "future": f,
                      "present": dog, "missing": 1},
                     {"seed_id": 3, "caption_idx": 1, "category": "cat", "word_start": 4, "at": at, "future": f,
                      "present": cat, "missing": 0},
                     {"seed_id": 4, "caption_idx": 2, "category": "bus", "word_start": 0, "at": at, "future": f,
                      "present": 1, "missing": 0}]
    j = pd.DataFrame(rows)
    q = mf.committor(j).set_index("category")
    assert q.loc["dog", mf.Q_COLS].tolist() == pytest.approx([1, 5 / 6, 4 / 6, 3 / 6])
    assert q.loc["cat", mf.Q_COLS].tolist() == pytest.approx([5 / 6] * 4)
    fl = mf.future_flags(j).set_index(mf.FUTURE_KEY)
    assert fl.loc[(3, 1, 0, 0), "fix"] == 1 and fl.loc[(3, 1, 0, 0), "all_found"] == 0   # fix ignores the cat
    assert fl.loc[(3, 1, 12, 5), "fix"] == 0 and fl.loc[(3, 1, 12, 1), "all_found"] == 1
    assert np.isnan(fl.loc[(4, 2, 8, 3), "fix"]) and fl.loc[(4, 2, 8, 3), "all_found"] == 1   # nothing to fix
    with pytest.raises(AssertionError):
        mf.committor(j[~((j.category == "dog") & (j["at"] == 8) & (j.future == 2))])       # five futures only


def test_h3_rewind_that_fixes_and_keeps():
    obj, fut = _tables(lambda a, c: 0.5, fix_of=lambda a, c: True, kept_of=lambda a: a == 8)
    s, _, _ = mf.analyze_tables(obj, fut, n_boot=300, n_shuffle=50)
    assert s["H3"]["a"]["estimate"] == pytest.approx(1.0) and s["H3"]["a"]["p"] == 0
    assert s["H3"]["b"]["estimate"] == pytest.approx(1.0) and s["H3"]["b"]["p"] == 0
    assert s["H3"]["p_one_sided"] == 0
