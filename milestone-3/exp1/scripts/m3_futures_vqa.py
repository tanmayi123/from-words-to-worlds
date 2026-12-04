"""Possible futures (E2) read under both judges: the Milestone 2 rule and VQAScore.

    python scripts/m3_futures_vqa.py                 # reads Results/, writes Results/m3_vqa/e2_readings.json
    python scripts/m3_futures_vqa.py --results DIR   # the same from another Results folder

Reads the E2 files that scripts/m3_futures.py and scripts/m3_vqa.py wrote, and the Milestone 2
prospective scores for which objects were missing:

  m3_futures/selection.csv, judges.csv, scores.csv    the paintings, the M2 rule on every future, LPIPS
  m3_vqa/e2_vqa.csv                                    VQAScore on every original and future
  m2_detector/prospective/scores.csv                   each object's M2 label (missing or found)

Each judge goes through the same readings as docs/m3_preregistration.md, section 3: q per object
and rewind point (share of its six futures in which it is present), H1 (q(0) - q(12) for missing
objects), H3a (fix and keep after 8 steps minus from the starting noise), H3b (fix rate after 8
steps over the rate from the starting noise, against the 0.6 bar), H4 (q after 12 steps for the
controls), and, per rewind point, the share of failing paintings for which at least one of the six
futures fixes every missing object and keeps the picture. Intervals: 2,000 bootstrap resamples of
captions, seed 0. Under the M2 rule these readings equal Results/m3_futures/summary.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

AT = (0, 4, 8, 12)
N_BOOT = 2000
BAR = 0.6
OBJ = ["seed_id", "caption_idx", "category", "word_start"]
PK = ["seed_id", "caption_idx"]


def boot_mean(df, col, seed=0):
    g = df.groupby("caption_idx")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(g), size=(N_BOOT, len(g)))
    return float(s.sum() / c.sum()), s[idx].sum(1) / c[idx].sum(1)


def boot_ratio(df, num, den, seed=0):
    g = df.groupby("caption_idx")[[num, den]].sum()
    a, b = g[num].to_numpy(float), g[den].to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(g), size=(N_BOOT, len(g)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(a.sum() / b.sum()), a[idx].sum(1) / b[idx].sum(1)


def ci(b):
    return [round(float(x), 4) for x in np.nanpercentile(b, [2.5, 97.5])]


def readings(pres, col, label, obj, sel, sc):
    p = pres[OBJ + ["at", "future", col]].rename(columns={col: "present"})
    q = p.groupby(OBJ + ["at"]).present.mean().unstack("at")
    q.columns = [f"q_{a:02d}" for a in q.columns]
    o = obj.merge(q.reset_index(), on=OBJ, how="left", validate="one_to_one")
    assert o[[f"q_{a:02d}" for a in AT]].notna().all().all(), "an object has no q at some rewind point"
    miss = o[(o.group == "failing") & (o.missing == 1)].copy()
    found = o[(o.group == "failing") & (o.missing == 0)]
    ctrl = o[o.group == "control"]

    miss["drop"] = miss.q_00 - miss.q_12
    s1, b1 = boot_mean(miss, "drop")

    # a future fixes its painting when every object the painting lost is present in it
    pm = p.merge(o[OBJ + ["group", "missing"]], on=OBJ, how="left")
    fix = pm[pm.missing == 1].groupby(PK + ["at", "future"]).present.min().rename("fix")
    f = sc.merge(sel[PK + ["group"]], on=PK).set_index(PK + ["at", "future"]).join(fix).reset_index()
    ff = f[f.group == "failing"].copy()
    ff["fix_keep"] = (ff.fix.astype(bool) & ff.kept.astype(bool)).astype(float)
    ff["fix"] = ff.fix.astype(float)
    per = ff.groupby(PK + ["at"])[["fix", "fix_keep", "kept"]].mean().unstack("at")
    pp = pd.DataFrame({"fk0": per[("fix_keep", 0)], "fk8": per[("fix_keep", 8)],
                       "fix0": per[("fix", 0)], "fix8": per[("fix", 8)]}).reset_index()
    pp["diff"] = pp.fk8 - pp.fk0
    sa, ba = boot_mean(pp, "diff")
    pa = float(np.mean(ba <= 0))
    sb, bb = boot_ratio(pp, "fix8", "fix0")
    pb = float(np.mean(~(bb >= BAR)))
    s4, b4 = boot_mean(ctrl, "q_12")

    rates = []
    for a in AT:
        d = ff[ff["at"] == a]
        g = d.groupby(PK)[["fix", "fix_keep", "kept"]].mean()
        rates.append({"at": a, "fix": round(g.fix.mean(), 4), "fix_keep": round(g.fix_keep.mean(), 4),
                      "kept": round(g.kept.mean(), 4),
                      "any_of_six_fix_keep": round(d.groupby(PK).fix_keep.max().mean(), 4)})
    return {
        "judge": label,
        "H1": {"q0": round(miss.q_00.mean(), 4), "q4": round(miss.q_04.mean(), 4), "q8": round(miss.q_08.mean(), 4),
               "q12": round(miss.q_12.mean(), 4), "drop": round(s1, 4), "ci": ci(b1),
               "p": round(float(np.mean(b1 <= 0)), 4), "n_objects": len(miss)},
        "found_failing_q": [round(found[f"q_{a:02d}"].mean(), 4) for a in AT],
        "control_q": [round(ctrl[f"q_{a:02d}"].mean(), 4) for a in AT],
        "H3a": {"fix_keep_0": round(pp.fk0.mean(), 4), "fix_keep_8": round(pp.fk8.mean(), 4), "diff": round(sa, 4),
                "ci": ci(ba), "p": round(pa, 4)},
        "H3b": {"fix_0": round(pp.fix0.mean(), 4), "fix_8": round(pp.fix8.mean(), 4), "ratio": round(sb, 4),
                "ci": ci(bb), "bar": BAR, "p": round(pb, 4)},
        "H3_p": round(max(pa, pb), 4),
        "H4": {"q12": round(s4, 4), "ci": ci(b4), "n_objects": len(ctrl)},
        "n_failing_paintings": len(pp),
        "by_rewind_point": rates,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=None, help="the Results folder (default: the project's)")
    args = ap.parse_args()
    if args.results is None:
        from w2w.paths import RESULTS
        args.results = RESULTS
    r = args.results
    sel = pd.read_csv(r / "m3_futures" / "selection.csv")
    judges = pd.read_csv(r / "m3_futures" / "judges.csv")
    sc = pd.read_csv(r / "m3_futures" / "scores.csv")
    vqa = pd.read_csv(r / "m3_vqa" / "e2_vqa.csv")
    labels = pd.read_csv(r / "m2_detector" / "prospective" / "scores.csv", usecols=OBJ + ["missing"])

    obj = sel[PK + ["group"]].merge(labels, on=PK, how="left", validate="one_to_many")
    futures = vqa[vqa["at"].notna()].assign(at=lambda d: d["at"].astype(int), future=lambda d: d["future"].astype(int))
    out = {"m2_rule": readings(judges, "present", "M2 rule (Faster R-CNN v2 at 0.5 or OWL-ViT at 0.1)", obj, sel, sc),
           "vqascore": readings(futures, "present_vqa", "VQAScore (CLIP-FlanT5-XL), present at 0.5", obj, sel, sc),
           "settings": {"bootstrap": N_BOOT, "seed": 0, "resampled": "captions", "bar_H3b": BAR}}
    dest = r / "m3_vqa" / "e2_readings.json"
    dest.write_text(json.dumps(out, indent=1))
    for k in ("m2_rule", "vqascore"):
        x = out[k]
        print(f"{x['judge']}: H1 drop {x['H1']['drop']} {x['H1']['ci']}; H3b {x['H3b']['ratio']} {x['H3b']['ci']} "
              f"p {x['H3b']['p']}; six futures after 12 steps {x['by_rewind_point'][-1]['any_of_six_fix_keep']}")
    print("wrote", dest)


if __name__ == "__main__":
    main()
