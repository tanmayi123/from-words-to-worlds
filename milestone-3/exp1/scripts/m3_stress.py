"""The Milestone 2 stress-prompt benchmark under the group's shared protocol.

Not pre-registered: it repeats a Milestone 2 measurement so its numbers can be compared with every
protocol run, as the Milestone 2 feedback asked.

The 200 stress prompts (five families of 40) are painted at the anchor (DDIM, 30 steps, leading
spacing, guidance 7.5) with the protocol's seed rule (seed = 100000 x seed_id + the prompt's row
number, starting noise on the CPU), seed_ids 0, 1 and 2: 600 images per model.

Phases
  generate --model <clip or a connector folder> [--name <name>]
      calls scripts/m3_generate.py; images and logs in data/m3_stress/<model>/
  score
      the Milestone 2 benchmark's rules, unchanged (milestone-2/exp3 notebook): Faster R-CNN
      (ResNet-50 FPN v2) at 0.5 for objects and counts, CLIP ViT-L/14 reading the colour of each
      object's crop, box centres for spatial relations, and its CLIP test for word order; and the
      project's two object judges (Faster R-CNN at 0.5 or OWL-ViT at 0.1) for every labelled object.
      Writes Results/m3_stress/per_image.csv and per_object.csv.
  analyze
      pass rate per family with 95% bootstrap intervals over prompts, next to the Milestone 2
      baseline (PNDM, before the protocol); "every named object drawn"; correct / drawn but wrong /
      not drawn; and, exploratory, every other model's paired difference from CLIP.
      Writes summary.json, by_family.csv and figures/by_family.png.

Every phase is resumable and takes --limit N (the first N prompts, taken in turn from the five
families) for a dry run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2w import m2_protocol as m2  # noqa: E402
from w2w.paths import DATA, RESULTS, ROOT  # noqa: E402

OUT = RESULTS / "m3_stress"
IMAGES = DATA / "m3_stress"
SPLITS = RESULTS / "m2_splits"
GROUP_REPO = Path.home() / "Documents" / "Github" / "from-words-to-worlds"
SEED_IDS = (0, 1, 2)
N_BOOT, BOOT_SEED = 2000, 0
NOT_PREREGISTERED = ("not pre-registered: the Milestone 2 stress benchmark under the protocol, "
                     "from the Milestone 2 feedback")

# ------------------------------------------------------------------ the Milestone 2 benchmark's rules, unchanged

CLIP_ID = "openai/clip-vit-large-patch14"
DET_MIN_SCORE = 0.5              # detector confidence threshold
SPATIAL_MARGIN = 0.05            # boxes must be this share of the image apart for left/right/above/below
COLOURS = ["red", "blue", "green", "yellow", "black", "white", "purple", "orange"]
FAMILIES = ["multi_object", "counting", "colour_binding", "spatial", "word_order"]
FAMILY_LABEL = {"multi_object": "Multi-object", "counting": "Counting", "colour_binding": "Colour binding",
                "spatial": "Spatial", "word_order": "Word order"}


def found(dets, name):
    return [d for d in dets if d["label"] == name]


def score_multi(dets, objects):
    k = sum(bool(found(dets, o)) for o in objects)
    return {"pass": float(k == len(objects)), "objects_found": k / len(objects)}


def score_count(dets, obj, n):
    c = len(found(dets, obj))
    return {"pass": float(c == n), "off_by_one": float(abs(c - n) <= 1), "present": float(c > 0), "counted": c}


def best_box(dets, name):
    f = found(dets, name)
    return max(f, key=lambda d: d["score"])["box"] if f else None


def score_spatial(dets, first, second, relation, size=512, margin=SPATIAL_MARGIN):
    a, b = best_box(dets, first), best_box(dets, second)
    if a is None or b is None:
        return {"pass": 0.0, "both_present": 0.0}
    (ax, ay), (bx, by) = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    m = margin * size
    ok = {"left": ax < bx - m, "right": ax > bx + m, "above": ay < by - m, "below": ay > by + m}[relation]
    return {"pass": float(ok), "both_present": 1.0}


def colour_verdict(pred_a, pred_b, exp_a, exp_b):
    if pred_a is None or pred_b is None:
        return "missing"
    if pred_a == exp_a and pred_b == exp_b:
        return "correct"
    if pred_a == exp_b and pred_b == exp_a:
        return "swapped"
    return "other"


def crop_box(box, width, height):
    """The crop the colour is read from: the box padded by a tenth of its longer side."""
    x0, y0, x1, y1 = box
    pad = 0.1 * max(x1 - x0, y1 - y0)
    return (max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), min(height, y1 + pad))


def word_order_verdict(sim_own, sim_other):
    """Passes when the image matches its own sentence better than the swapped twin."""
    return {"pass": float(sim_own > sim_other), "margin": float(sim_own - sim_other)}


def score_image(family, objects, expected, dets, width=512, read_colour=None):
    """One image's verdict and its parts. `read_colour(box, obj)` names the colour of an object's
    crop. Word order's pass is filled in afterwards by the CLIP test (word_order_verdict)."""
    if family == "multi_object":
        return score_multi(dets, objects)
    if family == "counting":
        (obj, n), = expected["count"].items()
        return score_count(dets, obj, n)
    if family == "spatial":
        return score_spatial(dets, expected["first"], expected["second"], expected["relation"], size=width)
    if family == "colour_binding":
        a, b = objects
        ba, bb = best_box(dets, a), best_box(dets, b)
        pa = read_colour(ba, a) if ba else None
        pb = read_colour(bb, b) if bb else None
        v = colour_verdict(pa, pb, expected["colour"][a], expected["colour"][b])
        return {"pass": float(v == "correct"), "swapped": float(v == "swapped"), "both_present": float(v != "missing"),
                "verdict": v, "colours_seen": f"{pa}/{pb}"}
    if family == "word_order":
        return {"pass": np.nan, "both_present": float(bool(found(dets, objects[0])) and bool(found(dets, objects[1])))}
    raise ValueError(family)


class M2Judges:
    """The benchmark's detector and CLIP, loaded and called as in its notebook."""

    def __init__(self, device: str, detector=None):
        import torch
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
        from transformers import CLIPModel, CLIPProcessor
        w = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.detector = detector if detector is not None else fasterrcnn_resnet50_fpn_v2(weights=w).eval().to(device)
        self.names = w.meta["categories"]
        self.device = device
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.clip = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=self.dtype).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_ID)

    def detect(self, img):
        import torch
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)
            r = self.detector([x.to(self.device)])[0]
        return [{"label": self.names[l], "score": float(s), "box": [float(v) for v in b]}
                for l, s, b in zip(r["labels"].tolist(), r["scores"].tolist(), r["boxes"].tolist()) if s >= DET_MIN_SCORE]

    def clip_image(self, imgs):
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            px = self.proc.image_processor(images=imgs, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
            return F.normalize(self.clip.visual_projection(self.clip.vision_model(pixel_values=px).pooler_output).float(), dim=-1)

    def clip_text(self, texts):
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            tok = self.proc.tokenizer(list(texts), padding="max_length", max_length=77, truncation=True,
                                      return_tensors="pt").to(self.device)
            return F.normalize(self.clip.text_projection(self.clip.text_model(input_ids=tok.input_ids).pooler_output).float(), dim=-1)

    def crop_colour(self, img, box, obj):
        crop = img.crop(crop_box(box, img.width, img.height))
        sims = (self.clip_image([crop]) @ self.clip_text([f"a photo of a {c} {obj}" for c in COLOURS]).T)[0]
        return COLOURS[int(sims.argmax())]

    def word_order(self, img, own, other):
        sims = (self.clip_image([img]) @ self.clip_text([own, other]).T)[0]
        return word_order_verdict(float(sims[0]), float(sims[1]))


# ------------------------------------------------------------------ prompts, models, files

def prompts() -> pd.DataFrame:
    df = m2.load_split("stress_prompts", root=SPLITS)
    df["objects_l"] = df.objects.map(json.loads)
    df["expected_d"] = df.expected.map(json.loads)
    twin = {}
    for _, g in df[df.family == "word_order"].groupby("pair_id"):
        a, b = g.prompt_id.tolist()
        twin[a], twin[b] = b, a
    df["twin"] = df.prompt_id.map(twin)
    return df


def limit_rows(families: list[str], n: int | None) -> list[int]:
    """Row numbers of the first `n` prompts, taken in turn from the families in the order they
    appear, so a small dry run touches every family. None keeps every row."""
    if n is None:
        return list(range(len(families)))
    by = {}
    for i, f in enumerate(families):
        by.setdefault(f, []).append(i)
    order, k = [], 0
    while len(order) < min(n, len(families)):
        for rows in by.values():
            if k < len(rows) and len(order) < n:
                order.append(rows[k])
        k += 1
    return sorted(order)


def model_name(args) -> str:
    if args.model == "clip":
        return "clip"
    if not args.name:
        raise SystemExit("a connector model needs --name (for example bert)")
    return args.name


def models_on_disk() -> list[str]:
    names = sorted(p.name for p in IMAGES.iterdir() if (p / "images.csv").exists()) if IMAGES.exists() else []
    return (["clip"] if "clip" in names else []) + [n for n in names if n != "clip"]


def image_log(model: str) -> pd.DataFrame:
    df = pd.read_csv(IMAGES / model / "images.csv")
    df = df[df.split == "stress_prompts"].drop_duplicates(["key", "seed_id"], keep="last")
    return df.rename(columns={"key": "prompt_id"})


def labels(group_repo: Path) -> pd.DataFrame:
    return pd.read_csv(group_repo / "milestone-2" / "exp3" / "results" / "stress_prompt_object_labels.csv")


def m2_baseline(group_repo: Path) -> dict:
    """The Milestone 2 baseline by family: PNDM, guidance 7.5, seeds 0 to 2, before the protocol."""
    df = pd.read_csv(group_repo / "milestone-2" / "exp3" / "results" / "baseline_by_family.csv", index_col=0)
    back = {v: k for k, v in FAMILY_LABEL.items()}
    return {back[i]: {k: (None if pd.isna(v) else float(v)) for k, v in r.items()} for i, r in df.iterrows()}


# ------------------------------------------------------------------ generate

def generate_command(args, rows: tuple[int, int] | None = None) -> list[str]:
    name = model_name(args)
    cmd = [sys.executable, str(ROOT / "scripts" / "m3_generate.py"), "--model", args.model]
    if name != "clip":
        cmd += ["--name", name]
    cmd += ["--split", "stress_prompts", "--seed-ids", *map(str, SEED_IDS), "--owner", "Santhosh",
            "--axis", "m3 stress prompts", "--notes", "M2 stress benchmark under the protocol",
            "--out", str(IMAGES / name), "--protocol", str(ROOT / "src" / "w2w"), "--splits-dir", str(SPLITS),
            "--device", args.device]
    if rows is not None:
        cmd += ["--shard", str(rows[0]), "--of", str(rows[1])]
    return cmd


def generate(args) -> None:
    p = prompts()
    if args.limit is None:
        subprocess.run(generate_command(args), check=True, cwd=ROOT)
    else:                                   # a dry run: one call per prompt, each its own row of the split
        for r in limit_rows(p.family.tolist(), args.limit):
            subprocess.run(generate_command(args, (r, len(p))), check=True, cwd=ROOT)
    name = model_name(args)
    log = image_log(name)
    keep = set(p.prompt_id.iloc[limit_rows(p.family.tolist(), args.limit)])
    log = log[log.prompt_id.isin(keep)]
    missing = [f for f in log.file if not (IMAGES / name / "images" / f).exists()]
    print(f"generate: {name}: {len(log)} images in the log for {len(keep)} prompts, {int(log.flagged.sum())} blacked out, "
          f"{len(missing)} files missing, {log.seconds.mean():.3f} s per image", flush=True)
    if missing or len(log) != len(keep) * len(SEED_IDS):
        raise SystemExit("generate: the log and the pictures do not match the prompts")


# ------------------------------------------------------------------ score

IMAGE_COLUMNS = ["model", "prompt_id", "family", "seed_id", "flagged", "file", "pass", "objects_found", "off_by_one",
                 "present", "counted", "both_present", "swapped", "verdict", "colours_seen", "margin", "all_drawn"]
OBJECT_COLUMNS = ["model", "prompt_id", "family", "seed_id", "category", "word", "frcnn", "owl", "drawn"]


def _append(path: Path, columns: list[str], rows: list[dict]) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)


def keep_complete() -> set:
    """Drop per_object rows of an image whose per_image row was never written (a stopped run), and
    return the images already scored."""
    pi, po = OUT / "per_image.csv", OUT / "per_object.csv"
    done = set()
    if pi.exists():
        d = pd.read_csv(pi)
        done = set(zip(d.model, d.prompt_id, d.seed_id.astype(int)))
    if po.exists():
        o = pd.read_csv(po)
        ok = [k in done for k in zip(o.model, o.prompt_id, o.seed_id.astype(int))]
        if not all(ok):
            o[ok].to_csv(po, index=False, lineterminator="\n")
    return done


def score(args) -> None:
    import torch
    from PIL import Image
    import m2_timing as mt
    OUT.mkdir(parents=True, exist_ok=True)
    p = prompts()
    keep = set(p.prompt_id.iloc[limit_rows(p.family.tolist(), args.limit)])
    p = p.set_index("prompt_id")
    lab = labels(args.group_repo)
    want = {k: list(zip(g.category, g.word)) for k, g in lab.groupby("prompt_id")}
    assert set(want) == set(p.index) and len(lab) == 400, "the object labels do not cover the 200 prompts"
    done = keep_complete()
    todo = []
    for model in ([args.only] if args.only else models_on_disk()):
        log = image_log(model)
        log = log[log.prompt_id.isin(keep)]
        todo += [(model, r) for r in log.itertuples(index=False) if (model, r.prompt_id, int(r.seed_id)) not in done]
    print(f"score: {len(todo)} images to score, {len(done)} already scored", flush=True)
    if not todo:
        return
    group = mt.Judges(args.device)
    hers = M2Judges(args.device, detector=group.frcnn)     # the same detector weights, loaded once
    assert group.cats == hers.names
    t0 = time.time()
    for i, (model, r) in enumerate(todo):
        row = {"model": model, "prompt_id": r.prompt_id, "family": p.family[r.prompt_id], "seed_id": int(r.seed_id),
               "flagged": int(r.flagged), "file": r.file}
        objs = []
        if not int(r.flagged):                              # blacked-out images are left out of every score
            q = p.loc[r.prompt_id]
            img = Image.open(IMAGES / model / "images" / r.file).convert("RGB")
            dets = hers.detect(img)
            row.update(score_image(q.family, q.objects_l, q.expected_d, dets, width=img.width,
                                   read_colour=lambda box, obj: hers.crop_colour(img, box, obj)))
            if q.family == "word_order":
                row.update(hers.word_order(img, q.prompt, p.prompt[q.twin]))
            sc = group.scores([img])[0]
            for cat, word in want[r.prompt_id]:
                f, _, o = sc[cat]
                objs.append({"model": model, "prompt_id": r.prompt_id, "family": q.family, "seed_id": int(r.seed_id),
                             "category": cat, "word": word, "frcnn": round(f, 4), "owl": round(o, 4),
                             "drawn": int(mt.judge_group(f, o) == "present")})
            row["all_drawn"] = int(all(o["drawn"] for o in objs))
        _append(OUT / "per_object.csv", OBJECT_COLUMNS, objs)
        _append(OUT / "per_image.csv", IMAGE_COLUMNS, [row])
        if (i + 1) % 100 == 0 or i + 1 == len(todo):
            print(f"[{(time.time() - t0) / 60:5.1f} min] scored {i + 1}/{len(todo)}", flush=True)
    torch.cuda.empty_cache()


# ------------------------------------------------------------------ analyze

def boot_ratio(num, den, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """sum(num) / sum(den) with a 95% bootstrap interval over prompts: one entry per prompt, so a
    prompt's seeds are always resampled together. A plain mean over prompts has den = 1."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if len(num) == 0 or den.sum() == 0:
        return {"value": None, "lo": None, "hi": None, "prompts": 0}
    idx = np.random.default_rng(seed).integers(0, len(num), (n_boot, len(num)))
    d = den[idx].sum(1)
    b = num[idx].sum(1)[d > 0] / d[d > 0]
    return {"value": float(num.sum() / den.sum()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)),
            "prompts": int(len(num))}


def per_prompt_mean(df: pd.DataFrame, col: str) -> pd.Series:
    """Each prompt's mean over its seeds (the benchmark's statistic), prompts with no value left out."""
    return df.groupby("prompt_id")[col].apply(lambda s: s.astype(float).mean()).dropna()


def mean_over_prompts(df: pd.DataFrame, col: str) -> dict:
    v = per_prompt_mean(df, col)
    return boot_ratio(v.values, np.ones(len(v)))


def share_of_images(df: pd.DataFrame, flag: pd.Series) -> dict:
    """Share of images with `flag`, bootstrapped over prompts."""
    g = flag.astype(float).groupby(df.prompt_id)
    return boot_ratio(g.sum().values, g.count().values)


def three_way(family: str, row) -> str:
    """The benchmark figure's split, from its own detector: correct, drawn but wrong, or an object
    not drawn. Word order has no verdict from the CLIP judge, so its drawn images are 'unjudged'."""
    if family == "word_order":
        return "unjudged" if row["both_present"] == 1 else "not_drawn"
    if row["pass"] == 1:
        return "correct"
    if family == "multi_object":
        return "not_drawn"
    return "wrong" if row["present" if family == "counting" else "both_present"] == 1 else "not_drawn"


def paired_difference(a: pd.DataFrame, b: pd.DataFrame, col: str) -> dict:
    """Mean over prompts of (a - b) on the images both models have (same prompt and seed)."""
    m = a.merge(b, on=["prompt_id", "seed_id"], suffixes=("_a", "_b")).dropna(subset=[f"{col}_a", f"{col}_b"])
    if m.empty:
        return {"value": None, "lo": None, "hi": None, "prompts": 0, "pairs": 0}
    m["d"] = m[f"{col}_a"].astype(float) - m[f"{col}_b"].astype(float)
    return {**mean_over_prompts(m, "d"), "pairs": int(len(m))}


PARTS = ["objects_found", "off_by_one", "present", "both_present", "swapped"]
SPLIT = ["correct", "wrong", "not_drawn", "unjudged"]


def family_rows(per: pd.DataFrame, obj: pd.DataFrame) -> list[dict]:
    """One row per model and family from the scored (not blacked-out) images."""
    rows = []
    for model in per.model.unique():
        for fam in FAMILIES:
            d = per[(per.model == model) & (per.family == fam)]
            if d.empty:
                continue
            ok = d[d.flagged == 0]
            r = {"model": model, "family": fam, "images": int(len(d)), "blacked_out": int(d.flagged.sum()),
                 "scored": int(len(ok)), "pass_rate": mean_over_prompts(ok, "pass")}
            for c in PARTS:
                if ok[c].notna().any():
                    r[c] = mean_over_prompts(ok, c)["value"]
            r["all_drawn"] = share_of_images(ok, ok.all_drawn == 1)
            o = obj[(obj.model == model) & (obj.family == fam)]
            r["objects_drawn"] = float(o.drawn.mean()) if len(o) else None
            kind = ok.apply(lambda x: three_way(fam, x), axis=1) if len(ok) else pd.Series(dtype=object)
            r["split"] = {k: float((kind == k).mean()) if len(kind) else None for k in SPLIT}
            if fam == "colour_binding":
                r["colour_verdicts"] = {k: int(v) for k, v in ok.verdict.value_counts().items()}
            rows.append(r)
    return rows


def against_clip(per: pd.DataFrame) -> list[dict]:
    rows = []
    ok = per[per.flagged == 0]
    for model in [m for m in per.model.unique() if m != "clip"]:
        for fam in FAMILIES:
            a = ok[(ok.model == model) & (ok.family == fam)]
            b = ok[(ok.model == "clip") & (ok.family == fam)]
            if a.empty or b.empty:
                continue
            rows.append({"model": model, "family": fam, "pass_rate": paired_difference(a, b, "pass"),
                         "all_drawn": paired_difference(a, b, "all_drawn")})
    return rows


WORD_ORDER_NOTE = ("word order cannot be measured with the CLIP judge: CLIP is itself largely blind to word order, so its "
                   "pass rate sits near the 0.5 of a coin flip. It is reported as in Milestone 2, as a limit of the "
                   "judge and not as a model result")


def flat(rows: list[dict], versus: list[dict], base: dict) -> pd.DataFrame:
    out = []
    diff = {(v["model"], v["family"]): v for v in versus}
    for r in rows:
        b = base.get(r["family"], {})
        f = {"model": r["model"], "family": r["family"], "images": r["images"], "blacked_out": r["blacked_out"],
             "pass_rate": r["pass_rate"]["value"], "pass_lo": r["pass_rate"]["lo"], "pass_hi": r["pass_rate"]["hi"],
             "prompts": r["pass_rate"]["prompts"],
             "m2_baseline_pndm_pass_rate": b.get("pass rate"), "m2_baseline_pndm_lo": b.get("ci_lo"),
             "m2_baseline_pndm_hi": b.get("ci_hi"),
             **{c: r.get(c) for c in PARTS},
             "all_drawn": r["all_drawn"]["value"], "all_drawn_lo": r["all_drawn"]["lo"], "all_drawn_hi": r["all_drawn"]["hi"],
             "objects_drawn": r["objects_drawn"], **{f"share_{k}": r["split"][k] for k in SPLIT}}
        v = diff.get((r["model"], r["family"]))
        if v:
            f.update({"pass_minus_clip": v["pass_rate"]["value"], "pass_minus_clip_lo": v["pass_rate"]["lo"],
                      "pass_minus_clip_hi": v["pass_rate"]["hi"], "all_drawn_minus_clip": v["all_drawn"]["value"],
                      "all_drawn_minus_clip_lo": v["all_drawn"]["lo"], "all_drawn_minus_clip_hi": v["all_drawn"]["hi"],
                      "pairs": v["pass_rate"]["pairs"]})
        out.append(f)
    return pd.DataFrame(out)


def figure(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = list(dict.fromkeys(r["model"] for r in rows))
    fams = [f for f in ["counting", "spatial", "colour_binding", "multi_object", "word_order"]
            if any(r["family"] == f for r in rows)]
    look = {"correct": ("#2e7d32", "correct"), "wrong": ("#e0a030", "object(s) drawn, but wrong"),
            "unjudged": ("#b9c7d6", "both drawn, order not judged (word order)"),
            "not_drawn": ("#9e9e9e", "an object is not drawn at all")}
    h = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.55 * len(fams) * max(len(models), 1)))
    ticks = []
    for i, fam in enumerate(fams):
        for j, model in enumerate(models):
            r = next((x for x in rows if x["family"] == fam and x["model"] == model), None)
            if r is None or r["split"]["correct"] is None:
                continue
            y, left = i + (j - (len(models) - 1) / 2) * h, 0.0
            for k in ("correct", "wrong", "unjudged", "not_drawn"):
                w = 100 * r["split"][k]
                ax.barh(y, w, left=left, height=h * 0.9, color=look[k][0])
                if w >= 7:
                    ax.text(left + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=8, color="white")
                left += w
            ax.text(-1, y, model, ha="right", va="center", fontsize=8)
        ticks.append(i)
    ax.set_yticks(ticks)
    ax.set_yticklabels([FAMILY_LABEL[f] for f in fams])
    ax.tick_params(axis="y", pad=34, length=0)
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="share of images (%)",
           title="Stress prompts under the protocol (DDIM, 30 steps, guidance 7.5, seed_ids 0 to 2)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in look.values()], labels=[t for _, t in look.values()],
              loc="upper center", bbox_to_anchor=(0.5, -0.22 / max(len(fams) * len(models) / 5, 1)), ncol=2, frameon=False,
              fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def analyze(args) -> None:
    import diffusers
    import torch
    import transformers
    p = prompts()
    keep = set(p.prompt_id.iloc[limit_rows(p.family.tolist(), args.limit)])
    per = pd.read_csv(OUT / "per_image.csv")
    obj = pd.read_csv(OUT / "per_object.csv")
    per, obj = per[per.prompt_id.isin(keep)], obj[obj.prompt_id.isin(keep)]
    order = [m for m in models_on_disk() if m in set(per.model)]
    per = per.set_index("model").loc[order].reset_index()
    rows, versus, base = family_rows(per, obj), against_clip(per), m2_baseline(args.group_repo)
    table = flat(rows, versus, base)
    table.to_csv(OUT / "by_family.csv", index=False, lineterminator="\n")
    fig = OUT / "figures" / "by_family.png"
    figure(rows, fig)
    per_model = {}
    for model in order:
        log = image_log(model)
        log = log[log.prompt_id.isin(keep)]
        run = pd.read_csv(IMAGES / model / "runs.csv").iloc[-1]
        per_model[model] = {"images": int(len(log)), "blacked_out": int(log.flagged.sum()),
                            "seconds_per_image": round(float(log.seconds.mean()), 3), "config_id": run.config_id,
                            "protocol_sha": str(run.protocol_sha), "gpu": run.gpu, "seed_ids": list(SEED_IDS),
                            "scored": int(((per.model == model) & (per.flagged == 0)).sum())}
    summary = {
        "status": NOT_PREREGISTERED,
        "limit": args.limit,
        "prompts": int(len(keep)),
        "settings": {"sampler": "ddim", "schedule": "leading", "steps": 30, "guidance": 7.5, "seed_ids": list(SEED_IDS),
                     "seed_rule": m2.SEED_RULE, "protocol_version": m2.PROTOCOL_VERSION},
        "rules": {"source": "milestone-2/exp3/notebooks/Praniti_M2_StressPrompt_Benchmark.ipynb, unchanged",
                  "detector": "Faster R-CNN ResNet-50 FPN v2, score at least 0.5", "clip": CLIP_ID,
                  "spatial_margin": SPATIAL_MARGIN, "colours": COLOURS,
                  "project_judges": "drawn when Faster R-CNN v2 is at least 0.5 or OWL-ViT at least 0.1",
                  "intervals": f"95% bootstrap over prompts, {N_BOOT} resamples, seed {BOOT_SEED}; a prompt's seeds move together",
                  "pass_rate": "mean over prompts of each prompt's mean over its seeds, blacked-out images left out"},
        "models": per_model,
        "by_family": rows,
        "m2_baseline": {"what": "PNDM, guidance 7.5, seeds 0 to 2 drawn on the GPU, before the protocol "
                                "(milestone-2/exp3/results/baseline_by_family.csv); intervals from 5,000 resamples",
                        "by_family": base},
        "against_clip": {"what": "exploratory: each other model minus CLIP on the same prompts and seeds", "by_family": versus},
        "word_order": WORD_ORDER_NOTE,
        "versions": {"torch": torch.__version__, "diffusers": diffusers.__version__, "transformers": transformers.__version__},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "figure": fig.relative_to(ROOT).as_posix(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    show(rows, versus, base, per_model)


def _ci(d: dict) -> str:
    return "n/a" if d["value"] is None else f"{d['value']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def show(rows, versus, base, per_model) -> None:
    print(f"analyze ({NOT_PREREGISTERED})")
    for m, v in per_model.items():
        print(f"  {m}: {v['images']} images, {v['blacked_out']} blacked out, {v['seconds_per_image']} s per image")
    print("\npass rate under the Milestone 2 rules [95% interval over prompts]; every named object drawn (two judges)")
    for r in rows:
        b = base.get(r["family"], {})
        s = r["split"]
        print(f"  {r['model']:<8}{FAMILY_LABEL[r['family']]:<15} pass {_ci(r['pass_rate'])}  "
              f"M2 baseline (PNDM, before the protocol) {b.get('pass rate', float('nan')):.3f} "
              f"[{b.get('ci_lo', float('nan')):.3f}, {b.get('ci_hi', float('nan')):.3f}]  all drawn {_ci(r['all_drawn'])}  "
              f"correct/wrong/not drawn {s['correct']:.2f}/{s['wrong']:.2f}/{s['not_drawn']:.2f}"
              + (f" (both drawn, order not judged {s['unjudged']:.2f})" if r["family"] == "word_order" else ""))
    if versus:
        print("\nexploratory: other model minus CLIP, same prompts and seeds")
        for v in versus:
            print(f"  {v['model']:<8}{FAMILY_LABEL[v['family']]:<15} pass {_ci(v['pass_rate'])}  all drawn {_ci(v['all_drawn'])}  "
                  f"({v['pass_rate']['pairs']} pairs)")
    print("\n" + WORD_ORDER_NOTE)


# ------------------------------------------------------------------ command line

PHASES = {"generate": generate, "score": score, "analyze": analyze}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("phase", choices=list(PHASES))
    ap.add_argument("--model", default="clip", help='generate: "clip", or a connector checkpoint folder')
    ap.add_argument("--name", default=None, help="generate: short model name for a connector (bert, t5, clip-connector)")
    ap.add_argument("--only", default=None, help="score: only this model's images")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts, taken in turn from the families")
    ap.add_argument("--group-repo", type=Path, default=GROUP_REPO, help="local copy of the group repo (read only)")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    PHASES[a.phase](a)
