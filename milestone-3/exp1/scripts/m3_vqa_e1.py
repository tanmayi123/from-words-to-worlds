"""VQAScore for E1: the four text encoders on eval_500, seed_ids 0, 1 and 2.

Run with the `vqa` environment, like scripts/m3_vqa.py, whose judge (CLIP-FlanT5-XL from t2v_metrics) this
script reuses unchanged.

    python scripts/m3_vqa_e1.py score   --roots data/for_drive data/m3_e1_shared
    python scripts/m3_vqa_e1.py compare

score:   every picture of an eval_500 caption with seed_id 0, 1 or 2 at DDIM 30 steps, guidance 7.5, found in
         the run folders under --roots (a run folder holds an images.csv and its pictures, zipped or loose).
         Pictures the safety checker flagged are skipped. Each picture is scored against its full caption
         with the package's default question, 'Does this figure show "{caption}"? Please answer yes or no.',
         and the score is the probability of "Yes". One file per model: Results/m3_vqa/e1_vqa_<model>.csv.
         Resumable.
compare: the four paired comparisons, with a paired bootstrap over captions (all seeds of a caption stay
         together), 2,000 resamples, seed 0. Writes Results/m3_vqa/e1_readings_vqascore.csv and
         e1_vqa_summary.json.
"""
import argparse
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_vqa as base  # noqa: E402

ROOT = base.ROOT
OUT = base.OUT
SPLIT = ROOT / "Results" / "m2_splits" / "eval_500.csv"
PICS = ROOT / "data" / "m3_vqa" / "e1_pics"

MODELS = {
    "clip": "ddim-leading-s30-g7.5",
    "clip-connector": "clip-connector-ddim-leading-s30-g7.5",
    "bert": "bert-ddim-leading-s30-g7.5",
    "t5": "t5-ddim-leading-s30-g7.5",
}
SEED_IDS = ("0", "1", "2")
QUESTION_TEMPLATE = 'Does this figure show "{}"? Please answer yes or no.'  # the package's default
ANSWER_TEMPLATE = "Yes"
COLUMNS = ["config_id", "split", "caption_idx", "seed_id", "vqascore"]

COMPARISONS = [
    ("(a) clip-connector vs clip", "clip-connector", "clip"),
    ("(b) bert vs clip-connector", "bert", "clip-connector"),
    ("(c) t5 vs clip-connector", "t5", "clip-connector"),
    ("(d) t5 vs bert", "t5", "bert"),
]
MEASURE = "VQAScore [secondary]"
MARGIN = 0.01
RESAMPLES = 2000
BOOT_SEED = 0
READING_COLUMNS = ["measure", "comparison", "n", "diff", "ci95_lo", "ci95_hi", "interval_level", "adj_lo",
                   "adj_hi", "p", "p_holm", "ci90_lo", "ci90_hi", "margin", "reading"]


def captions():
    return {r["caption_idx"]: r["caption"] for r in base.read(SPLIT)}


def flagged(value):
    return str(value).strip().lower() in ("1", "true")


# ---------------------------------------------------------------------------------------------- run folders

def run_folders(roots):
    out = []
    for root in roots:
        root = Path(root)
        if not root.is_absolute():
            root = ROOT / root
        if root.exists():
            out += sorted(p.parent for p in root.rglob("images.csv"))
    return out


class Run:
    """One run folder: its images.csv and a way to get a picture as a file on disk."""

    def __init__(self, folder):
        self.folder = folder
        self.rows = base.read(folder / "images.csv")
        self.zips = {}
        self.loose = None

    def _zip(self, seed_id):
        for name in ("images.zip", f"images_s{seed_id}.zip"):
            q = self.folder / name
            if q.exists():
                if q not in self.zips:
                    z = zipfile.ZipFile(q)
                    self.zips[q] = (z, set(z.namelist()))
                return self.zips[q]
        return None

    def picture(self, row):
        """Path of the picture on disk, unpacking it from the run's zip when needed; None if it is not there."""
        rel = row["file"].replace("\\", "/")
        for q in (self.folder / "images" / rel, self.folder / rel):
            if q.exists():
                return q
        z = self._zip(row["seed_id"])
        if z:
            zf, names = z
            for member in ("images/" + rel, rel):
                if member in names:
                    dest = PICS / self.folder.name / rel
                    if not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(zf.read(member))
                    return dest
        if self.loose is None:
            self.loose = {}
            for q in self.folder.rglob("*.png"):
                self.loose.setdefault((q.parent.name, q.name), q)
        return self.loose.get((Path(rel).parent.name, Path(rel).name))


def collect(roots):
    """Per model: the pictures to score, the flagged ones, and what is missing."""
    caps = captions()
    found = {m: {} for m in MODELS}
    notes = {m: dict(flagged=[], duplicates=0, file_missing=[]) for m in MODELS}
    by_config = {c: m for m, c in MODELS.items()}
    for folder in run_folders(roots):
        run = Run(folder)
        for r in run.rows:
            model = by_config.get(r["config_id"])
            if model is None or r["split"] not in ("eval_500", "eval_2000"):
                continue
            if r["key"] not in caps or r["seed_id"] not in SEED_IDS:
                continue
            k = (r["key"], r["seed_id"])
            if k in found[model] or k in {(a, b) for a, b, _ in notes[model]["flagged"]}:
                notes[model]["duplicates"] += 1
                continue
            if flagged(r["flagged"]):
                notes[model]["flagged"].append((r["key"], r["seed_id"], folder.name))
                continue
            found[model][k] = (run, r)
    return caps, found, notes


# ---------------------------------------------------------------------------------------------------- score

def score(args):
    caps, found, notes = collect(args.roots)
    OUT.mkdir(parents=True, exist_ok=True)
    plan = {}
    for model in MODELS:
        path = OUT / f"e1_vqa_{model}.csv"
        done = {(r["caption_idx"], r["seed_id"]) for r in base.read(path)} if path.exists() else set()
        todo = [k for k in sorted(found[model], key=lambda k: (int(k[1]), int(k[0]))) if k not in done]
        expected = len(caps) * len(SEED_IDS)
        have = len(found[model]) + len(notes[model]["flagged"])
        print(f"{model}: {expected} expected, {len(found[model])} to use, {len(notes[model]['flagged'])} flagged, "
              f"{expected - have} not in any run folder, {len(done)} already scored, {len(todo)} to score",
              flush=True)
        plan[model] = (path, todo)
    if args.dry:
        return
    total = sum(len(t) for _, t in plan.values())
    if args.limit:
        total = min(total, args.limit * len(MODELS))
    if total == 0:
        return
    judge = base.Judge(args.device)
    n, t0 = 0, time.time()
    for model, (path, todo) in plan.items():
        if args.limit:
            todo = todo[:args.limit]
        for k in todo:
            run, r = found[model][k]
            pic = run.picture(r)
            if pic is None:
                notes[model]["file_missing"].append(k)
                print(f"{model}: picture missing for caption {k[0]} seed_id {k[1]} in {run.folder.name}", flush=True)
                continue
            out = judge.model.forward(images=[str(pic)], texts=[caps[k[0]]],
                                      question_template=QUESTION_TEMPLATE, answer_template=ANSWER_TEMPLATE)
            s = float(out.float().cpu()[0])
            base.append(path, COLUMNS, [dict(config_id=r["config_id"], split=r["split"], caption_idx=k[0],
                                             seed_id=k[1], vqascore=f"{s:.6f}")])
            n += 1
            if n % 250 == 0 or n == total:
                el = time.time() - t0
                print(f"[{el / 60:5.1f} min] {n}/{total}, {el / n:.3f} s per picture", flush=True)
    el = time.time() - t0
    print(f"done: {n} pictures in {el:.0f} s, {el / max(n, 1):.3f} s per picture", flush=True)
    timing = OUT / "e1_vqa_timing.json"
    log = json.loads(timing.read_text()) if timing.exists() else []
    log.append(dict(pictures=n, seconds=round(el, 1), seconds_per_picture=round(el / max(n, 1), 4),
                    finished=time.strftime("%Y-%m-%d %H:%M:%S")))
    timing.write_text(json.dumps(log, indent=1))


# -------------------------------------------------------------------------------------------------- compare

def load_scores():
    out = {}
    for model in MODELS:
        path = OUT / f"e1_vqa_{model}.csv"
        out[model] = {(r["caption_idx"], r["seed_id"]): float(r["vqascore"]) for r in base.read(path)} \
            if path.exists() else {}
    return out


def reading(ci95, ci90):
    if ci95[0] > 0 or ci95[1] < 0:
        return "DIFFERENT"
    if ci90[0] > -MARGIN and ci90[1] < MARGIN:
        return "EQUIVALENT"
    return "NOT_SHOWN"


def paired_bootstrap(a, b):
    """a, b: {(caption, seed_id): score}. Pairs where both sides exist; captions are resampled whole."""
    import numpy as np
    pairs = sorted(set(a) & set(b))
    caps = sorted({k[0] for k in pairs}, key=int)
    index = {c: i for i, c in enumerate(caps)}
    sums = np.zeros(len(caps))
    counts = np.zeros(len(caps))
    for k in pairs:
        sums[index[k[0]]] += a[k] - b[k]
        counts[index[k[0]]] += 1
    diff = sums.sum() / counts.sum()
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(caps), size=(RESAMPLES, len(caps)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    ci95 = np.percentile(boot, [2.5, 97.5])
    ci90 = np.percentile(boot, [5, 95])
    p = min(1.0, 2 * min((np.sum(boot <= 0) + 1) / (RESAMPLES + 1), (np.sum(boot >= 0) + 1) / (RESAMPLES + 1)))
    return dict(n=len(pairs), captions=len(caps), diff=float(diff), ci95=[float(x) for x in ci95],
                ci90=[float(x) for x in ci90], p=float(p))


def compare(args):
    scores = load_scores()
    means = {m: (sum(s.values()) / len(s) if s else None) for m, s in scores.items()}
    rows, detail = [], {}
    for label, first, second in COMPARISONS:
        r = paired_bootstrap(scores[first], scores[second])
        detail[label] = r
        rows.append(dict(measure=MEASURE, comparison=label, n=r["n"], diff=r["diff"], ci95_lo=r["ci95"][0],
                         ci95_hi=r["ci95"][1], interval_level=0.95, adj_lo=r["ci95"][0], adj_hi=r["ci95"][1],
                         p=r["p"], p_holm=r["p"], ci90_lo=r["ci90"][0], ci90_hi=r["ci90"][1], margin=MARGIN,
                         reading=reading(r["ci95"], r["ci90"])))
    with open(OUT / "e1_readings_vqascore.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=READING_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    summary = dict(model=base.MODEL, t2v_metrics=base.importlib.metadata.version("t2v_metrics"),
                   question_template=QUESTION_TEMPLATE, answer_template=ANSWER_TEMPLATE, text="the full caption",
                   seed_ids=list(SEED_IDS), resamples=RESAMPLES, bootstrap_seed=BOOT_SEED, margin=MARGIN,
                   pictures={m: len(s) for m, s in scores.items()}, mean_vqascore=means, comparisons=detail)
    (OUT / "e1_vqa_summary.json").write_text(json.dumps(summary, indent=1))
    for m in MODELS:
        print(f"{m}: {len(scores[m])} pictures, mean VQAScore {means[m]:.4f}" if scores[m] else f"{m}: no scores")
    for r in rows:
        print(f"{r['comparison']}: n {r['n']}, diff {r['diff']:+.4f}, 95% {r['ci95_lo']:+.4f} to {r['ci95_hi']:+.4f}, "
              f"90% {r['ci90_lo']:+.4f} to {r['ci90_hi']:+.4f}, p {r['p']:.4f}, {r['reading']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["score", "compare"])
    ap.add_argument("--roots", nargs="+", default=["data/for_drive", "data/m3_e1_shared"])
    ap.add_argument("--limit", type=int, default=0, help="score at most this many pictures per model")
    ap.add_argument("--dry", action="store_true", help="only list what would be scored")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    {"score": score, "compare": compare}[args.phase](args)


if __name__ == "__main__":
    main()
