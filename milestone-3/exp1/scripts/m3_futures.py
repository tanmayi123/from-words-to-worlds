"""Milestone 3, possible futures (E2): when is a missing object lost for good?

Pre-registered in docs/m3_preregistration.md, section 3, before any future existed. Every number
this script reports is read by the rules fixed there.

Paintings. Every M2 prospective painting (eval_2000 rows 1000 to 1999, seed_ids 3, 4 and 5) with at
least one labelled object judged missing and not blacked out (failing), and 100 paintings in which
every object was found (controls), drawn at random (seed 0) so that their numbers of objects follow
the failing paintings' distribution. Each painting is repainted with the group anchor and must
equal its stored picture pixel for pixel; one that does not gets no futures and is counted.

Futures. From the starting noise and from the states after 4, 8 and 12 steps, six futures each: the
painting's own state up to the rewind point, then DDIM at eta 1 to the end, the continuation noise
drawn on the CPU from int("9" + seed_id + caption_idx as 5 digits + rewind step as 2 digits +
future number). Same caption and seed as the original, so the futures from the starting noise
start from the painting's own noise: the regeneration baseline, with the same sampler.

Phases, each resumable; each takes --limit N (only the first N selected paintings):
  select    selection.csv: the failing and control paintings
  paint     originals.csv (the repaint check) and futures.csv; pictures in data/m3_futures/
  judge     judges.csv: the M2 judges on every future, for the painting's labelled objects
  score     scores.csv: LPIPS (AlexNet) from every future to its original; kept = lpips < 0.40
  analyze   summary.json and curves.csv: H1 to H4 and the side-by-side failing and control
            curves; figures/ q by rewind point, and q aligned on the commit step

Run from the project folder:
  python scripts/m3_futures.py select
  python scripts/m3_futures.py paint
  python scripts/m3_futures.py judge
  python scripts/m3_futures.py score
  python scripts/m3_futures.py analyze
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m2_detector as md  # noqa: E402
import m2_timing as mt  # noqa: E402
from w2w import m2_protocol as m2  # noqa: E402
from w2w.paths import DATA, RESULTS  # noqa: E402

SPLIT = md.SPLIT                                   # eval_2000
CFG = md.CFG                                       # the group anchor: DDIM, leading spacing, 30 steps, guidance 7.5
SEED_IDS = md.PARTS["prospective"]["seed_ids"]     # 3, 4, 5
AT = (0, 4, 8, 12)                                 # rewind points: steps kept from the original before a future starts
N_FUTURES = 6
ETA = 1.0
N_CONTROLS, CONTROL_SEED = 100, 0
KEEP_TH = 0.40                                     # LPIPS under this keeps the picture (M1's threshold)
N_BOOT, BOOT_SEED = 2000, 0
N_SHUFFLE, SHUFFLE_SEED = 2000, 0
H2_COMMIT = (1, 12)                                # H2 uses missing objects whose commit step lies in this range
H3_AT, H3_RATIO = 8, 0.6
H4_LEVEL = 0.9
ALPHA = 0.05
OUT = RESULTS / "m3_futures"
PICS = DATA / "m3_futures"
DET = RESULTS / "m2_detector"
OBJ_KEY = ["seed_id", "caption_idx", "category", "word_start"]
PAINT_KEY = ["seed_id", "caption_idx"]
FUTURE_KEY = PAINT_KEY + ["at", "future"]

SELECTION, ORIGINALS, FUTURES = OUT / "selection.csv", OUT / "originals.csv", OUT / "futures.csv"
JUDGES, SCORES = OUT / "judges.csv", OUT / "scores.csv"
SELECTION_COLUMNS = ["seed_id", "caption_idx", "caption", "group", "n_objects"]
ORIGINAL_COLUMNS = ["seed_id", "caption_idx", "seed", "flagged", "seconds", "same_original", "max_pixel_diff"]
FUTURE_COLUMNS = ["seed_id", "caption_idx", "at", "future", "noise_seed", "flagged", "seconds", "same_original"]
JUDGE_COLUMNS = ["seed_id", "caption_idx", "at", "future", "category", "word_start", "frcnn", "retina", "owl",
                 "present"]
SCORE_COLUMNS = ["seed_id", "caption_idx", "at", "future", "lpips", "kept"]


# ------------------------------------------------------------------ names and seeds

def noise_seed(seed_id: int, caption_idx: int, at: int, future: int) -> int:
    """The continuation noise's seed: int("9" + seed_id + caption_idx as 5 digits + rewind step as
    2 digits + future number). Every part has a fixed width, so distinct futures get distinct seeds."""
    seed_id, caption_idx, at, future = int(seed_id), int(caption_idx), int(at), int(future)
    if not (0 <= seed_id <= 9 and 0 <= caption_idx < 100000 and 0 <= at < 100 and 0 <= future <= 9):
        raise ValueError(f"seed_id, caption_idx, at or future out of range: {seed_id}, {caption_idx}, {at}, {future}")
    return int("9" + str(seed_id) + f"{caption_idx:05d}" + f"{at:02d}" + str(future))


def pic_dir(seed_id: int, caption_idx: int) -> Path:
    return PICS / f"s{int(seed_id)}" / str(int(caption_idx))


def future_path(seed_id: int, caption_idx: int, at: int, future: int) -> Path:
    return pic_dir(seed_id, caption_idx) / f"a{int(at):02d}_f{int(future)}.png"


def all_futures() -> list[tuple[int, int]]:
    return [(at, f) for at in AT for f in range(N_FUTURES)]


# ------------------------------------------------------------------ phase 1: select

def labelled_objects() -> pd.DataFrame:
    """Every labelled object of the M2 prospective paintings: missing on the finished picture (the M2
    judges, from the locked test's scores.csv) and its M2 commit step (r 0.8)."""
    s = pd.read_csv(DET / "prospective" / "scores.csv", usecols=OBJ_KEY + ["missing"])
    f = pd.read_csv(DET / "features_prospective.csv", usecols=OBJ_KEY + ["commit_08"])
    return s.merge(f, on=OBJ_KEY, how="left", validate="one_to_one")


def prospective_paintings() -> pd.DataFrame:
    """One row per M2 prospective painting: flagged (blacked out by the safety checker), the number of
    labelled objects with a judged label, how many of them are missing, and the caption."""
    caps = pd.concat([pd.read_csv(DET / "runs" / f"prospective__s{s}" / "captions.csv") for s in SEED_IDS])
    objs = labelled_objects()
    per = objs.groupby(PAINT_KEY).agg(n_objects=("missing", "size"), n_missing=("missing", "sum")).reset_index()
    p = caps[PAINT_KEY + ["flagged", "n_objects"]].rename(columns={"n_objects": "n_recorded"})
    p = p.merge(per, on=PAINT_KEY, how="left", validate="one_to_one")
    p[["n_objects", "n_missing"]] = p[["n_objects", "n_missing"]].fillna(0).astype(int)
    shown = p[p.flagged == 0]
    assert (shown.n_objects == shown.n_recorded).all(), "a painting's judged objects differ from its recorded objects"
    p["caption"] = p.caption_idx.map(mt.load_split(SPLIT).set_index("caption_idx").caption)
    assert p.caption.notna().all()
    return p.drop(columns="n_recorded")


def control_quota(counts: dict, total: int = N_CONTROLS) -> dict:
    """`total` controls shared out over numbers of objects in proportion to `counts` (number of objects
    -> failing paintings), by largest remainder; ties go to the smaller number of objects."""
    n = sum(counts.values())
    if n == 0:
        raise ValueError("no failing paintings to match")
    raw = {k: total * v / n for k, v in counts.items()}
    quota = {k: int(np.floor(r)) for k, r in raw.items()}
    left = total - sum(quota.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - quota[k]), k))[:left]:
        quota[k] += 1
    return {int(k): v for k, v in sorted(quota.items()) if v > 0}


def choose(paintings: pd.DataFrame, n_controls: int = N_CONTROLS, seed: int = CONTROL_SEED) -> pd.DataFrame:
    """Failing paintings (not flagged, at least one object missing) and controls (not flagged, every
    object found), the controls drawn at random so their numbers of objects follow the failing ones'."""
    shown = paintings[(paintings.flagged == 0) & (paintings.n_objects > 0)]
    failing = shown[shown.n_missing > 0]
    pool = shown[shown.n_missing == 0]
    quota = control_quota(failing.n_objects.value_counts().to_dict(), n_controls)
    rng = np.random.default_rng(seed)
    picks = []
    for k, want in quota.items():
        cand = pool[pool.n_objects == k].sort_values(PAINT_KEY)
        if len(cand) < want:
            raise ValueError(f"only {len(cand)} control paintings with {k} objects, {want} needed")
        picks.append(cand.iloc[np.sort(rng.choice(len(cand), size=want, replace=False))].assign(group="control"))
    sel = pd.concat([failing.assign(group="failing")] + picks, ignore_index=True)
    return sel.sort_values(PAINT_KEY).reset_index(drop=True)


def select(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if SELECTION.exists():
        s = pd.read_csv(SELECTION)
        print(f"select: {SELECTION.name} exists ({(s.group == 'failing').sum()} failing, "
              f"{(s.group == 'control').sum()} controls); left as it is", flush=True)
        return
    p = prospective_paintings()
    sel = choose(p)
    sel[SELECTION_COLUMNS].to_csv(SELECTION, index=False, lineterminator="\n")
    f, c = sel[sel.group == "failing"], sel[sel.group == "control"]
    print(f"select: {len(p)} prospective paintings, {int(p.flagged.sum())} blacked out; "
          f"{len(f)} failing ({int(f.n_missing.sum())} missing objects of {int(f.n_objects.sum())}), "
          f"{len(c)} controls", flush=True)
    print("  objects per painting, failing:", f.n_objects.value_counts().sort_index().to_dict(),
          " controls:", c.n_objects.value_counts().sort_index().to_dict(), flush=True)
    if args.limit:
        print(f"  (--limit {args.limit} has no effect on select: later phases take the first {args.limit})")


def selection(limit: int | None = None) -> pd.DataFrame:
    if not SELECTION.exists():
        raise SystemExit("selection.csv is missing: run select first")
    s = pd.read_csv(SELECTION)
    return s.head(limit) if limit else s


# ------------------------------------------------------------------ phase 2: paint

def keep_complete(path: Path, expected: dict, cols: list[str]) -> set:
    """Drop the rows of any painting in `expected` that has fewer or more rows than expected (a run cut
    off while writing it) and return the paintings that are complete. Paintings outside `expected`
    (beyond a --limit) are left as they are."""
    if not path.exists():
        return set()
    d = pd.read_csv(path)
    n = {(int(a), int(b)): int(v) for (a, b), v in d.groupby(PAINT_KEY).size().items()}
    good = {k for k, v in n.items() if expected.get(k) == v}
    bad = {k for k in n if k in expected and k not in good}
    if bad:
        keep = [(int(a), int(b)) not in bad for a, b in zip(d.seed_id, d.caption_idx)]
        d[keep][cols].to_csv(path, index=False, lineterminator="\n")
        print(f"  {path.name}: dropped the rows of {len(bad)} incomplete paintings", flush=True)
    return good


def paint(args) -> None:
    import torch
    from PIL import Image
    from w2w.rewind import Painter
    sel = selection(args.limit)
    OUT.mkdir(parents=True, exist_ok=True)
    origs = pd.read_csv(ORIGINALS) if ORIGINALS.exists() else pd.DataFrame(columns=ORIGINAL_COLUMNS)
    checked = {(int(a), int(b)): int(s) for a, b, s in zip(origs.seed_id, origs.caption_idx, origs.same_original)}
    futs = pd.read_csv(FUTURES) if FUTURES.exists() else pd.DataFrame(columns=FUTURE_COLUMNS)
    done = {tuple(int(v) for v in t) for t in futs[FUTURE_KEY].itertuples(index=False)}
    todo = []
    for r in sel.itertuples(index=False):
        k = (int(r.seed_id), int(r.caption_idx))
        if checked.get(k) == 0:
            continue                                   # repaint differs from the stored picture: no futures
        want = [(at, f) for at, f in all_futures() if k + (at, f) not in done]
        if want or k not in checked:
            todo.append((r, want))
    n_fut = sum(len(w) for _, w in todo)
    print(f"paint: {len(sel)} paintings selected, {len(todo)} to paint, {n_fut} futures to make", flush=True)
    if not todo:
        return
    pipe = m2.load_pipeline(args.device)
    painter = Painter(pipe, args.device, CFG.steps, CFG.guidance, spacing=CFG.schedule, cpu_noise=True)

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()

    t0, made, secs = time.time(), 0, 0.0
    for i, (r, want) in enumerate(todo, 1):
        sid, cap = int(r.seed_id), int(r.caption_idx)
        seed = m2.seed_for(cap, sid)
        sync()
        t1 = time.perf_counter()
        original = painter.paint(r.caption, seed, record=True, previews=False, safe=True)
        sync()
        dt = time.perf_counter() - t1
        ref = np.asarray(Image.open(md.image_path(cap, sid)).convert("RGB"), dtype=np.int16)
        diff = int(np.abs(np.asarray(original.final, dtype=np.int16) - ref).max())
        same = int(diff == 0)
        d = pic_dir(sid, cap)
        d.mkdir(parents=True, exist_ok=True)
        original.final.save(d / "original.png")
        if (sid, cap) in checked:
            if checked[(sid, cap)] != same:
                raise SystemExit(f"seed_id {sid} caption {cap}: the repaint check changed between runs; stop and report")
        else:
            md.append_csv(ORIGINALS, [{"seed_id": sid, "caption_idx": cap, "seed": seed, "flagged": int(original.flagged),
                                       "seconds": round(dt, 3), "same_original": same, "max_pixel_diff": diff}],
                          ORIGINAL_COLUMNS)
            checked[(sid, cap)] = same
        if not same:
            print(f"  seed_id {sid} caption {cap}: the repaint differs from the stored picture (largest pixel "
                  f"difference {diff}); no futures", flush=True)
            continue
        for at, f in want:
            ns = noise_seed(sid, cap, at, f)
            sync()
            t1 = time.perf_counter()
            tl = painter.paint(r.caption, seed, branch_from=original, at=at, eta=ETA, noise_seed=ns,
                               eta_noise_cpu=True, record=False, previews=False, safe=True)
            sync()
            dt = time.perf_counter() - t1
            tl.final.save(future_path(sid, cap, at, f))
            md.append_csv(FUTURES, [{"seed_id": sid, "caption_idx": cap, "at": at, "future": f, "noise_seed": ns,
                                     "flagged": int(tl.flagged), "seconds": round(dt, 3), "same_original": same}],
                          FUTURE_COLUMNS)
            made, secs = made + 1, secs + dt
        if i % 10 == 0 or i == len(todo):
            print(f"[{(time.time() - t0) / 60:6.1f} min] paint: {i}/{len(todo)} paintings, {made} futures, "
                  f"{secs / max(made, 1):.2f} s per future", flush=True)
    o = pd.read_csv(ORIGINALS)
    o = o.merge(sel[PAINT_KEY], on=PAINT_KEY)
    print(f"paint done: {made} futures in {(time.time() - t0) / 60:.1f} min; repaints equal to the stored picture "
          f"{int(o.same_original.sum())} of {len(o)}", flush=True)


# ------------------------------------------------------------------ phase 3: judge

def painted(sel: pd.DataFrame) -> pd.DataFrame:
    """The selected paintings whose repaint equals the stored picture and whose futures are all made."""
    if not (ORIGINALS.exists() and FUTURES.exists()):
        raise SystemExit("run paint first")
    o = pd.read_csv(ORIGINALS)
    n = pd.read_csv(FUTURES).groupby(PAINT_KEY).size().rename("n_futures").reset_index()
    p = sel.merge(o[PAINT_KEY + ["same_original"]], on=PAINT_KEY, how="left").merge(n, on=PAINT_KEY, how="left")
    p["n_futures"] = p.n_futures.fillna(0).astype(int)
    return p[(p.same_original == 1) & (p.n_futures == len(AT) * N_FUTURES)]


def judge(args, batch: int = 8) -> None:
    from PIL import Image
    sel = selection(args.limit)
    ready = painted(sel)
    objs = labelled_objects()
    want = {k: g for k, g in objs.groupby(PAINT_KEY)}
    expected = {(int(a), int(b)): len(AT) * N_FUTURES * len(want[(a, b)])
                for a, b in zip(ready.seed_id, ready.caption_idx)}
    done = keep_complete(JUDGES, expected, JUDGE_COLUMNS)
    todo = [(int(a), int(b)) for a, b in zip(ready.seed_id, ready.caption_idx) if (int(a), int(b)) not in done]
    print(f"judge: {len(sel)} paintings selected, {len(ready)} painted, {len(todo)} to judge "
          f"({len(todo) * len(AT) * N_FUTURES} futures)", flush=True)
    if not todo:
        return
    j = mt.Judges(args.device)
    t0 = time.time()
    for i, (sid, cap) in enumerate(todo, 1):
        keys = all_futures()
        ims = [Image.open(future_path(sid, cap, at, f)).convert("RGB") for at, f in keys]
        scores = []
        for b in range(0, len(ims), batch):
            scores += j.scores(ims[b:b + batch])
        rows = []
        for (at, f), sc in zip(keys, scores):
            for o in want[(sid, cap)].itertuples(index=False):
                fr, re, ow = (round(v, 4) for v in sc[o.category])
                rows.append({"seed_id": sid, "caption_idx": cap, "at": at, "future": f, "category": o.category,
                             "word_start": int(o.word_start), "frcnn": fr, "retina": re, "owl": ow,
                             "present": int(mt.judge_group(fr, ow) == "present")})
        md.append_csv(JUDGES, rows, JUDGE_COLUMNS)
        if i % 10 == 0 or i == len(todo):
            print(f"[{(time.time() - t0) / 60:6.1f} min] judge: {i}/{len(todo)} paintings, "
                  f"{(time.time() - t0) / (i * len(keys)):.3f} s per future", flush=True)
    print(f"judge done: {len(todo)} paintings in {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ phase 4: score

class Lpips:
    """AlexNet LPIPS on the full 512 x 512 pictures, set up exactly as in the rescue pilot."""

    def __init__(self, device: str):
        import lpips
        import torch
        self.torch = torch
        self.net = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
        self.device = device

    def _t(self, img):
        x = self.torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0)
        return x.permute(2, 0, 1)[None].to(self.device)

    def distance(self, a, b) -> float:
        with self.torch.no_grad():
            return float(self.net(self._t(a), self._t(b)).item())


def score(args) -> None:
    from PIL import Image
    sel = selection(args.limit)
    ready = painted(sel)
    expected = {(int(a), int(b)): len(AT) * N_FUTURES for a, b in zip(ready.seed_id, ready.caption_idx)}
    done = keep_complete(SCORES, expected, SCORE_COLUMNS)
    todo = [k for k in expected if k not in done]
    print(f"score: {len(sel)} paintings selected, {len(ready)} painted, {len(todo)} to score", flush=True)
    if not todo:
        return
    m = Lpips(args.device)
    t0 = time.time()
    for i, (sid, cap) in enumerate(todo, 1):
        orig = Image.open(pic_dir(sid, cap) / "original.png")
        rows = []
        for at, f in all_futures():
            d = round(m.distance(orig, Image.open(future_path(sid, cap, at, f))), 6)
            rows.append({"seed_id": sid, "caption_idx": cap, "at": at, "future": f, "lpips": d, "kept": int(d < KEEP_TH)})
        md.append_csv(SCORES, rows, SCORE_COLUMNS)
        if i % 25 == 0 or i == len(todo):
            print(f"[{(time.time() - t0) / 60:6.1f} min] score: {i}/{len(todo)} paintings", flush=True)
    print(f"score done: {len(todo)} paintings in {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ phase 5: analyze (the statistics)

def boot_mean(df: pd.DataFrame, col: str, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, np.ndarray]:
    """The mean of `col` over the rows, and its bootstrap distribution resampling captions (a caption's
    seeds, objects and futures move together)."""
    if df.empty:
        return float("nan"), np.array([])
    g = df.groupby("caption_idx")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(g), size=(n_boot, len(g)))
    return float(s.sum() / c.sum()), s[idx].sum(1) / c[idx].sum(1)


def boot_ratio(df: pd.DataFrame, num: str, den: str, n_boot: int = N_BOOT,
               seed: int = BOOT_SEED) -> tuple[float, np.ndarray]:
    """mean(num) / mean(den) over the same rows, and its bootstrap distribution resampling captions."""
    if df.empty:
        return float("nan"), np.array([])
    g = df.groupby("caption_idx")[[num, den]].sum()
    a, b = g[num].to_numpy(float), g[den].to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(g), size=(n_boot, len(g)))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = a[idx].sum(1) / b[idx].sum(1)
        point = a.sum() / b.sum()
    return float(point), boot


def ci95(boot: np.ndarray) -> list:
    if boot.size == 0 or np.all(np.isnan(boot)):
        return [None, None]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return [_r(lo), _r(hi)]


def _r(x, k: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def holm(p: dict) -> dict:
    """Holm-adjusted p-values for one family (missing p-values count as 1)."""
    names = sorted(p, key=lambda k: (1.0 if p[k] is None or np.isnan(p[k]) else p[k]))
    m, run, out = len(names), 0.0, {}
    for i, k in enumerate(names):
        pk = 1.0 if p[k] is None or np.isnan(p[k]) else p[k]
        run = max(run, min(1.0, (m - i) * pk))
        out[k] = run
    return out


def d_values(q: np.ndarray, c: np.ndarray) -> np.ndarray:
    """H2's D for each object: mean q at rewind points before its commit step c minus mean q at
    rewind points at or after it. q has one column per rewind point in AT."""
    at = np.asarray(AT)
    before = at[None, :] < np.asarray(c, dtype=float)[:, None]
    after = ~before
    return (q * before).sum(1) / before.sum(1) - (q * after).sum(1) / after.sum(1)


def aligned_means(q: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean q at each value of (rewind point minus commit step): the x values, the means and the counts."""
    x = (np.asarray(AT)[None, :] - np.asarray(c, dtype=int)[:, None]).ravel()
    lo = int(min(AT) - H2_COMMIT[1])
    xs = np.arange(lo, int(max(AT) - H2_COMMIT[0]) + 1)
    n = np.bincount(x - lo, minlength=xs.size)
    s = np.bincount(x - lo, weights=q.ravel(), minlength=xs.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        return xs, s / n, n


Q_COLS = [f"q_{a:02d}" for a in AT]


def analyze_tables(obj: pd.DataFrame, fut: pd.DataFrame, n_boot: int = N_BOOT, n_shuffle: int = N_SHUFFLE) -> tuple:
    """The pre-registered tests on two tables.

    obj: one row per labelled object of an analyzed painting, with seed_id, caption_idx, category,
         group (failing or control), missing (in the original), commit_08 and q_00, q_04, q_08, q_12
         (the share of the six futures from that rewind point in which the object is present).
    fut: one row per future, with seed_id, caption_idx, group, at, future, fix (every object missing
         in the original is present; failing paintings only), all_found and kept (lpips < 0.40).

    Returns (summary dict, curves DataFrame, aligned dict for the figure)."""
    out = {}
    miss = obj[(obj.group == "failing") & (obj.missing == 1)].copy()
    found_f = obj[(obj.group == "failing") & (obj.missing == 0)]
    ctrl = obj[obj.group == "control"]

    # H1: q falls from the starting noise to the state after 12 steps, for missing objects
    miss["drop"] = miss.q_00 - miss.q_12
    stat, boot = boot_mean(miss, "drop", n_boot)
    p1 = float(np.mean(boot <= 0)) if boot.size else float("nan")
    out["H1"] = {"statistic": "mean of q(0) - q(12) over missing objects", "estimate": _r(stat), "ci95": ci95(boot),
                 "p_one_sided": _r(p1), "q0": _r(miss.q_00.mean()), "q12": _r(miss.q_12.mean()),
                 "n_objects": int(len(miss)), "n_captions": int(miss.caption_idx.nunique())}

    # H2: the commit step marks the point of no return (placebo: commit steps shuffled within class)
    lo, hi = H2_COMMIT
    el = miss[(miss.commit_08 >= lo) & (miss.commit_08 <= hi)].reset_index(drop=True)
    q = el[Q_COLS].to_numpy(float)
    c = el.commit_08.to_numpy(int)
    el["D"] = d_values(q, c) if len(el) else []
    stat2, boot2 = boot_mean(el, "D", n_boot)
    xs, obs_al, n_al = aligned_means(q, c) if len(el) else (np.array([]), np.array([]), np.array([]))
    placebo = np.full(n_shuffle, np.nan)
    pl_al = np.full((n_shuffle, xs.size), np.nan)
    if len(el):
        rng = np.random.default_rng(SHUFFLE_SEED)
        groups = [np.flatnonzero(el.category.to_numpy() == k) for k in sorted(el.category.unique())]
        for b in range(n_shuffle):
            cs = c.copy()
            for ix in groups:
                cs[ix] = c[ix][rng.permutation(ix.size)]
            placebo[b] = d_values(q, cs).mean()
            pl_al[b] = aligned_means(q, cs)[1]
    p2 = float(np.mean(placebo >= stat2 - 1e-12)) if len(el) else float("nan")
    out["H2"] = {"statistic": "mean D over missing objects with commit step 1 to 12", "estimate": _r(stat2),
                 "ci95": ci95(boot2), "p_placebo": _r(p2), "placebo_mean": _r(np.nanmean(placebo)) if len(el) else None,
                 "placebo_95_range": ci95(placebo), "n_shuffles": int(n_shuffle) if len(el) else 0,
                 "n_objects": int(len(el)), "n_captions": int(el.caption_idx.nunique()),
                 "n_missing_outside_range": int(len(miss) - len(el)),
                 "n_classes": int(el.category.nunique())}

    # H3: rewinding to step 8 keeps the picture better than regeneration
    ff = fut[fut.group == "failing"].copy()
    ff["fix_keep"] = (ff.fix.astype(bool) & ff.kept.astype(bool)).astype(float)
    ff["fix"] = ff.fix.astype(float)
    per = ff.groupby(PAINT_KEY + ["at"])[["fix", "fix_keep", "kept"]].mean().unstack("at")
    if len(per):
        pp = pd.DataFrame({"fk0": per[("fix_keep", 0)], "fk8": per[("fix_keep", H3_AT)],
                           "fix0": per[("fix", 0)], "fix8": per[("fix", H3_AT)]}).reset_index()
    else:
        pp = pd.DataFrame({k: pd.Series(dtype=float) for k in PAINT_KEY + ["fk0", "fk8", "fix0", "fix8"]})
    pp["diff"] = pp.fk8 - pp.fk0
    sa, ba = boot_mean(pp, "diff", n_boot)
    pa = float(np.mean(ba <= 0)) if ba.size else float("nan")
    sb, bb = boot_ratio(pp, "fix8", "fix0", n_boot)
    pb = float(np.mean(~(bb >= H3_RATIO))) if bb.size else float("nan")     # undefined ratios count against H3
    p3 = max(pa, pb) if not (np.isnan(pa) or np.isnan(pb)) else float("nan")
    out["H3"] = {"a": {"statistic": "mean over failing paintings of (fix-and-keep rate after 8 steps minus from "
                                    "the starting noise)", "estimate": _r(sa), "ci95": ci95(ba), "p": _r(pa),
                       "fix_and_keep_0": _r(pp.fk0.mean()), "fix_and_keep_8": _r(pp.fk8.mean())},
                 "b": {"statistic": "mean fix rate after 8 steps / mean fix rate from the starting noise",
                       "estimate": _r(sb), "ci95": ci95(bb), "p": _r(pb), "fix_0": _r(pp.fix0.mean()),
                       "fix_8": _r(pp.fix8.mean()), "margin": H3_RATIO},
                 "p_one_sided": _r(p3), "n_paintings": int(len(pp)), "n_captions": int(pp.caption_idx.nunique())}

    # Holm across H1, H2 and H3
    adj = holm({"H1": p1, "H2": p2, "H3": p3})
    for h, p in (("H1", p1), ("H2", p2), ("H3", p3)):
        out[h]["p_holm"] = _r(adj[h])
        out[h]["reading"] = "NOT_ESTIMABLE" if np.isnan(p) else ("SUPPORTED" if adj[h] < ALPHA else "NOT_SUPPORTED")

    # H4 (descriptive): in the control paintings, found objects stay found after 12 steps
    s4, b4 = boot_mean(ctrl, "q_12", n_boot)
    ci4 = ci95(b4)
    out["H4"] = {"statistic": "mean q(12) over objects of the control paintings", "estimate": _r(s4), "ci95": ci4,
                 "level": H4_LEVEL, "estimate_at_least_level": bool(s4 >= H4_LEVEL) if np.isfinite(s4) else None,
                 "ci_above_level": bool(ci4[0] >= H4_LEVEL) if ci4[0] is not None else None,
                 "n_objects": int(len(ctrl)), "n_captions": int(ctrl.caption_idx.nunique())}

    # side-by-side curves, failing and control
    rows = []

    def add(series, group, unit, d, col, x, xkind="rewind point"):
        m, b = boot_mean(d, col, n_boot)
        lo_, hi_ = ci95(b)
        rows.append({"series": series, "group": group, "unit": unit, "x_kind": xkind, "x": x, "mean": _r(m),
                     "ci_lo": lo_, "ci_hi": hi_, "placebo_lo": None, "placebo_hi": None, "n": int(len(d)),
                     "n_captions": int(d.caption_idx.nunique()) if len(d) else 0})

    for a, col in zip(AT, Q_COLS):
        add("q, missing objects", "failing", "object", miss, col, a)
        add("q, found objects", "failing", "object", found_f, col, a)
        add("q, objects", "control", "object", ctrl, col, a)
    rates = fut.assign(fix_keep=(fut.fix.fillna(0).astype(bool) & fut.kept.astype(bool)).astype(float),
                       fix=fut.fix.astype(float), kept=fut.kept.astype(float), all_found=fut.all_found.astype(float))
    pr = rates.groupby(PAINT_KEY + ["group", "at"])[["fix", "fix_keep", "kept", "all_found"]].mean().reset_index()
    for a in AT:
        for g in ("failing", "control"):
            d = pr[(pr.group == g) & (pr["at"] == a)]
            if g == "failing":
                add("fix rate", g, "painting", d, "fix", a)
                add("fix-and-keep rate", g, "painting", d, "fix_keep", a)
            add("kept rate", g, "painting", d, "kept", a)
            add("all objects present", g, "painting", d, "all_found", a)
    if len(el):
        al = pd.DataFrame({"caption_idx": np.repeat(el.caption_idx.to_numpy(), len(AT)),
                           "x": (np.asarray(AT)[None, :] - c[:, None]).ravel(), "q": q.ravel()})
        for j, x in enumerate(xs):
            if n_al[j] == 0:
                continue
            add("q, missing objects, aligned on the commit step", "failing", "object", al[al.x == x], "q", int(x),
                "rewind point minus commit step")
            pl = pl_al[:, j]
            if np.isfinite(pl).any():
                rows[-1]["placebo_lo"], rows[-1]["placebo_hi"] = (_r(v) for v in np.nanpercentile(pl, [2.5, 97.5]))
    curves = pd.DataFrame(rows)
    aligned = {"x": xs, "mean": obs_al, "n": n_al, "placebo": pl_al}
    return out, curves, aligned


# ------------------------------------------------------------------ phase 5: analyze (the tables and the run)

def committor(j: pd.DataFrame) -> pd.DataFrame:
    """q for every object and rewind point: the share of its six futures in which it is present.
    j has one row per future and object (OBJ_KEY, at, future, present); the result has OBJ_KEY and
    q_00, q_04, q_08, q_12."""
    qv = j.groupby(OBJ_KEY + ["at"]).present.agg(["mean", "size"]).reset_index()
    assert (qv["size"] == N_FUTURES).all(), "an object does not have six judged futures at every rewind point"
    qw = qv.pivot_table(index=OBJ_KEY, columns="at", values="mean").reset_index()
    qw.columns = [f"q_{c:02d}" if isinstance(c, (int, np.integer)) else c for c in qw.columns]
    return qw


def future_flags(j: pd.DataFrame) -> pd.DataFrame:
    """Per future: all_found (every labelled object present) and fix (every object missing in the
    original present; empty for a painting with nothing missing). j also carries each object's
    `missing` label from the original."""
    all_found = j.groupby(FUTURE_KEY).present.min().rename("all_found")
    fix = j[j.missing == 1].groupby(FUTURE_KEY).present.min().rename("fix")
    return pd.concat([all_found, fix], axis=1).reset_index()


def analysis_tables(sel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """obj and fut for analyze_tables from the files, after the completeness checks; and the counts."""
    for f in (ORIGINALS, FUTURES, JUDGES, SCORES):
        if not f.exists():
            raise SystemExit(f"{f.name} is missing: run paint, judge and score first")
    o = pd.read_csv(ORIGINALS)
    fut = pd.read_csv(FUTURES)
    jud = pd.read_csv(JUDGES)
    sco = pd.read_csv(SCORES)
    p = sel.merge(o[PAINT_KEY + ["same_original", "max_pixel_diff"]], on=PAINT_KEY, how="left")
    if p.same_original.isna().any():
        raise SystemExit(f"{int(p.same_original.isna().sum())} selected paintings were never painted: run paint")
    differ = p[p.same_original == 0]
    keep = p[p.same_original == 1][PAINT_KEY + ["group"]]
    objs = labelled_objects().merge(keep, on=PAINT_KEY)
    n_fut = fut.merge(keep[PAINT_KEY], on=PAINT_KEY).groupby(PAINT_KEY).size()
    n_sco = sco.merge(keep[PAINT_KEY], on=PAINT_KEY).groupby(PAINT_KEY).size()
    n_jud = jud.merge(keep[PAINT_KEY], on=PAINT_KEY).groupby(PAINT_KEY).size()
    n_obj = objs.groupby(PAINT_KEY).size()
    full = len(AT) * N_FUTURES
    bad = [k for k in zip(keep.seed_id, keep.caption_idx)
           if n_fut.get(k, 0) != full or n_sco.get(k, 0) != full or n_jud.get(k, 0) != full * n_obj.get(k, 0)]
    if bad:
        raise SystemExit(f"{len(bad)} paintings are not complete (futures, judges or scores), e.g. {bad[:3]}: "
                         "run paint, judge and score")
    j = jud.merge(objs[OBJ_KEY + ["missing", "group"]], on=OBJ_KEY, how="inner", validate="many_to_one")
    obj = objs.merge(committor(j), on=OBJ_KEY, how="left", validate="one_to_one")
    assert obj[Q_COLS].notna().all().all()
    fut_t = (fut.merge(keep, on=PAINT_KEY).merge(sco[FUTURE_KEY + ["lpips", "kept"]], on=FUTURE_KEY, validate="one_to_one")
             .merge(future_flags(j), on=FUTURE_KEY, how="left", validate="one_to_one"))
    sel_f = sel[sel.group == "failing"]
    counts = {"selected_failing": int(len(sel_f)), "selected_controls": int((sel.group == "control").sum()),
              "repaints_differing": int(len(differ)),
              "repaints_differing_failing": int((differ.group == "failing").sum()),
              "repaints_differing_control": int((differ.group == "control").sum()),
              "analyzed_failing": int((keep.group == "failing").sum()),
              "analyzed_controls": int((keep.group == "control").sum()),
              "futures": int(len(fut_t)), "futures_blacked_out": int(fut_t.flagged.sum()),
              "missing_objects": int(((obj.group == "failing") & (obj.missing == 1)).sum()),
              "found_objects_failing": int(((obj.group == "failing") & (obj.missing == 0)).sum()),
              "objects_control": int((obj.group == "control").sum())}
    return obj, fut_t, counts


def analyze(args) -> None:
    sel = selection(args.limit)
    obj, fut, counts = analysis_tables(sel)
    summary, curves, aligned = analyze_tables(obj, fut, args.n_boot, args.n_shuffle)
    secs = fut.groupby("at").seconds.mean()
    run = {"experiment": "E2, possible futures (pre-registered)",
           "preregistration": "docs/m3_preregistration.md, section 3", "limit": args.limit,
           "protocol_version": m2.PROTOCOL_VERSION, "protocol_sha": m2.protocol_sha(),
           "script_sha": mt.file_sha(Path(__file__)), "analyzed_at": m2._now(),
           "settings": {"rewind_points": list(AT), "futures_per_point": N_FUTURES, "eta": ETA,
                        "continuation_noise": "CPU, seed int('9' + seed_id + caption_idx:05d + at:02d + future)",
                        "keep": f"lpips < {KEEP_TH}", "n_boot": args.n_boot, "boot_seed": BOOT_SEED,
                        "n_shuffle": args.n_shuffle, "shuffle_seed": SHUFFLE_SEED, "alpha": ALPHA,
                        "holm_family": ["H1", "H2", "H3"]},
           "counts": counts,
           "seconds_per_future": {"mean": _r(fut.seconds.mean(), 3),
                                  "by_rewind_point": {int(a): _r(v, 3) for a, v in secs.items()}}}
    run.update(summary)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    curves.to_csv(OUT / "curves.csv", index=False, lineterminator="\n")
    figs = OUT / "figures"
    figs.mkdir(exist_ok=True)
    plot_q(curves, figs / "q_by_rewind_point.png")
    plot_aligned(curves, aligned, figs / "q_aligned_on_commit_step.png")
    report(run, curves)


def report(run: dict, curves: pd.DataFrame) -> None:
    c = run["counts"]
    print(f"analyze{' (first ' + str(run['limit']) + ' paintings)' if run['limit'] else ''}: "
          f"{c['analyzed_failing']} failing and {c['analyzed_controls']} control paintings analyzed; "
          f"{c['repaints_differing']} repaints differed from the stored picture and were left out; "
          f"{c['futures']} futures ({c['futures_blacked_out']} blacked out)", flush=True)
    print(f"  objects: {c['missing_objects']} missing and {c['found_objects_failing']} found in failing paintings, "
          f"{c['objects_control']} in controls", flush=True)
    q = curves[curves.x_kind == "rewind point"].pivot_table(index="x", columns=["group", "series"], values="mean")
    print("\nside by side, by rewind point (means; intervals in curves.csv):")
    print(q.to_string())
    for h in ("H1", "H2", "H3", "H4"):
        print(f"\n{h}: {json.dumps(run[h])}")
    print(f"\nseconds per future: {json.dumps(run['seconds_per_future'])}", flush=True)


# ------------------------------------------------------------------ figures

def plot_q(curves: pd.DataFrame, path: Path) -> None:
    """q against the rewind point: missing and found objects of the failing paintings, and the
    objects of the control paintings, with 95% bands."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    md._axes_style(ax)
    lines = [("q, missing objects", "failing", "#eb6834", "-", "o", "missing objects (failing paintings)"),
             ("q, found objects", "failing", "#2a78d6", "-", "o", "found objects (failing paintings)"),
             ("q, objects", "control", md.INK, "--", "s", "found objects (control paintings)")]
    for series, group, color, ls, mk, name in lines:
        d = curves[(curves.series == series) & (curves.group == group) & (curves.x_kind == "rewind point")]
        d = d.dropna(subset=["mean"]).sort_values("x")
        if d.empty:
            continue
        ax.fill_between(d.x, d.ci_lo.astype(float), d.ci_hi.astype(float), color=color, alpha=0.12, linewidth=0)
        ax.plot(d.x, d["mean"], color=color, ls=ls, lw=1.8, marker=mk, ms=3.4, label=f"{name}, n = {int(d.n.iloc[0])}")
    ax.set_xticks(list(AT))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("rewind point: steps kept from the original (of 30)", fontsize=8, color=md.INK2)
    ax.set_ylabel("q: share of 6 futures with the object present", fontsize=8, color=md.INK2)
    ax.set_title("Each object's committor by rewind point", fontsize=9, color=md.INK, loc="left")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, loc="lower center", ncol=1)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(path, dpi=200, facecolor=md.SURFACE)
    plt.close(fig)


def plot_aligned(curves: pd.DataFrame, aligned: dict, path: Path) -> None:
    """q of missing objects aligned on each one's commit step, against the band of the placebo that
    shuffles commit steps within class."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.7))
    md._axes_style(ax)
    d = curves[curves.series == "q, missing objects, aligned on the commit step"].sort_values("x")
    if not d.empty:
        ax.fill_between(d.x, d.placebo_lo.astype(float), d.placebo_hi.astype(float), color=md.INK2, alpha=0.18,
                        linewidth=0, label="placebo, commit steps shuffled within class (95% of 2,000)")
        ax.plot(d.x, d["mean"], color="#eb6834", lw=1.8, marker="o", ms=3.4,
                label="missing objects, commit step 1 to 12")
    ax.axvline(0, color=md.INK2, lw=1.0, ls=":")
    ax.text(0.3, 0.98, "commit step", fontsize=7, color=md.INK2, va="top")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("rewind point minus the object's commit step (steps)", fontsize=8, color=md.INK2)
    ax.set_ylabel("q: share of 6 futures with the object present", fontsize=8, color=md.INK2)
    ax.set_title("Missing objects, aligned on the commit step", fontsize=9, color=md.INK, loc="left")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, loc="lower center", ncol=1)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(path, dpi=200, facecolor=md.SURFACE)
    plt.close(fig)


# ------------------------------------------------------------------ command line

PHASES = {"select": select, "paint": paint, "judge": judge, "score": score, "analyze": analyze}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("phase", choices=list(PHASES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="only the first N selected paintings (for the dry run)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-shuffle", type=int, default=N_SHUFFLE)
    args = ap.parse_args()
    PHASES[args.phase](args)


if __name__ == "__main__":
    main()
