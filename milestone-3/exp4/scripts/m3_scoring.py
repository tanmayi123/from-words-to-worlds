"""Milestone 3 scoring: the real-photo reference, CMMD and the 10-split Inception Score.

Builds on m2_scoring.py (version m2-score-v2.1), which stays unchanged: the same image loading
(centre square crop, bicubic to 512), the same TF-compatible Inception network (torchmetrics) for
FID, KID and the Inception Score, and the same KID estimator. Added here, as fixed by the M3
pre-registration, section 2:

  Real reference  10,000 COCO train2017 photos; a disjoint 4,000 as the real floor. Photos used to
                  fine-tune anything (the M1 LoRA's 3,000, and the photos behind the connector's
                  training captions if that list exists) are left out, as are photos whose short
                  side is under 256 px (the M1 dataset rule).
  CMMD            Jayasumana et al. (2024): CLIP ViT-L/14 at 336 px image embeddings, L2-normalised,
                  maximum mean discrepancy with a Gaussian kernel (sigma 10), x 1000, computed as in
                  the authors' reference code. Unlike FID it assumes no normal distribution.
  Inception Score 10 splits, mean and standard deviation (the usual protocol), from the same
                  Inception logits as m2_scoring.

Features are saved in parts of 1,000 images, so a run that stops resumes at the next part, and
photos are downloaded part by part, so nothing large sits on the Colab disk.

v2 adds the scoring of the four models' images (pre-registration sections 1 and 2): copying the
group's runs to the Colab disk (zipped or not), one pass that keeps each image's Inception
features, Inception logits and CLIP-336 embedding, the E1 readings (Holm family over the four
comparisons, two one-sided tests against the margins) and the five sample-size checks. Nothing
in the v1 functions changed, so the real reference built with v1 is used as it is.
"""
from __future__ import annotations

import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import m2_scoring as sc

M3_SCORING_VERSION = "m3-score-v2"
TRAIN_URL = "http://images.cocodataset.org/train2017/{:012d}.jpg"
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
CLIP336_ID = "openai/clip-vit-large-patch14-336"
CMMD_SIGMA = 10.0
CMMD_SCALE = 1000.0
DRAW_SEED = 2033
N_REF, N_FLOOR = 10_000, 4_000
MIN_SHORT_SIDE = 256
PART = 1000


# ------------------------------------------------------------------ choosing the photos

def train2017_images(captions_json) -> pd.DataFrame:
    """image_id, file_name, width, height of every train2017 photo, from captions_train2017.json."""
    d = json.loads(Path(captions_json).read_text())
    return pd.DataFrame(d["images"])[["id", "file_name", "width", "height"]].rename(columns={"id": "image_id"})


def train2017_captions(captions_json) -> pd.DataFrame:
    d = json.loads(Path(captions_json).read_text())
    return pd.DataFrame(d["annotations"])[["image_id", "caption"]]


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split()).strip(" .")


def read_exclusions(paths, captions: pd.DataFrame | None = None) -> tuple[set, dict]:
    """COCO image ids to leave out, from any mix of files:
      - a CSV with an image_id, coco_id or id column;
      - a CSV with a caption column (mapped to its photo through captions_train2017.json);
      - any file naming photos as 000000123456.jpg (twelve digits);
      - a text file with one id per line.
    Returns the ids and, per file, how many were found, so the counts can be checked."""
    ids, report = set(), {}
    cap_index = None
    for p in map(Path, paths):
        found = set()
        if p.suffix.lower() == ".csv":
            df = pd.read_csv(p)
            cols = {c.lower(): c for c in df.columns}
            for c in ("image_id", "coco_id", "id"):
                if c in cols:
                    found = set(pd.to_numeric(df[cols[c]], errors="coerce").dropna().astype(int))
                    break
            if not found and "caption" in cols:
                if captions is None:
                    raise ValueError(f"{p.name} lists captions: pass captions_train2017 to map them to photos")
                if cap_index is None:
                    cap_index = captions.assign(k=captions.caption.map(_norm)).groupby("k").image_id.apply(set).to_dict()
                missing = 0
                for t in df[cols["caption"]].dropna():
                    hit = cap_index.get(_norm(t))
                    if hit:
                        found |= hit
                    else:
                        missing += 1
                report[f"{p.name} (captions not matched)"] = missing
        if not found:
            text = p.read_text(errors="ignore")
            found = {int(m) for m in re.findall(r"(?<!\d)(\d{12})(?!\d)", text)}
            if not found:
                found = {int(x) for x in re.findall(r"^\s*(\d{1,7})\s*$", text, flags=re.M)}
        report[p.name] = len(found)
        ids |= found
    return ids, report


def draw_reference(images: pd.DataFrame, exclude: set, seed: int = DRAW_SEED, n_ref: int = N_REF,
                   n_floor: int = N_FLOOR) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Shuffle the eligible photos once with a fixed seed; the first n_ref are the reference and
    the next n_floor the floor, so the two never share a photo."""
    small = images[np.minimum(images.width, images.height) < MIN_SHORT_SIDE]
    ok = images[~images.image_id.isin(exclude) & ~images.image_id.isin(small.image_id)]
    ok = ok.sort_values("image_id").reset_index(drop=True)
    order = np.random.default_rng(seed).permutation(len(ok))
    ok = ok.iloc[order].reset_index(drop=True)
    if len(ok) < n_ref + n_floor:
        raise ValueError(f"only {len(ok)} eligible photos for {n_ref} + {n_floor}")
    ref, floor = ok.iloc[:n_ref].copy(), ok.iloc[n_ref:n_ref + n_floor].copy()
    info = {"train2017_photos": len(images), "excluded_by_lists": int(images.image_id.isin(exclude).sum()),
            "excluded_short_side_under_256": len(small), "eligible": len(ok), "seed": seed,
            "reference": len(ref), "floor": len(floor),
            "overlap_reference_floor": len(set(ref.image_id) & set(floor.image_id))}
    return ref, floor, info


# ------------------------------------------------------------------ features

class CLIP336:
    """CLIP ViT-L/14 at 336 px image embeddings for CMMD, L2-normalised."""

    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch, self.device = torch, device
        self.model = CLIPModel.from_pretrained(CLIP336_ID, torch_dtype=torch.float16).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP336_ID)

    def embed(self, ims) -> np.ndarray:
        torch = self.torch
        px = self.proc(images=ims, return_tensors="pt")["pixel_values"].to(self.device, torch.float16)
        with torch.no_grad():
            e = sc._tensor(self.model.get_image_features(pixel_values=px), "image_embeds", "pooler_output").float()
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


def _download(ids, folder: Path, url: str = TRAIN_URL, workers: int = 32) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    def get(i):
        p = folder / f"{int(i)}.jpg"
        if not p.exists():
            tmp = p.with_suffix(".part")
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(url.format(int(i)), tmp)
                    tmp.rename(p)
                    return
                except Exception:
                    if attempt == 2:
                        raise

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(get, ids))


def real_features(name: str, ids, out_dir, scorers: sc.Scorers, clip: CLIP336, photo_dir="/content/coco_train",
                  batch: int = 32, keep_photos: bool = False) -> Path:
    """Inception pool features, Inception logits and CLIP-336 embeddings of COCO train2017 photos,
    in parts of 1,000 (resumable). Each part's photos are downloaded, scored and deleted."""
    out = Path(out_dir)
    final = out / f"{name}.npz"
    if final.exists():
        print(f"{name}: cached at {final}")
        return final
    parts_dir = out / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    ids = [int(i) for i in ids]
    n_parts = (len(ids) + PART - 1) // PART
    for k in range(n_parts):
        part = parts_dir / f"{name}_{k:03d}.npz"
        if part.exists():
            continue
        chunk = ids[k * PART:(k + 1) * PART]
        _download(chunk, Path(photo_dir))
        pool, logits, emb = [], [], []
        for s in range(0, len(chunk), batch):
            ims = [sc.load_rgb(Path(photo_dir) / f"{i}.jpg") for i in chunk[s:s + batch]]
            pool.append(scorers.inception_features(ims).astype(np.float32))
            logits.append(scorers.inception_logits(ims))
            emb.append(clip.embed(ims))
        np.savez(part, image_id=np.array(chunk), inception=np.concatenate(pool),
                 logits=np.concatenate(logits), clip336=np.concatenate(emb).astype(np.float32))
        if not keep_photos:
            for i in chunk:
                (Path(photo_dir) / f"{i}.jpg").unlink(missing_ok=True)
        print(f"{name}: part {k + 1}/{n_parts} done", flush=True)
    merge_parts(name, n_parts, out)
    return final


def merge_parts(name: str, n_parts: int, out_dir) -> Path:
    out = Path(out_dir)
    zs = [np.load(out / "parts" / f"{name}_{k:03d}.npz") for k in range(n_parts)]
    merged = {key: np.concatenate([z[key] for z in zs]) for key in ("image_id", "inception", "logits", "clip336")}
    np.savez_compressed(out / f"{name}.npz", **merged)
    print(f"{name}: {len(merged['image_id'])} photos -> {out / (name + '.npz')}")
    return out / f"{name}.npz"


def load_real(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def generated_clip336(imgs: pd.DataFrame, out_dir, clip: CLIP336, batch: int = 32) -> None:
    """CLIP-336 embeddings of every unflagged generated image in an m2_scoring image table, one file
    per (split, config), incremental like m2_scoring's scoring."""
    out = Path(out_dir) / "clip336"
    out.mkdir(parents=True, exist_ok=True)
    for (cfg, split), g in imgs[imgs.flagged == 0].groupby(["config_id", "split"], sort=False):
        path = out / f"{split}__{cfg}.npz"
        keys, seeds, emb = np.array([], dtype=str), np.array([], dtype=int), np.zeros((0, 768), np.float32)
        if path.exists():
            z = np.load(path)
            keys, seeds, emb = z["key"].astype(str), z["seed_id"], z["clip336"]
        done = set(zip(keys, seeds.astype(int)))
        g = g[[(str(k), int(s)) not in done for k, s in zip(g.key, g.seed_id)]]
        if g.empty:
            print(f"{split}__{cfg}: CLIP-336 already computed")
            continue
        new = [clip.embed([sc.load_rgb(p) for p in g.path.iloc[s:s + batch]]) for s in range(0, len(g), batch)]
        keys = np.concatenate([keys, np.array([str(k) for k in g.key], dtype=str)])
        seeds = np.concatenate([seeds, np.array(g.seed_id, dtype=int)])
        emb = np.concatenate([emb] + new).astype(np.float32)
        np.savez_compressed(path, key=keys, seed_id=seeds, clip336=emb)
        print(f"{split}__{cfg}: CLIP-336 for {len(g)} images")


# ------------------------------------------------------------------ measures (CPU only)

def cmmd(x: np.ndarray, y: np.ndarray, sigma: float = CMMD_SIGMA, scale: float = CMMD_SCALE) -> float:
    """CMMD between two sets of L2-normalised CLIP embeddings, as in the authors' reference code:
    a Gaussian kernel with bandwidth sigma, every pair (diagonal included) in each mean, x scale."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    gamma = 1.0 / (2 * sigma ** 2)

    def k_mean(a, b):
        d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        return float(np.exp(-gamma * np.maximum(d2, 0)).mean())

    return scale * (k_mean(x, x) + k_mean(y, y) - 2 * k_mean(x, y))


def inception_score_splits(logits: np.ndarray, splits: int = 10) -> tuple[float, float]:
    """Inception Score over `splits` equal splits (in the given order): mean and standard deviation."""
    scores = [sc.InceptionScore(part).value() for part in np.array_split(np.asarray(logits), splits)]
    return float(np.mean(scores)), float(np.std(scores))


def fid_at_sizes(f_gen: np.ndarray, f_ref: np.ndarray, sizes=(1000, 2000, 4000, 10000), seed: int = 0) -> pd.DataFrame:
    """FID of the first n generated images (in a fixed shuffled order) for each n, against the full
    reference: the sample-size check. Sizes above the number of images are skipped."""
    order = np.random.default_rng(seed).permutation(len(f_gen))
    rows = [{"n": n, "fid": sc.fid(f_gen[order[:n]].astype(np.float64), f_ref.astype(np.float64))}
            for n in sizes if n <= len(f_gen)]
    return pd.DataFrame(rows)


def fid_infinity(f_gen: np.ndarray, f_ref: np.ndarray, n_min: int = 5000, n_max: int = 10000, points: int = 15,
                 seed: int = 0) -> tuple[float, pd.DataFrame]:
    """Chong and Forsyth (2020): FID at sizes between n_min and n_max, a line in 1/n, and its
    intercept at 1/n = 0, the FID extrapolated to unlimited images. Fitted on 5,000 to 10,000 only,
    where the method was validated."""
    order = np.random.default_rng(seed).permutation(len(f_gen))
    ns = np.linspace(n_min, min(n_max, len(f_gen)), points).astype(int)
    vals = [sc.fid(f_gen[order[:n]].astype(np.float64), f_ref.astype(np.float64)) for n in ns]
    slope, intercept = np.polyfit(1.0 / ns, vals, 1)
    return float(intercept), pd.DataFrame({"n": ns, "fid": vals})


def real_floor(ref: dict, floor: dict) -> dict:
    """What real photos score against the reference: the floor for every generated model at 4,000."""
    f_ref, f_fl = ref["inception"].astype(np.float64), floor["inception"].astype(np.float64)
    kv, klo, khi = sc.kid_with_ci(f_fl, f_ref)
    is_m, is_s = inception_score_splits(floor["logits"])
    return {"n": len(f_fl), "fid": sc.fid(f_fl, f_ref), "kid": kv, "kid_lo": klo, "kid_hi": khi,
            "cmmd": cmmd(floor["clip336"], ref["clip336"]), "is_mean": is_m, "is_std": is_s}


# ================================================================== v2: scoring the models' images

MODELS = {"clip": "ddim-leading-s30-g7.5",
          "clip-connector": "clip-connector-ddim-leading-s30-g7.5",
          "bert": "bert-ddim-leading-s30-g7.5",
          "t5": "t5-ddim-leading-s30-g7.5"}
TEST_SPLITS = ("eval_2000", "eval_500")
# E1's four comparisons, in the pre-registered order: (name, a, b), difference a - b
E1 = [("(a) clip-connector vs clip", "clip-connector", "clip"),
      ("(b) bert vs clip-connector", "bert", "clip-connector"),
      ("(c) t5 vs clip-connector", "t5", "clip-connector"),
      ("(d) t5 vs bert", "t5", "bert")]
MARGINS = {"recall": 1.0, "kid": 0.5, "clipscore": 0.15}   # recall in points, KID x 1000
ALPHA = 0.05
FLAG_BYTES = 10_000     # a blacked-out 512 x 512 PNG is about 2 KB; a painting is hundreds of KB

_PNG = re.compile(r"^(?P<key>\d+)_s(?P<seed>\d+)\.png$")


def _copy_many(pairs, workers: int = 32) -> None:
    import shutil

    def cp(pair):
        src, dst = pair
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            shutil.copyfile(src, tmp)
            tmp.rename(dst)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(cp, pairs))


def _model_of(run_name: str, config_id: str | None = None):
    """Which of the four models a run folder or config id belongs to."""
    if config_id is not None:
        for m, c in MODELS.items():
            if config_id == c:
                return m
        return None
    n = run_name.lower()
    for m in ("clip-connector", "bert", "t5", "clip"):
        if f"-{m}-" in n:
            return m
    return None


def _log_from_files(local: Path, run_name: str) -> pd.DataFrame:
    """An images.csv for a run that came without one, rebuilt from its file names
    (<key>_s<seed_id>.png); blacked-out images are recognised by their tiny file size."""
    model = _model_of(run_name)
    split = next((s for s in TEST_SPLITS if f"-{s}-" in run_name), None)
    if model is None or split is None:
        return pd.DataFrame()
    cfg, rows = MODELS[model], []
    for p in sorted((local / "images").rglob("*.png")):
        m = _PNG.match(p.name)
        if m:
            rows.append({"config_id": cfg, "split": split, "key": m["key"], "seed_id": int(m["seed"]),
                         "seed": 100000 * int(m["seed"]) + int(m["key"]), "file": str(p.relative_to(local / "images")),
                         "flagged": int(p.stat().st_size < FLAG_BYTES), "seconds": float("nan")})
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(local / "images.csv", index=False)
    return df


def stage_run(run_dir, local_root, keep=None, workers: int = 32) -> tuple[Path, pd.DataFrame, str]:
    """Copy one run folder's images to the Colab disk, so scoring reads local files, not Drive.
    Images are copied file by file in parallel; zips in the folder (any depth) are copied and
    unpacked, and each picture is put where images.csv says it is. `keep(df)` picks the rows
    needed. Returns the local folder, its image log (only rows whose file is on disk) and a note."""
    import shutil
    import zipfile
    run_dir, local = Path(run_dir), Path(local_root) / Path(run_dir).name
    (local / "images").mkdir(parents=True, exist_ok=True)
    for f in ("images.csv", "runs.csv"):
        if (run_dir / f).exists() and not (local / f).exists():
            shutil.copyfile(run_dir / f, local / f)
    zips = sorted(list(run_dir.glob("*.zip")) + list(run_dir.glob("*/*.zip")))
    note = ""
    if zips and not (local / "_unzipped.done").exists():
        for z in zips:
            tmp = Path("/content/_zips") if Path("/content").exists() else local / "_zips"
            tmp.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(z, tmp / z.name)
            with zipfile.ZipFile(tmp / z.name) as zf:
                zf.extractall(local / "_unzipped")
            (tmp / z.name).unlink()
        found = list((local / "_unzipped").rglob("images.csv"))
        if not (local / "images.csv").exists() and found:
            shutil.copyfile(found[0], local / "images.csv")
        (local / "_unzipped.done").touch()
        note = f"{len(zips)} zip(s) unpacked"
    if (local / "images.csv").exists():
        log = pd.read_csv(local / "images.csv", dtype={"key": str})
    else:
        # no log anywhere: put the unzipped pictures under images/<split>/<config>/ and rebuild it
        model, split = _model_of(run_dir.name), next((s for s in TEST_SPLITS if f"-{s}-" in run_dir.name), None)
        if model and split and (local / "_unzipped").exists():
            for p in (local / "_unzipped").rglob("*.png"):
                dst = local / "images" / split / MODELS[model] / p.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    p.rename(dst)
        log = _log_from_files(local, run_dir.name)
        if len(log):
            note += "; log rebuilt from file names (no images.csv)"
    if log.empty:
        return local, log, (note + "; no usable image log").strip("; ")
    if keep is not None:
        log = log[keep(log)]
    # 1. files in the run folder itself
    pairs = [(run_dir / "images" / f, local / "images" / f) for f in log.file
             if not (local / "images" / f).exists() and (run_dir / "images" / f).exists()]
    _copy_many(pairs, workers)
    # 2. files only in the zips: matched by their name (<key>_s<seed_id>.png is unique within a run)
    missing = [f for f in log.file if not (local / "images" / f).exists()]
    if missing and (local / "_unzipped").exists():
        index = {p.name: p for p in (local / "_unzipped").rglob("*.png")}
        for f in missing:
            p = index.get(Path(f).name)
            if p is not None and p.exists():
                (local / "images" / f).parent.mkdir(parents=True, exist_ok=True)
                p.rename(local / "images" / f)
    log = log.assign(path=[str(local / "images" / f) for f in log.file])
    there = log.path.map(lambda p: Path(p).exists())
    if (~there).any():
        note += f"; {int((~there).sum())} logged images not found"
    log = log[there].copy()
    log["flagged"] = log.flagged.astype(int)
    log["seed_id"] = log.seed_id.astype(int)
    return local, log.reset_index(drop=True), note.strip("; ")


def stage_runs(runs_root, local_root, workers: int = 32) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find every run folder in the shared runs/ folder with images of the four models on the test
    splits, copy those images to the Colab disk, and return one image table (absolute local paths)
    plus a report row per run folder."""
    runs_root = Path(runs_root)
    keep = lambda d: d.config_id.isin(MODELS.values()) & d.split.isin(TEST_SPLITS)
    frames, report = [], []
    for run in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        if not ((run / "images.csv").exists() or any(run.glob("*.zip")) or any(run.glob("*/*.zip"))):
            continue
        if (run / "images.csv").exists():
            head = pd.read_csv(run / "images.csv", usecols=["config_id", "split"])
            if not keep(head).any():
                report.append({"run": run.name, "images": 0, "note": "not a test run of the four models, skipped"})
                continue
        elif _model_of(run.name) is None or not any(f"-{s}-" in run.name for s in TEST_SPLITS):
            report.append({"run": run.name, "images": 0, "note": "zip without a log and no test model in its name, skipped"})
            continue
        local, log, note = stage_run(run, local_root, keep=keep, workers=workers)
        if not log.empty:
            log = log.assign(run=run.name)
            frames.append(log)
        report.append({"run": run.name, "images": len(log), "flagged": int(log.flagged.sum()) if len(log) else 0,
                       "seeds": ",".join(map(str, sorted(log.seed_id.unique()))) if len(log) else "",
                       "note": note})
    imgs = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(imgs):
        dup = imgs.duplicated(["config_id", "split", "key", "seed_id"], keep="last")
        if dup.any():
            print(f"note: {int(dup.sum())} images appear in two run folders; the later folder's copy is used")
        imgs = imgs[~dup].reset_index(drop=True)
        imgs["model"] = imgs.config_id.map({c: m for m, c in MODELS.items()})
    return imgs, pd.DataFrame(report)


def coverage(imgs: pd.DataFrame) -> pd.DataFrame:
    """Images per model, split and seed_id (unflagged / all): what is in hand and what is missing."""
    t = imgs.assign(ok=1 - imgs.flagged).groupby(["model", "split", "seed_id"]).agg(images=("key", "size"), unflagged=("ok", "sum"))
    return t.reset_index()


def eval500_table(imgs: pd.DataFrame, eval500_keys) -> pd.DataFrame:
    """The E1 primary set: every model's images of the 500 eval_500 captions under seed_ids 0, 1
    (from the eval_2000 runs, which paint the same captions with the same noise) and 2 (the eval_500
    runs), all labelled split eval_500 so the judges use eval_500's objects."""
    keys = set(map(str, eval500_keys))
    a = imgs[(imgs.split == "eval_2000") & imgs.seed_id.isin([0, 1]) & imgs.key.isin(keys)]
    b = imgs[(imgs.split == "eval_500") & (imgs.seed_id == 2)]
    t = pd.concat([a, b], ignore_index=True).assign(split="eval_500")
    return t.drop_duplicates(["config_id", "key", "seed_id"], keep="last").reset_index(drop=True)


def _load_many(paths, workers: int = 8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(sc.load_rgb, paths))


def generated_features(imgs: pd.DataFrame, out_dir, scorers: sc.Scorers, clip: CLIP336, batch: int = 32,
                       save_every: int = 1000) -> None:
    """For every unflagged image, the Inception pool features, Inception logits and CLIP-336
    embedding, read from one decoding of the image. Written in m2_scoring's layouts
    (features/, logits/ and clip336/ <split>__<config>.npz with key and seed_id), so m2_scoring's
    loaders and paired tests read them. Saved every `save_every` images; a rerun carries on."""
    out = Path(out_dir)
    for d in ("features", "logits", "clip336"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for (cfg, split), g in imgs[imgs.flagged == 0].groupby(["config_id", "split"], sort=False):
        name = sc._name(split, cfg)
        files = {d: out / d / f"{name}.npz" for d in ("features", "logits", "clip336")}
        have = {"key": np.array([], dtype=str), "seed_id": np.array([], dtype=int), "inception": np.zeros((0, 2048), np.float32),
                "logits": np.zeros((0, 1008), np.float32), "clip336": np.zeros((0, 768), np.float32)}
        if all(f.exists() for f in files.values()):
            zf, zl, zc = (np.load(files[d]) for d in ("features", "logits", "clip336"))
            if len(zf["key"]) == len(zl["key"]) == len(zc["key"]):
                have = {"key": zf["key"].astype(str), "seed_id": zf["seed_id"].astype(int), "inception": zf["inception"],
                        "logits": zl["logits"], "clip336": zc["clip336"]}
        done = set(zip(have["key"], have["seed_id"]))
        g = g.sort_values(["seed_id", "key"])
        g = g[[(str(k), int(s)) not in done for k, s in zip(g.key, g.seed_id)]]
        if g.empty:
            print(f"{name}: features already computed ({len(done)} images)")
            continue
        print(f"{name}: {len(done)} images done, computing {len(g)}", flush=True)
        for start in range(0, len(g), save_every):
            chunk = g.iloc[start:start + save_every]
            ims = _load_many(list(chunk.path))
            pool, lg, em = [], [], []
            for s in range(0, len(ims), batch):
                b = ims[s:s + batch]
                pool.append(scorers.inception_features(b).astype(np.float32))
                lg.append(scorers.inception_logits(b))
                em.append(clip.embed(b))
            have = {"key": np.concatenate([have["key"], np.array([str(k) for k in chunk.key], dtype=str)]),
                    "seed_id": np.concatenate([have["seed_id"], np.array(chunk.seed_id, dtype=int)]),
                    "inception": np.concatenate([have["inception"]] + pool),
                    "logits": np.concatenate([have["logits"]] + lg),
                    "clip336": np.concatenate([have["clip336"]] + em).astype(np.float32)}
            ks = {"key": have["key"], "seed_id": have["seed_id"]}
            np.savez(files["features"], **ks, inception=have["inception"])
            np.savez(files["logits"], **ks, logits=have["logits"])
            np.savez(files["clip336"], **ks, clip336=have["clip336"])
            print(f"{name}: {len(have['key'])} images saved", flush=True)


# ------------------------------------------------------------------ v2 measures (CPU only)

def load_gen(gen_dir, split, config_id, seed_ids=(0, 1)) -> dict:
    """One model's saved features, keyed by (key, seed_id)."""
    name = sc._name(split, config_id)
    zf, zl, zc = (np.load(Path(gen_dir) / d / f"{name}.npz") for d in ("features", "logits", "clip336"))
    m = np.isin(zf["seed_id"], seed_ids)
    pairs = list(zip(zf["key"][m].astype(str), zf["seed_id"][m].astype(int)))
    return {"pairs": pairs, "inception": zf["inception"][m].astype(np.float64), "logits": zl["logits"][m],
            "clip336": zc["clip336"][m]}


def align(sets: dict, pairs=None) -> tuple[dict, list]:
    """Restrict every model to the (caption, seed) pairs all of them have, in one order, so every
    model is measured on the same captions, noise and number of images."""
    if pairs is None:
        common = set.intersection(*(set(s["pairs"]) for s in sets.values()))
        pairs = sorted(common, key=lambda p: (p[1], int(p[0])))
    out = {}
    for m, s in sets.items():
        idx = {p: i for i, p in enumerate(s["pairs"])}
        sel = [idx[p] for p in pairs]
        out[m] = {"pairs": pairs, **{k: s[k][sel] for k in ("inception", "logits", "clip336")}}
    return out, pairs


def kid_rr(f_ref: np.ndarray) -> float:
    """The reference-reference term of KID, computed once for the 10,000 photos."""
    f_ref = np.asarray(f_ref, np.float64)
    s, d, m = 0.0, 0.0, len(f_ref)
    for i in range(0, m, 2000):           # in blocks, to keep memory small
        k = sc._poly(f_ref[i:i + 2000], f_ref)
        s += k.sum()
        d += np.trace(k[:, i:i + 2000])
    return float((s - d) / (m * (m - 1)))


class FastKID(sc.KID):
    """m2_scoring's KID (same estimator, same numbers) with the reference term passed in and the
    bootstrap done with matrix products, so 2,000 resamples of 4,000 images take seconds."""

    def __init__(self, f_gen, f_ref, c_rr: float):
        f_gen, f_ref = np.asarray(f_gen, np.float64), np.asarray(f_ref, np.float64)
        self.c_rr = c_rr
        self.k_gg = sc._poly(f_gen, f_gen)
        self.row_gr = sc._poly(f_gen, f_ref).mean(1)
        self.n = len(f_gen)

    def at(self, counts: np.ndarray) -> np.ndarray:
        counts = np.atleast_2d(counts).astype(float)
        out = np.empty(len(counts))
        diag = np.diag(self.k_gg)
        for i in range(0, len(counts), 250):
            c = counts[i:i + 250]
            tot = ((c @ self.k_gg) * c).sum(1)
            same = (c ** 2) @ diag
            pairs = c.sum(1) ** 2 - (c ** 2).sum(1)
            out[i:i + 250] = 1000 * ((tot - same) / pairs + self.c_rr - 2 * (c @ self.row_gr) / c.sum(1))
        return out


def boot_counts(groups, n_boot: int = sc.N_BOOT) -> np.ndarray:
    """Bootstrap draw counts per image, resampling captions (a caption's seeds move together);
    seed 0, as everywhere in the project, so every comparison uses the same resampled captions."""
    return sc._cluster_counts(groups, n_boot)


def _groups(pairs):
    return [p[0] for p in pairs]


def model_table(aligned: dict, ref: dict, c_rr: float, floor: dict | None = None, n_boot: int = sc.N_BOOT) -> pd.DataFrame:
    """FID, KID (caption-bootstrap interval), CMMD and the 10-split Inception Score of every model on
    the same images, with the real floor's row beside them."""
    f_ref = ref["inception"].astype(np.float64)
    rows = []
    for m, s in aligned.items():
        k = FastKID(s["inception"], f_ref, c_rr)
        kb = k.at(boot_counts(_groups(s["pairs"]), n_boot))
        is_m, is_s = inception_score_splits(s["logits"])
        rows.append({"model": m, "n": len(s["pairs"]), "fid": sc.fid(s["inception"], f_ref), "kid": k.value(),
                     "kid_lo": float(np.percentile(kb, 2.5)), "kid_hi": float(np.percentile(kb, 97.5)),
                     "cmmd": cmmd(s["clip336"], ref["clip336"]), "is_mean": is_m, "is_std": is_s})
    if floor is not None:
        rows.append({"model": "real photos (floor)", "n": floor["n"], "fid": floor["fid"], "kid": floor["kid"],
                     "kid_lo": floor["kid_lo"], "kid_hi": floor["kid_hi"], "cmmd": floor["cmmd"],
                     "is_mean": floor["is_mean"], "is_std": floor["is_std"]})
    return pd.DataFrame(rows)


# --- E1 differences: point estimate and the 2,000 bootstrap values, resampling the same captions

def recall_diff_boot(obj: pd.DataFrame, cfg_a, cfg_b, split="eval_500", seed_ids=(0, 1, 2), n_boot: int = sc.N_BOOT):
    """Recall(a) - recall(b) in points on the objects judged under both (same captions, seeds)."""
    d = obj[(obj.split == split) & obj.seed_id.isin(seed_ids) & obj.config_id.isin([cfg_a, cfg_b])]
    w = d.pivot_table(index=["key", "seed_id", "target_id"], columns="config_id", values="present").dropna().reset_index()
    g = w.assign(diff=w[cfg_a] - w[cfg_b]).groupby("key")["diff"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = sc._boot_index(len(s), n_boot)
    return 100 * float(s.sum() / c.sum()), 100 * s[idx].sum(1) / c[idx].sum(1), int(c.sum())


def clipscore_diff_boot(ims: pd.DataFrame, cfg_a, cfg_b, split="eval_500", seed_ids=(0, 1, 2), n_boot: int = sc.N_BOOT):
    """CLIPScore(a) - CLIPScore(b) on the images painted under both."""
    d = ims[(ims.split == split) & ims.seed_id.isin(seed_ids) & ims.config_id.isin([cfg_a, cfg_b])]
    w = d.pivot_table(index=["key", "seed_id"], columns="config_id", values="clipscore").dropna().reset_index()
    g = w.assign(diff=w[cfg_a] - w[cfg_b]).groupby("key")["diff"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = sc._boot_index(len(s), n_boot)
    return float(s.sum() / c.sum()), s[idx].sum(1) / c[idx].sum(1), int(c.sum())


def kid_diff_boot(aligned: dict, a, b, f_ref, c_rr: float, n_boot: int = sc.N_BOOT):
    """KID(a) - KID(b) on the same images, resampling the same captions on both sides."""
    A = FastKID(aligned[a]["inception"], f_ref, c_rr)
    B = FastKID(aligned[b]["inception"], f_ref, c_rr)
    c = boot_counts(_groups(aligned[a]["pairs"]), n_boot)
    return A.value() - B.value(), A.at(c) - B.at(c), len(aligned[a]["pairs"])


def boot_p(samples) -> float:
    """Two-sided bootstrap p-value for 'the difference is 0'."""
    s = np.asarray(samples)
    b = len(s)
    return float(min(1.0, 2 * min((np.sum(s <= 0) + 1) / (b + 1), (np.sum(s >= 0) + 1) / (b + 1))))


def read_family(results: list[dict], margin: float, alpha: float = ALPHA, holm: bool = True) -> pd.DataFrame:
    """The pre-registered reading of each difference.
    DIFFERENT: the Holm-adjusted interval excludes 0 (step-down: the comparison with the k-th
    smallest p gets the 1 - alpha / (m - k + 1) interval, and once one is not DIFFERENT none after
    it is). EQUIVALENT: the 90% interval lies inside (-margin, +margin) (two one-sided tests at 5%).
    NOT_SHOWN: neither. `results`: dicts with comparison, point, samples (bootstrap values), n."""
    m = len(results)
    ps = [boot_p(r["samples"]) for r in results]
    order = np.argsort(ps, kind="stable")
    level, adj, stopped, running = {}, {}, False, 0.0
    for rank, i in enumerate(order):
        a_i = alpha / (m - rank) if holm else alpha
        level[i] = a_i
        running = max(running, min(1.0, (m - rank) * ps[i]) if holm else ps[i])
        adj[i] = running
    rows = []
    for i in order:
        r = results[i]
        s = np.asarray(r["samples"])
        lo, hi = np.percentile(s, [100 * level[i] / 2, 100 * (1 - level[i] / 2)])
        excl = (lo > 0) or (hi < 0)
        if stopped:
            excl = False
        if not excl and holm:
            stopped = True
        lo90, hi90 = np.percentile(s, [5, 95])
        lo95, hi95 = np.percentile(s, [2.5, 97.5])
        equiv = (-margin < lo90) and (hi90 < margin)
        rows.append({"comparison": r["comparison"], "n": r["n"], "diff": r["point"], "ci95_lo": lo95, "ci95_hi": hi95,
                     "interval_level": 1 - level[i], "adj_lo": lo, "adj_hi": hi, "p": ps[i], "p_holm": adj[i],
                     "ci90_lo": lo90, "ci90_hi": hi90, "margin": margin,
                     "reading": "DIFFERENT" if excl else "EQUIVALENT" if equiv else "NOT_SHOWN"})
    t = pd.DataFrame(rows)
    t["_o"] = t.comparison.map({r["comparison"]: k for k, r in enumerate(results)})
    return t.sort_values("_o").drop(columns="_o").reset_index(drop=True)


# --- the five checks that 4,000 images are enough (pre-registration, section 2)

def _rank(values: dict) -> list:
    return [m for m, _ in sorted(values.items(), key=lambda kv: kv[1])]


def sample_size_checks(aligned: dict, ref: dict, c_rr: float, base: dict | None = None, seed: int = 0) -> dict:
    """(1) n above 2,048; (2) base SD's FID at 1k/2k/4k/10k and FID-infinity (needs `base`, its
    10,000 images); (3) seed-0 half and seed-1 half rank the models alike; (4) 2,000 and 4,000 rank
    them alike; (5) KID and CMMD rank them as FID does. Lower is better for all three measures."""
    f_ref = ref["inception"].astype(np.float64)
    pairs = next(iter(aligned.values()))["pairs"]
    n = len(pairs)
    out = {"1_n_images": n, "1_above_2048": n > 2048}
    if base is not None:
        nb = len(base["inception"])
        out["2_base_images"] = nb
        out["2_fid_at_sizes"] = fid_at_sizes(base["inception"], f_ref, sizes=(1000, 2000, 4000, nb))
        if nb >= 9000:    # FID-infinity is fitted on 5,000 to 10,000 images only
            out["2_fid_infinity"], out["2_fid_inf_fit"] = fid_infinity(base["inception"], f_ref)
    seeds = np.array([p[1] for p in pairs])
    fid_all = {m: sc.fid(s["inception"], f_ref) for m, s in aligned.items()}
    halves = {}
    for sd in (0, 1):
        sel = seeds == sd
        if sel.sum() >= 1000:     # each half is about 2,000 images (pre-registered check 3)
            halves[sd] = {m: sc.fid(s["inception"][sel], f_ref) for m, s in aligned.items()}
    out["3_fid_seed_halves"] = pd.DataFrame(halves)
    out["3_same_ranking"] = (len(halves) == 2 and _rank(halves[0]) == _rank(halves[1])) if halves else None
    sub = np.sort(np.random.default_rng(seed).choice(n, size=min(2000, n), replace=False))
    fid_2k = {m: sc.fid(s["inception"][sub], f_ref) for m, s in aligned.items()}
    out["4_fid_2000_vs_all"] = pd.DataFrame({"fid_2000": fid_2k, f"fid_{n}": fid_all})
    out["4_same_ranking"] = _rank(fid_2k) == _rank(fid_all)
    kid = {m: FastKID(s["inception"], f_ref, c_rr).value() for m, s in aligned.items()}
    cm = {m: cmmd(s["clip336"], ref["clip336"]) for m, s in aligned.items()}
    out["5_rankings"] = pd.DataFrame({"fid": _rank(fid_all), "kid": _rank(kid), "cmmd": _rank(cm)},
                                     index=[f"rank {i + 1}" for i in range(len(fid_all))])
    out["5_kid_agrees"] = _rank(kid) == _rank(fid_all)
    out["5_cmmd_agrees"] = _rank(cm) == _rank(fid_all)
    return out


def leakage_count(train_captions: pd.DataFrame, train_ids, test_captions) -> int:
    """Test captions equal (after whitespace and case are normalised) to any caption of a
    connector-training photo: the pre-registered leakage check."""
    tr = set(train_captions[train_captions.image_id.isin(set(map(int, train_ids)))].caption.map(_norm))
    return int(sum(_norm(c) in tr for c in test_captions))
