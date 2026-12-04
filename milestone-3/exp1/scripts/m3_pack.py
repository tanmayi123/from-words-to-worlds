"""Pack this laptop's test images for the group's shared Drive, in the shared scoring notebook's run layout.

Four run folders in data/for_drive/, named owner-model-split-g7.5-ddim30-s<seed_ids>:
  santhosh-clip-eval_2000-g7.5-ddim30-s0-1-2-3-4   the anchor (base SD with CLIP), eval_2000 under
                                                   seed_ids 0 to 4: 10,000 pictures, one zip per seed_id
  santhosh-clip-eval_500-g7.5-ddim30-s2            the anchor's eval_2000 seed_id 2 pictures of
                                                   eval_500's 500 captions, logged as eval_500
  santhosh-bert-eval_2000-g7.5-ddim30-s1           the BERT connector model, eval_2000, seed_id 1
  santhosh-bert-eval_500-g7.5-ddim30-s2            the BERT connector model, eval_500, seed_id 2

Each folder holds images.csv (its rows, columns unchanged), runs.csv (the source run rows behind its
pictures, unchanged), the pictures zipped without compression as images/<file> (so unzipping inside
the folder gives the notebook's layout) and MANIFEST.txt. The source pictures and logs are only read.
Every check must pass before anything is written; running again rebuilds data/for_drive/ from scratch.

Run from the project folder:  python scripts/m3_pack.py
"""
import hashlib
import shutil
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2w import m2_protocol as m2  # noqa: E402
from w2w.paths import DATA, RESULTS  # noqa: E402

OUT = DATA / "for_drive"
CFG, BERT_CFG = "ddim-leading-s30-g7.5", "bert-ddim-leading-s30-g7.5"
COLS = ["config_id", "split", "key", "seed_id", "seed", "file", "flagged", "seconds"]
ANCHOR_IMAGES, BERT_IMAGES = DATA / "m2_images", DATA / "m3_e1" / "bert" / "images"
ANCHOR_LOGS = (RESULTS / "m2_runs", RESULTS / "m3_runs")
BERT_LOG = DATA / "m3_e1" / "bert"
NOTES = [
    "The anchor's seed_id 5 (851 pictures, task 20) is left out.",
    "BERT seed_id 0 is Mukul's run on the Drive, so this laptop's 30 seed_id 0 pictures are left out.",
    "The clip eval_500 pictures are the eval_2000 seed_id 2 pictures of eval_500's captions.",
    "The runs.csv rows also count pictures that are not in the folder.",
]


def read_str(path: Path) -> pd.DataFrame:
    """A log read as text, so every value is written back exactly as it was."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def ints(df: pd.DataFrame, *cols) -> pd.DataFrame:
    d = df.copy()
    for c in cols:
        d[c] = d[c].astype(int)
    return d


def runs_behind(runs: pd.DataFrame, seed_ids: set) -> pd.DataFrame:
    """The run rows whose seed_ids include any of the folder's."""
    return runs[[bool(set(s.split()) & seed_ids) for s in runs.seed_ids]]


def plan() -> list[dict]:
    """The four folders: rows (with each picture's source path), run rows, zips and expected counts."""
    anchor = pd.concat([read_str(d / "images.csv").assign(src_root=str(ANCHOR_IMAGES)) for d in ANCHOR_LOGS],
                       ignore_index=True)
    a = ints(anchor, "seed_id")
    anchor = anchor[(a.config_id == CFG) & (a.split == "eval_2000") & a.seed_id.isin(range(5)).values]
    anchor = anchor.assign(_s=anchor.seed_id.astype(int)).sort_values("_s", kind="stable").drop(columns="_s")
    anchor["src"] = [str(Path(r) / f) for r, f in zip(anchor.src_root, anchor.file)]
    anchor_runs = pd.concat([read_str(d / "runs.csv") for d in ANCHOR_LOGS], ignore_index=True)
    anchor_runs = anchor_runs[(anchor_runs.config_id == CFG) & (anchor_runs.split == "eval_2000")]

    keys500 = set(int(k) for k in m2.load_split("eval_500", root=RESULTS / "m2_splits")["caption_idx"])
    clip500 = anchor[(anchor.seed_id == "2") & anchor["key"].astype(int).isin(keys500)].copy()
    clip500["split"] = "eval_500"
    clip500["file"] = [f"eval_500/{CFG}/{k}_s2.png" for k in clip500["key"]]

    bert = read_str(BERT_LOG / "images.csv")
    bert["src"] = [str(BERT_IMAGES / f) for f in bert.file]
    bert_runs = read_str(BERT_LOG / "runs.csv")
    b2000 = bert[(bert.config_id == BERT_CFG) & (bert.split == "eval_2000") & (bert.seed_id == "1")]
    b500 = bert[(bert.config_id == BERT_CFG) & (bert.split == "eval_500") & (bert.seed_id == "2")]
    assert set(b500["key"].astype(int)) == keys500, "BERT's eval_500 rows are not exactly eval_500's captions"

    return [
        {"name": "santhosh-clip-eval_2000-g7.5-ddim30-s0-1-2-3-4", "rows": anchor, "runs": anchor_runs,
         "zips": {f"images_s{s}.zip": str(s) for s in range(5)}, "expect": {str(s): 2000 for s in range(5)}},
        {"name": "santhosh-clip-eval_500-g7.5-ddim30-s2", "rows": clip500, "runs": runs_behind(anchor_runs, {"2"}),
         "zips": {"images.zip": None}, "expect": {"2": 500}},
        {"name": "santhosh-bert-eval_2000-g7.5-ddim30-s1", "rows": b2000, "runs": bert_runs[bert_runs.split == "eval_2000"],
         "zips": {"images.zip": None}, "expect": {"1": 2000}},
        {"name": "santhosh-bert-eval_500-g7.5-ddim30-s2", "rows": b500, "runs": bert_runs[bert_runs.split == "eval_500"],
         "zips": {"images.zip": None}, "expect": {"2": 500}},
    ]


def check_rows(f: dict) -> None:
    r = ints(f["rows"], "key", "seed_id", "seed", "flagged")
    got = r.seed_id.astype(str).value_counts().to_dict()
    assert got == f["expect"], f"{f['name']}: rows per seed_id {got}, expected {f['expect']}"
    dup = r.duplicated(["split", "key", "seed_id"]).sum()
    assert dup == 0, f"{f['name']}: {dup} repeated (split, key, seed_id)"
    bad = (r.seed != 100000 * r.seed_id + r["key"]).sum()
    assert bad == 0, f"{f['name']}: {bad} rows whose seed is not 100000 x seed_id + key"
    missing = [s for s in f["rows"].src if not Path(s).exists()]
    assert not missing, f"{f['name']}: {len(missing)} pictures missing, e.g. {missing[:3]}"


def flagged_from_sources(f: dict) -> int:
    """The blacked-out count of a folder's pictures, looked up again in the source logs by picture."""
    if f["name"].startswith("santhosh-clip"):
        src = pd.concat([read_str(d / "images.csv") for d in ANCHOR_LOGS], ignore_index=True)
        src = src[(src.config_id == CFG) & (src.split == "eval_2000")]
    else:
        src = read_str(BERT_LOG / "images.csv")
        src = src[src.config_id == BERT_CFG]
    look = {(str(Path(s).as_posix())): int(fl) for s, fl in
            zip([str((ANCHOR_IMAGES if f["name"].startswith("santhosh-clip") else BERT_IMAGES) / p) for p in src.file],
                src.flagged)}
    return sum(look[Path(s).as_posix()] for s in f["rows"].src)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    folders = plan()
    for f in folders:                                     # check 2 and 3 (files exist), before writing
        check_rows(f)
    total = sum(Path(s).stat().st_size for f in folders for s in f["rows"].src)
    free = shutil.disk_usage(DATA).free                   # check 1
    print(f"pictures to pack: {sum(len(f['rows']) for f in folders)}, {total / 1e9:.2f} GB; free {free / 1e9:.1f} GB "
          f"(need {1.2 * total / 1e9:.2f} GB)", flush=True)
    assert free >= 1.2 * total, "not enough free space: stop and report"
    for f in folders:                                     # check 4
        own = int(f["rows"].flagged.astype(int).sum())
        assert own == flagged_from_sources(f), f"{f['name']}: blacked-out count differs from the source logs"
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    summary = []
    for f in folders:
        d = OUT / f["name"]
        d.mkdir()
        f["rows"][COLS].to_csv(d / "images.csv", index=False, lineterminator="\n")
        f["runs"].to_csv(d / "runs.csv", index=False, lineterminator="\n")
        zips = []
        for zname, seed_id in f["zips"].items():
            rows = f["rows"] if seed_id is None else f["rows"][f["rows"].seed_id == seed_id]
            zpath = d / zname
            t1 = time.time()
            with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
                for src, file in zip(rows.src, rows.file):
                    z.write(src, "images/" + file)
            with zipfile.ZipFile(zpath) as z:            # check 3, reopened
                names = z.namelist()
                assert names == ["images/" + x for x in rows.file], f"{zpath.name}: names differ from its CSV rows"
                assert len(set(names)) == len(names), f"{zpath.name}: repeated names"
                bad = z.testzip()
                assert bad is None, f"{zpath.name}: testzip found a bad file: {bad}"
            zips.append({"zip": zname, "pictures": len(rows), "bytes": zpath.stat().st_size, "sha256": sha256(zpath)})
            print(f"[{(time.time() - t0) / 60:5.1f} min] {f['name']}/{zname}: {len(rows)} pictures, "
                  f"{zpath.stat().st_size / 1e9:.3f} GB, checked in {time.time() - t1:.0f} s", flush=True)
        per_seed = (f["rows"].assign(fl=f["rows"].flagged.astype(int)).groupby("seed_id")
                    .agg(pictures=("fl", "size"), blacked_out=("fl", "sum")))
        runs = f["runs"]
        lines = [f"{f['name']}", "", "Pictures and blacked-out pictures per seed_id:"]
        lines += [f"  seed_id {s}: {int(r.pictures)} pictures, {int(r.blacked_out)} blacked out" for s, r in per_seed.iterrows()]
        lines += ["", "Zips (ZIP_STORED, each picture stored as images/<file>):"]
        lines += [f"  {z['zip']}: {z['pictures']} pictures, {z['bytes']} bytes, sha256 {z['sha256']}" for z in zips]
        lines += ["", "From runs.csv:", f"  protocol sha: {', '.join(sorted(set(runs.protocol_sha)))}",
                  f"  GPU: {', '.join(sorted(set(runs.gpu)))}", "", "Notes:"]
        lines += [f"  - {n}" for n in NOTES]
        (d / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        summary.append({"folder": f["name"], "rows": len(f["rows"]), "blacked_out": int(f["rows"].flagged.astype(int).sum()),
                        "zips": zips, "runs_rows": len(runs),
                        "runs_n_images": [int(x) for x in runs.n_images], "runs_n_flagged": [int(x) for x in runs.n_flagged]})
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"done: {len(folders)} folders, {size / 1e9:.3f} GB in data/for_drive/, in {(time.time() - t0) / 60:.1f} min",
          flush=True)
    for s in summary:
        print(s, flush=True)


if __name__ == "__main__":
    main()
