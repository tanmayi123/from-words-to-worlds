"""VQAScore, the evaluation-only judge for E2 and E3 (docs/m3_preregistration.md, section 0).

Runs in its own conda environment, vqa, never in w2w. It only writes scores; the analysis is done elsewhere.

  check   load the model, report peak GPU memory, score 20 sanity objects, time 20 pictures
  e2      Results/m3_vqa/e2_vqa.csv: every original and every future of Results/m3_futures/selection.csv
  e3      Results/m3_vqa/e3_vqa.csv: the paintings E3 replayed (Results/m2_detector/prospective/scores.csv)
  shares  row counts and the share present by VQAScore next to the share present by the M2 rule

Fixed before any score existed:
  model      clip-flant5-xl, through the t2v_metrics package's own CLIPT5Model class and its forward call
  question   "Is there a {class} in the image?" with question_template "{} Please answer yes or no."
             and answer_template "Yes"; {class} is the COCO category name as written in the labels
  score      the probability of "Yes"; present by VQAScore = score of at least 0.5

How the model is reached (a change to the task made on December 2, 2026, before any score existed):
importing t2v_metrics imports every model the package supports, and several of them cannot be imported on
Windows with torch 2.7.1. So the two package __init__ files that pull them in (t2v_metrics and
t2v_metrics.models.vqascore_models) are stood in for by empty packages with the same paths, and only the
module t2v_metrics.models.vqascore_models.clip_t5_model is imported, from the installed package, unedited.
"""
import argparse
import csv
import importlib
import importlib.metadata
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS, DATA = ROOT / "Results", ROOT / "data"
OUT = RESULTS / "m3_vqa"
CACHE = DATA / "m3_vqa" / "hf_cache"
FUTURES, FUTURE_PICS = RESULTS / "m3_futures", DATA / "m3_futures"
PROSPECTIVE = RESULTS / "m2_detector" / "prospective" / "scores.csv"
E3_PICS = DATA / "m2_images" / "eval_2000" / "ddim-leading-s30-g7.5"

MODEL = "clip-flant5-xl"
TEXT = "Is there a {} in the image?"
QUESTION_TEMPLATE = "{} Please answer yes or no."
ANSWER_TEMPLATE = "Yes"
THRESHOLD = 0.5
E3_SEED_IDS = (3, 4, 5)
STOOD_IN = ("t2v_metrics", "t2v_metrics.models.vqascore_models")
IMPORTED = "t2v_metrics.models.vqascore_models.clip_t5_model"

E2_COLUMNS = ["seed_id", "caption_idx", "at", "future", "category", "word_start", "vqa", "present_vqa"]
E3_COLUMNS = ["seed_id", "caption_idx", "category", "word_start", "vqa", "present_vqa"]


def question(category):
    return TEXT.format(category)


def verdict(score):
    return int(score >= THRESHOLD)


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        w.writerows(rows)


def clip_t5_module():
    """The package's CLIP-FlanT5 module, without the package imports of the other models."""
    spec = importlib.util.find_spec("t2v_metrics")
    base = Path(spec.submodule_search_locations[0])
    for name in STOOD_IN:
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(base.joinpath(*name.split(".")[1:]))]
            sys.modules[name] = m
    return importlib.import_module(IMPORTED)


class Judge:
    def __init__(self, device="cuda"):
        import torch
        self.torch = torch
        mod = clip_t5_module()
        assert MODEL in mod.CLIP_T5_MODELS
        CACHE.mkdir(parents=True, exist_ok=True)
        self.model = mod.CLIPT5Model(model_name=MODEL, device=device, cache_dir=str(CACHE))

    def scores(self, paths, categories):
        """One score per (picture, category) pair: the probability of "Yes"."""
        out = self.model.forward(images=[str(p) for p in paths], texts=[question(c) for c in categories],
                                 question_template=QUESTION_TEMPLATE, answer_template=ANSWER_TEMPLATE)
        return [float(x) for x in out.float().cpu()]


# ------------------------------------------------------------------------------------------------ queries

def e2_picture(seed_id, caption_idx, at, future):
    d = FUTURE_PICS / f"s{seed_id}" / str(caption_idx)
    return d / ("original.png" if at == "" else f"a{int(at):02d}_f{int(future)}.png")


def e2_queries():
    """Per painting of selection.csv: its original, then its futures, one query per labelled object."""
    objects, futures = {}, {}
    for r in read(FUTURES / "judges.csv"):
        k = (r["seed_id"], r["caption_idx"])
        o = (r["category"], r["word_start"])
        if o not in objects.setdefault(k, []):
            objects[k].append(o)
        f = (r["at"], r["future"])
        if f not in futures.setdefault(k, []):
            futures[k].append(f)
    out = []
    for s in read(FUTURES / "selection.csv"):
        k = (s["seed_id"], s["caption_idx"])
        if k not in objects:
            continue
        for at, fut in [("", "")] + futures[k]:
            for cat, ws in objects[k]:
                out.append({"seed_id": k[0], "caption_idx": k[1], "at": at, "future": fut, "category": cat, "word_start": ws})
    return out


def e3_queries():
    """One query per labelled object of the captions present under all of seed_ids 3, 4 and 5."""
    rows = [r for r in read(PROSPECTIVE) if int(r["seed_id"]) in E3_SEED_IDS]
    seeds = {}
    for r in rows:
        seeds.setdefault(r["caption_idx"], set()).add(int(r["seed_id"]))
    keep = {c for c, s in seeds.items() if s == set(E3_SEED_IDS)}
    return [{k: r[k] for k in ("seed_id", "caption_idx", "category", "word_start")} for r in rows if r["caption_idx"] in keep]


def e3_picture(seed_id, caption_idx):
    return E3_PICS / f"{caption_idx}_s{seed_id}.png"


def run(name, queries, columns, picture, args):
    path = OUT / f"{name}_vqa.csv"
    keys = columns[:-2]
    if args.limit:
        queries = queries[:args.limit]
    done = {tuple(r[k] for k in keys) for r in read(path)} if path.exists() else set()
    todo = [q for q in queries if tuple(q[k] for k in keys) not in done]
    missing = [q for q in todo if not picture(q).exists()]
    assert not missing, f"{len(missing)} pictures missing, first {picture(missing[0])}"
    print(f"{name}: {len(queries)} queries, {len(queries) - len(todo)} already scored, {len(todo)} to score", flush=True)
    if not todo:
        return
    judge, t0, last = Judge(args.device), time.time(), 0
    for i in range(0, len(todo), args.batch):
        part = todo[i:i + args.batch]
        s = judge.scores([picture(q) for q in part], [q["category"] for q in part])
        append(path, columns, [{**q, "vqa": f"{v:.6f}", "present_vqa": verdict(v)} for q, v in zip(part, s)])
        n = i + len(part)
        if n - last >= 500 or n == len(todo):
            last = n
            print(f"[{(time.time() - t0) / 60:5.1f} min] {name}: {n}/{len(todo)}, {(time.time() - t0) / n:.3f} s per query", flush=True)
    print(f"{name}: done, {len(read(path))} rows in {path.relative_to(ROOT)}, {time.time() - t0:.0f} s for {len(todo)} queries", flush=True)


# -------------------------------------------------------------------------------------------------- check

def sanity_objects(n=10):
    """n objects both judges call present with high scores and n both call missing, one per painting,
    at most two per category, in the order of judges.csv after sorting by the two scores."""
    rows = read(FUTURES / "judges.csv")
    for r in rows:
        r["_f"], r["_o"] = float(r["frcnn"]), float(r["owl"])

    def pick(pool, key):
        out, seen, cats = [], set(), {}
        for r in sorted(pool, key=key):
            k = (r["seed_id"], r["caption_idx"])
            if k in seen or cats.get(r["category"], 0) >= 2:
                continue
            seen.add(k)
            cats[r["category"]] = cats.get(r["category"], 0) + 1
            out.append(r)
            if len(out) == n:
                break
        return out

    present = pick([r for r in rows if r["_f"] >= 0.9 and r["_o"] >= 0.5], lambda r: -(r["_f"] + r["_o"]))
    absent = pick([r for r in rows if r["_f"] < 0.05 and r["_o"] < 0.02], lambda r: r["_f"] + r["_o"])
    return present, absent


def check(args):
    import torch
    t0 = time.time()
    judge = Judge(args.device)
    load_s = time.time() - t0
    report = {"model": MODEL, "t2v_metrics": importlib.metadata.version("t2v_metrics"), "torch": torch.__version__,
              "transformers": importlib.metadata.version("transformers"), "numpy": importlib.metadata.version("numpy"),
              "stood_in": list(STOOD_IN), "imported": IMPORTED,
              "weights_dtype": str(next(judge.model.model.parameters()).dtype), "load_seconds": round(load_s, 1),
              "text": TEXT, "question_template": QUESTION_TEMPLATE, "answer_template": ANSWER_TEMPLATE, "threshold": THRESHOLD}
    print(f"loaded {MODEL} in {load_s:.0f} s, weights {report['weights_dtype']}, "
          f"GPU memory after loading {torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)
    present, absent = sanity_objects()
    rows = []
    for label, group in (("present", present), ("missing", absent)):
        for r in group:
            v = judge.scores([e2_picture(r["seed_id"], r["caption_idx"], r["at"], r["future"])], [r["category"]])[0]
            rows.append({"expected": label, "seed_id": r["seed_id"], "caption_idx": r["caption_idx"], "at": r["at"],
                         "future": r["future"], "category": r["category"], "frcnn": r["frcnn"], "owl": r["owl"],
                         "vqa": round(v, 6), "present_vqa": verdict(v)})
            print(f"  {label:<8} s{r['seed_id']} {r['caption_idx']:>6} a{int(r['at']):02d} f{r['future']} {r['category']:<16} "
                  f"frcnn {float(r['frcnn']):.3f} owl {float(r['owl']):.3f}  vqa {v:.4f}", flush=True)
    p = [r["vqa"] for r in rows if r["expected"] == "present"]
    m = [r["vqa"] for r in rows if r["expected"] == "missing"]
    report["sanity"] = rows
    report["sanity_passed"] = bool(min(p) >= THRESHOLD and max(m) < THRESHOLD)
    print(f"sanity: present {min(p):.4f} to {max(p):.4f}, missing {min(m):.4f} to {max(m):.4f}, "
          f"{'passed' if report['sanity_passed'] else 'FAILED'}", flush=True)
    # timing: 20 pictures, one query each, in the batches the runs use
    q = e2_queries()[::131][:20]
    torch.cuda.synchronize()
    t0 = time.time()
    for i in range(0, len(q), args.batch):
        part = q[i:i + args.batch]
        judge.scores([e2_picture(x["seed_id"], x["caption_idx"], x["at"], x["future"]) for x in part], [x["category"] for x in part])
    torch.cuda.synchronize()
    per = (time.time() - t0) / len(q)
    n2, n3 = len(e2_queries()), len(e3_queries())
    report.update({"batch": args.batch, "seconds_per_query": round(per, 4), "e2_queries": n2, "e3_queries": n3,
                   "estimated_minutes_e2": round(n2 * per / 60, 1), "estimated_minutes_e3": round(n3 * per / 60, 1),
                   "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   "peak_gpu_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)})
    print(f"timing: {per:.3f} s per query at batch {args.batch}; E2 {n2} queries about {n2 * per / 60:.0f} min, "
          f"E3 {n3} queries about {n3 * per / 60:.0f} min", flush=True)
    print(f"peak GPU memory {report['peak_gpu_memory_gb']} GB allocated, {report['peak_gpu_memory_reserved_gb']} GB reserved", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    if not report["sanity_passed"]:
        sys.exit("the sanity check did not pass")


# ------------------------------------------------------------------------------------------------- shares

def shares(args):
    out = {}
    e2 = read(OUT / "e2_vqa.csv")
    m2 = {(r["seed_id"], r["caption_idx"], r["at"], r["future"], r["category"], r["word_start"]): int(r["present"])
          for r in read(FUTURES / "judges.csv")}
    fut = [r for r in e2 if r["at"] != ""]
    orig = [r for r in e2 if r["at"] == ""]
    out["e2"] = {"rows": len(e2), "paintings": len({(r["seed_id"], r["caption_idx"]) for r in e2}),
                 "futures": {"rows": len(fut), "present_vqa": sum(int(r["present_vqa"]) for r in fut) / len(fut),
                             "present_m2_rule": sum(m2[tuple(r[k] for k in E2_COLUMNS[:6])] for r in fut) / len(fut)},
                 "originals": {"rows": len(orig), "present_vqa": sum(int(r["present_vqa"]) for r in orig) / len(orig)}}
    pro = {(r["seed_id"], r["caption_idx"], r["category"], r["word_start"]): 1 - int(r["missing"]) for r in read(PROSPECTIVE)}
    with_m2 = [r for r in orig if tuple(r[k] for k in E3_COLUMNS[:4]) in pro]
    if with_m2:
        out["e2"]["originals"].update({"rows_with_m2_rule": len(with_m2),
                                       "present_m2_rule": sum(pro[tuple(r[k] for k in E3_COLUMNS[:4])] for r in with_m2) / len(with_m2)})
    e3 = read(OUT / "e3_vqa.csv")
    out["e3"] = {"rows": len(e3), "captions": len({r["caption_idx"] for r in e3}),
                 "present_vqa": sum(int(r["present_vqa"]) for r in e3) / len(e3),
                 "present_m2_rule": sum(pro[tuple(r[k] for k in E3_COLUMNS[:4])] for r in e3) / len(e3)}
    print(json.dumps(out, indent=1))
    (OUT / "shares.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=["check", "e2", "e3", "shares"])
    p.add_argument("--limit", type=int, default=None, help="score only the first N queries (dry run)")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    if args.phase == "check":
        check(args)
    elif args.phase == "e2":
        run("e2", e2_queries(), E2_COLUMNS, lambda q: e2_picture(q["seed_id"], q["caption_idx"], q["at"], q["future"]), args)
    elif args.phase == "e3":
        run("e3", e3_queries(), E3_COLUMNS, lambda q: e3_picture(q["seed_id"], q["caption_idx"]), args)
    else:
        shares(args)


if __name__ == "__main__":
    main()
