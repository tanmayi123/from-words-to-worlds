"""Milestone 3, E5: objects from the first course project, taught to Stable Diffusion with LoRA.

Pre-registered in docs/m3_preregistration.md, section 5. Four objects of Project 1, one per team
member, each get their own LoRA (rank 8 on the UNet's attention projections) trained on that
object's training-split photos only. The pictures are judged by Project 1's own classifier
(ConvNeXt-Tiny, 73 classes), by FID and KID against the object's validation and test photos (which
no training used), and, for "next to a cup", by whether the M2 judges still find the cup.

Phases (run from the project folder; each one can be run again and skips finished work):
  prepare            each object's training-split photos (background-only photos excluded),
                     upscaled to 512 x 512 (bicubic), into data/m3_p1_lora/train/<OBJECT_ID>/; the
                     validation and test photos listed as the FID and KID reference
  classifier-check   the Project 1 classifier, rebuilt exactly as its notebook builds it, must give
                     the probabilities Project 1 stored for the four objects' test photos, or stop
                     (the gate: it catches a wrong rebuild); its accuracy on each object's
                     validation and test photos is reported beside it
  train [--object]   one LoRA per object with diffusers' DreamBooth LoRA example from v0.42.1, kept
                     unchanged in third_party/diffusers_v0.42.1/: instance prompt "a photo of sks
                     <name>", resolution 512, rank 8, 800 steps, learning rate 1e-4, batch 1,
                     seed 0, fp16 mixed precision, gradient checkpointing, no prior preservation
  generate           five prompts x seeds 0 to 9 per object with its LoRA, and the same prompts
                     without "sks" and without the LoRA (the control); seed 100000 x seed_id +
                     prompt number, so a LoRA picture and its control start from the same noise
  evaluate           the classifier on every picture (LoRA against control, paired), FID and KID
                     (m2_scoring), the cup, summary.json, per_image.csv and one figure per object

Project 1 is read only. Its folder is found next to this project's (PROJECT - 1 beside PROJECT - 2),
or given with --p1 or the P1_DIR environment variable.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m2_scoring as sc  # noqa: E402
import m2_timing as mt  # noqa: E402
from w2w import m2_protocol as m2  # noqa: E402
from w2w.paths import DATA, RESULTS, ROOT  # noqa: E402

OBJECTS = {"OBJ012": ("computer keyboard", 11), "OBJ037": ("candle", 36),
           "OBJ041": ("table fan", 40), "OBJ046": ("smartwatch", 45)}
PROMPTS = ("a photo of sks {}", "a photo of sks {} on a wooden table", "a photo of sks {} in a living room",
           "a photo of sks {} outdoors", "a photo of sks {} next to a cup")
CUP_PROMPT = 4
SEED_IDS = tuple(range(10))
TRAIN = {"resolution": 512, "rank": 8, "max_train_steps": 800, "learning_rate": 1e-4, "train_batch_size": 1,
         "seed": 0, "mixed_precision": "fp16"}
N_CLASSES, IMG = 73, 224
EXACT_TOL = 1e-3            # the gate: stored and rebuilt probabilities may differ by at most this
FIRST_BAR = 0.95            # the task's first gate, kept as information only (see GATE_NOTE)
GATE = ("the rebuilt classifier gives the same prediction as Project 1's stored test probabilities on every "
        "test photo of the four objects, with every probability within 0.001")
GATE_NOTE = ("Changed on December 2, 2026, before any LoRA was trained: the task first asked for at least 95% "
             "accuracy on each object's validation and test photos, a bar meant to catch a wrong rebuild. The "
             "rebuild proved exact while the keyboard scored 26 of 28, so the gate is now the exact rebuild "
             "itself, and each object's accuracy is reported as the best score its pictures can reach.")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

OUT = RESULTS / "m3_p1_lora"
WORK = DATA / "m3_p1_lora"
TRAIN_DIR, LORA_DIR, PICS = WORK / "train", WORK / "lora", WORK / "pictures"
TRAINER = ROOT / "third_party" / "diffusers_v0.42.1" / "train_dreambooth_lora.py"
LORA_FILE = "pytorch_lora_weights.safetensors"


def p1_dir(args=None) -> Path:
    if args is not None and getattr(args, "p1", None):
        return Path(args.p1)
    if os.environ.get("P1_DIR"):
        return Path(os.environ["P1_DIR"])
    return ROOT.parents[3] / "PROJECT - 1"


def p1_paths(p1: Path) -> dict:
    m1 = p1 / "Milestone 1" / "milestone1_outputs_v2"
    return {"photos": p1 / "Dataset Folder" / "Dataset", "split": m1 / "split.csv",
            "best": m1 / "experiments" / "E_convnext_tiny_finetune" / "best.pt",
            "test_probs": m1 / "experiments" / "E_convnext_tiny_finetune" / "test_probs.npz"}


# ------------------------------------------------------------------ prompts and seeds

def lora_prompt(p: int, name: str) -> str:
    return PROMPTS[p].format(name)


def control_prompt(p: int, name: str) -> str:
    """The same prompt without "sks" (and painted without the LoRA)."""
    return PROMPTS[p].format(name).replace("sks ", "")


def seed_for(seed_id: int, p: int) -> int:
    """100000 x seed + prompt number, the M2 seed rule with the prompt number as the key."""
    return m2.seed_for(p, seed_id)


def picture_path(obj: str, kind: str, p: int, seed_id: int) -> Path:
    return PICS / obj / kind / f"p{p}_s{seed_id}.png"


# ------------------------------------------------------------------ phase 1: prepare

def photo_table(p1: Path) -> pd.DataFrame:
    """split.csv's rows for the four objects, with their files; background-only photos are left out."""
    paths = p1_paths(p1)
    sp = pd.read_csv(paths["split"])
    t = sp[sp.class_name.isin(OBJECTS)].copy()
    t = t[~t.fname.str.contains("_bg_")]
    for obj, (_, label) in OBJECTS.items():
        assert (t[t.class_name == obj].label == label).all(), f"{obj}: label differs from {label}"
    t["path"] = [str(paths["photos"] / f"images_{c}" / f) for c, f in zip(t.class_name, t.fname)]
    t["name"] = t.class_name.map(lambda c: OBJECTS[c][0])
    t["role"] = np.where(t.split == "train", "train", "reference")
    return t.rename(columns={"class_name": "object"})[["object", "name", "label", "fname", "split", "role", "path"]]


def prepare(args) -> None:
    from PIL import Image, ImageOps
    p1 = p1_dir(args)
    t = photo_table(p1)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for obj in OBJECTS:
        d = TRAIN_DIR / obj
        d.mkdir(parents=True, exist_ok=True)
        tr = t[(t.object == obj) & (t.role == "train")]
        for f, path in zip(tr.fname, tr.path):
            dst = d / (Path(f).stem + ".png")
            if not dst.exists():
                with Image.open(path) as im:
                    ImageOps.exif_transpose(im).convert("RGB").resize((512, 512), Image.BICUBIC).save(dst)
        folder = p1_paths(p1)["photos"] / f"images_{obj}"
        n_bg = sum(1 for f in folder.iterdir() if "_bg_" in f.name)
        s = t[t.object == obj]
        rows.append({"object": obj, "name": OBJECTS[obj][0], "label": OBJECTS[obj][1],
                     "train": int((s.split == "train").sum()), "val": int((s.split == "val").sum()),
                     "test": int((s.split == "test").sum()), "reference": int((s.role == "reference").sum()),
                     "train_files_written": len(list(d.glob("*.png"))), "background_only_in_folder": n_bg})
    t.drop(columns="path").to_csv(OUT / "photos.csv", index=False, lineterminator="\n")
    counts = pd.DataFrame(rows)
    counts.to_csv(OUT / "photo_counts.csv", index=False, lineterminator="\n")
    print("prepare: photos per object (training photos upscaled to 512 x 512 in data/m3_p1_lora/train/)")
    print(counts.to_string(index=False), flush=True)


# ------------------------------------------------------------------ the Project 1 classifier

class P1Classifier:
    """ConvNeXt-Tiny with a 73-class head, rebuilt as Project 1's notebook builds it (torchvision,
    classifier[2] replaced, best.pt loaded), fed as the notebook feeds it: EXIF-corrected RGB,
    squashed to 224 x 224 (bicubic), ImageNet normalisation, channels-last, fp16 autocast."""

    def __init__(self, best: Path, device: str = "cuda"):
        import torch
        import torch.nn as nn
        from PIL import Image
        from torchvision import models, transforms as T
        Image.MAX_IMAGE_PIXELS = None    # as Project 1's notebook: some of its own photos are 16,128 x 16,128
        m = models.convnext_tiny(weights=None)            # every weight is replaced by best.pt below
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, N_CLASSES)
        m.load_state_dict(torch.load(best, map_location="cpu"))
        self.torch, self.device = torch, torch.device(device)
        self.model = m.to(self.device, memory_format=torch.channels_last).eval()
        self.tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    @staticmethod
    def load(path):
        """Project 1's safe_load: a reduced-size JPEG decode for huge photos, EXIF transpose, RGB,
        squashed to 224 x 224 with bicubic resampling."""
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im.draft("RGB", (IMG * 2, IMG * 2))
            im = ImageOps.exif_transpose(im).convert("RGB")
            return im.resize((IMG, IMG), Image.Resampling.BICUBIC)

    def probs(self, paths, batch: int = 64) -> np.ndarray:
        torch, out = self.torch, []
        with torch.no_grad():
            for i in range(0, len(paths), batch):
                x = torch.stack([self.tf(self.load(p)) for p in paths[i:i + batch]])
                x = x.to(self.device).to(memory_format=torch.channels_last)
                with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                    enabled=self.device.type == "cuda"):
                    out.append(self.model(x).float().softmax(1).cpu().numpy())
        return np.concatenate(out)


def classifier_check(args) -> None:
    p1 = p1_dir(args)
    paths = p1_paths(p1)
    t = photo_table(p1)
    clf = P1Classifier(paths["best"], args.device)
    ref = t[t.role == "reference"].reset_index(drop=True)
    pr = clf.probs(ref.path.tolist())
    ref["pred"] = pr.argmax(1)
    res = {}
    for obj in OBJECTS:
        r = ref[ref.object == obj]
        acc = float((r.pred == r.label).mean())
        res[obj] = {"name": OBJECTS[obj][0], "photos": int(len(r)), "correct": int((r.pred == r.label).sum()),
                    "accuracy": round(acc, 4), "at_least_95_percent": bool(acc >= FIRST_BAR),
                    "wrong": [f"{f} ({s})" for f, s in zip(r[r.pred != r.label].fname, r[r.pred != r.label].split)]}
    # The stored test probabilities of the selected model, row for row against split.csv's test rows
    sp = pd.read_csv(paths["split"])
    z = np.load(paths["test_probs"])
    test = sp[sp.split == "test"].reset_index(drop=True)
    assert np.array_equal(z["y"], test.label.values), "stored test labels are not in split.csv order"
    mine = test[test.class_name.isin(OBJECTS)]
    ours = clf.probs([str(paths["photos"] / f"images_{c}" / f) for c, f in zip(mine.class_name, mine.fname)])
    stored = z["clean"][mine.index.values]
    full = None
    if args.full_test:
        # the dataset folder has changed since Project 1 ran (some files renamed or removed), so only
        # the test photos that are still there are compared, each with its own stored row
        files = [paths["photos"] / f"images_{c}" / f for c, f in zip(test.class_name, test.fname)]
        here = np.array([f.exists() for f in files])
        allp = clf.probs([str(f) for f, h in zip(files, here) if h])
        st = z["clean"][here]
        full = {"photos": int(len(test)), "photos_found": int(here.sum()), "photos_missing": int((~here).sum()),
                "accuracy_found": round(float((allp.argmax(1) == test.label.values[here]).mean()), 4),
                "stored_accuracy_same_photos": round(float((st.argmax(1) == z["y"][here]).mean()), 4),
                "stored_accuracy_all": round(float((z["clean"].argmax(1) == z["y"]).mean()), 4),
                "same_prediction": round(float((allp.argmax(1) == st.argmax(1)).mean()), 4),
                "max_abs_prob_difference": round(float(np.abs(allp - st).max()), 5)}
    same = float((ours.argmax(1) == stored.argmax(1)).mean())
    gap = float(np.abs(ours - stored).max())
    per_obj_stored = {}
    for obj in OBJECTS:
        k = (mine.class_name == obj).values
        per_obj_stored[obj] = {"test_photos": int(k.sum()),
                               "stored_correct": int((stored[k].argmax(1) == OBJECTS[obj][1]).sum()),
                               "rebuilt_correct": int((ours[k].argmax(1) == OBJECTS[obj][1]).sum())}
    summary = {"gate": GATE, "gate_note": GATE_NOTE, "passes": bool(same == 1.0 and gap <= EXACT_TOL),
               "against_stored_test_probabilities": {
                   "photos": int(len(mine)), "same_prediction": round(same, 4),
                   "max_abs_prob_difference": round(gap, 6), "tolerance": EXACT_TOL, "per_object": per_obj_stored,
                   "stored_test_accuracy_all_73_classes": round(float((z["clean"].argmax(1) == z["y"]).mean()), 4)},
               "accuracy_on_validation_and_test_photos": res,
               "all_test_photos": full}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "classifier_check.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("classifier-check:")
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["passes"]:
        raise SystemExit("the rebuilt classifier does not reproduce Project 1's stored probabilities: stop and report")


# ------------------------------------------------------------------ phase 2: train

def trainer_args(obj: str) -> list[str]:
    name = OBJECTS[obj][0]
    return ["--pretrained_model_name_or_path", m2.SD_ID,
            "--instance_data_dir", str(TRAIN_DIR / obj),
            "--instance_prompt", f"a photo of sks {name}",
            "--output_dir", str(LORA_DIR / obj),
            "--resolution", str(TRAIN["resolution"]), "--rank", str(TRAIN["rank"]),
            "--max_train_steps", str(TRAIN["max_train_steps"]), "--learning_rate", str(TRAIN["learning_rate"]),
            "--train_batch_size", str(TRAIN["train_batch_size"]), "--seed", str(TRAIN["seed"]),
            "--mixed_precision", TRAIN["mixed_precision"], "--gradient_checkpointing"]


def run_trainer(argv: list[str]) -> None:
    """Run the unchanged example script in this process, then report PyTorch's peak GPU memory."""
    import runpy
    import torch
    sys.argv = [str(TRAINER)] + argv
    runpy.run_path(str(TRAINER), run_name="__main__")
    peak = {"max_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
            "max_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)}
    print("TRAINER_PEAK " + json.dumps(peak), flush=True)


def gpu_used_mb() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60).stdout
    return float(out.strip().splitlines()[0])


def train(args) -> None:
    import hashlib
    assert TRAINER.exists(), f"{TRAINER} is missing"
    objs = [args.object] if args.object else list(OBJECTS)
    OUT.mkdir(parents=True, exist_ok=True)
    log_csv = OUT / "training.csv"
    for obj in objs:
        weights = LORA_DIR / obj / LORA_FILE
        if weights.exists():
            print(f"train {obj}: {weights.relative_to(ROOT).as_posix()} exists; skipped", flush=True)
            continue
        assert len(list((TRAIN_DIR / obj).glob("*.png"))) > 0, "run prepare first"
        log = WORK / f"train_{obj}.log"
        base = gpu_used_mb()
        peak, stop = [base], threading.Event()

        def watch():
            while not stop.is_set():
                try:
                    peak.append(gpu_used_mb())
                except Exception:
                    pass
                stop.wait(2.0)

        th = threading.Thread(target=watch, daemon=True)
        th.start()
        t0 = time.time()
        print(f"train {obj} ({OBJECTS[obj][0]}): started {time.strftime('%H:%M:%S')}, GPU memory in use before: "
              f"{base:.0f} MiB; log {log.relative_to(ROOT).as_posix()}", flush=True)
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "_trainer", *trainer_args(obj)],
                                cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        secs = time.time() - t0
        stop.set()
        th.join()
        text = log.read_text(encoding="utf-8", errors="replace")
        torch_peak = {}
        for line in text.splitlines():
            if line.startswith("TRAINER_PEAK "):
                torch_peak = json.loads(line[len("TRAINER_PEAK "):])
        oom = "out of memory" in text.lower()
        row = {"object": obj, "name": OBJECTS[obj][0], "exit_code": rc, "minutes": round(secs / 60, 2),
               "gpu_mib_before": round(base), "gpu_mib_peak_total": round(max(peak)),
               "gpu_mib_peak_added": round(max(peak) - base),
               "torch_max_allocated_mib": torch_peak.get("max_allocated_mb", ""),
               "torch_max_reserved_mib": torch_peak.get("max_reserved_mb", ""), "out_of_memory": int(oom),
               "weights": weights.relative_to(ROOT).as_posix() if weights.exists() else "",
               "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()[:12] if weights.exists() else ""}
        mt.append_csv(log_csv, [row], list(row))
        print(f"train {obj}: exit {rc}, {secs / 60:.1f} min, GPU memory peak {max(peak):.0f} MiB in all "
              f"({max(peak) - base:.0f} MiB above the {base:.0f} before), PyTorch peak {torch_peak}", flush=True)
        if rc != 0 or not weights.exists():
            raise SystemExit(f"training {obj} failed (exit {rc}{', out of memory' if oom else ''}): see {log}")


# ------------------------------------------------------------------ phase 3: generate

GEN_COLUMNS = ["object", "name", "kind", "prompt_no", "seed_id", "seed", "prompt", "file", "flagged", "seconds"]


def generate(args) -> None:
    pipe = m2.load_pipeline(args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "generated.csv"
    done = set(pd.read_csv(log).file) if log.exists() else set()
    t0, made = time.time(), 0

    def paint(obj, kind, p, s, prompt):
        nonlocal made
        path = picture_path(obj, kind, p, s)
        rel = path.relative_to(WORK).as_posix()
        if rel in done and path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        img, flagged, secs = m2.generate(pipe, prompt, m2.ANCHOR, seed_for(s, p))
        img.save(path)
        mt.append_csv(log, [{"object": obj, "name": OBJECTS[obj][0], "kind": kind, "prompt_no": p, "seed_id": s,
                             "seed": seed_for(s, p), "prompt": prompt, "file": rel, "flagged": int(flagged),
                             "seconds": round(secs, 3)}], GEN_COLUMNS)
        done.add(rel)
        made += 1

    # the controls first, from the plain model, before any LoRA has been loaded
    for obj, (name, _) in OBJECTS.items():
        for p in range(len(PROMPTS)):
            for s in SEED_IDS:
                paint(obj, "control", p, s, control_prompt(p, name))
        print(f"[{(time.time() - t0) / 60:5.1f} min] generate: {obj} controls done ({made} new so far)", flush=True)
    checks = []
    for obj, (name, _) in OBJECTS.items():
        weights = LORA_DIR / obj / LORA_FILE
        assert weights.exists(), f"{weights} is missing: run train first"
        pipe.load_lora_weights(str(LORA_DIR / obj), weight_name=LORA_FILE, adapter_name=obj)
        for p in range(len(PROMPTS)):
            for s in SEED_IDS:
                paint(obj, "lora", p, s, lora_prompt(p, name))
        pipe.unload_lora_weights()
        # after unloading, the plain model must paint its control again pixel for pixel
        from PIL import Image
        img, _, _ = m2.generate(pipe, control_prompt(0, name), m2.ANCHOR, seed_for(0, 0))
        ref = np.asarray(Image.open(picture_path(obj, "control", 0, 0)).convert("RGB"), dtype=np.int16)
        diff = int(np.abs(np.asarray(img, dtype=np.int16) - ref).max())
        checks.append({"object": obj, "control_repainted_after_unload_max_pixel_diff": diff})
        print(f"[{(time.time() - t0) / 60:5.1f} min] generate: {obj} LoRA pictures done; after unloading its LoRA "
              f"the control p0_s0 repaints with largest pixel difference {diff}", flush=True)
        if diff != 0:
            raise SystemExit("the LoRA did not unload cleanly: stop and report")
    (OUT / "unload_check.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    g = pd.read_csv(log)
    print(f"generate done: {made} new pictures in {(time.time() - t0) / 60:.1f} min; {len(g)} in the log, "
          f"{int(g.flagged.sum())} blacked out, {g.seconds.mean():.2f} s each", flush=True)


# ------------------------------------------------------------------ phase 4: evaluate

def paired(lora: pd.Series, control: pd.Series) -> dict:
    """Mean of the paired differences (LoRA minus control) with a bootstrap interval over pairs."""
    d = (lora.astype(float).values - control.astype(float).values)
    if len(d) == 0:
        return {"lora": None, "control": None, "difference": None, "ci95": [None, None], "n_pairs": 0}
    est, lo, hi = sc.mean_with_ci(d)
    return {"lora": round(float(lora.mean()), 4), "control": round(float(control.mean()), 4),
            "difference": round(est, 4), "ci95": [round(lo, 4), round(hi, 4)], "n_pairs": int(len(d))}


def pairs_table(per: pd.DataFrame) -> pd.DataFrame:
    """One row per (object, prompt, seed) with the LoRA and the control picture side by side; a pair
    with a blacked-out picture on either side is dropped."""
    key = ["object", "prompt_no", "seed_id"]
    a = per[per.kind == "lora"].set_index(key)
    b = per[per.kind == "control"].set_index(key)
    t = a.join(b, lsuffix="_lora", rsuffix="_control", how="inner")
    t = t[(t.flagged_lora == 0) & (t.flagged_control == 0)]
    return t.reset_index()


def evaluate(args) -> None:
    import torch
    from PIL import Image
    p1 = p1_dir(args)
    paths = p1_paths(p1)
    g = pd.read_csv(OUT / "generated.csv")
    assert len(g) == len(OBJECTS) * len(PROMPTS) * len(SEED_IDS) * 2, "run generate first"
    photos = photo_table(p1)
    names = pd.read_csv(paths["split"]).drop_duplicates("label").set_index("label").class_name
    files = [str(WORK / f) for f in g.file]

    # the classifier on every picture
    clf = P1Classifier(paths["best"], args.device)
    pr = clf.probs(files)
    per = g.copy()
    per["label"] = per.object.map(lambda o: OBJECTS[o][1])
    per["pred_label"] = pr.argmax(1)
    per["pred_object"] = per.pred_label.map(names)
    per["p_object"] = [round(float(pr[i, lab]), 4) for i, lab in enumerate(per.label)]
    per["p_top"] = pr.max(1).round(4)
    per["recognized"] = (per.pred_label == per.label).astype(int)
    # the same classifier on each object's real validation and test photos: the best score that
    # object's pictures can reach under this classifier
    ref = photos[photos.role == "reference"].reset_index(drop=True)
    ref["ok"] = clf.probs(ref.path.tolist()).argmax(1) == ref.label.values
    real = {obj: {"accuracy": round(float(q.ok.mean()), 4), "correct": int(q.ok.sum()), "n": int(len(q))}
            for obj, q in ref.groupby("object")}
    real_pooled = {"accuracy": round(float(ref.ok.mean()), 4), "correct": int(ref.ok.sum()), "n": int(len(ref))}
    del clf
    torch.cuda.empty_cache()

    # the cup, for "next to a cup", by the M2 judges
    cup = per.prompt_no == CUP_PROMPT
    j = mt.Judges(args.device)
    scores = []
    cup_files = [files[i] for i in np.flatnonzero(cup.values)]
    for i in range(0, len(cup_files), 8):
        scores += j.scores([Image.open(f).convert("RGB") for f in cup_files[i:i + 8]])
    for c in ("cup_frcnn", "cup_retina", "cup_owl", "cup_present"):
        per[c] = np.nan
    fr = [round(s["cup"][0], 4) for s in scores]
    re = [round(s["cup"][1], 4) for s in scores]
    ow = [round(s["cup"][2], 4) for s in scores]
    per.loc[cup, "cup_frcnn"], per.loc[cup, "cup_retina"], per.loc[cup, "cup_owl"] = fr, re, ow
    per.loc[cup, "cup_present"] = [int(mt.judge_group(f, o) == "present") for f, o in zip(fr, ow)]
    del j
    torch.cuda.empty_cache()
    per.to_csv(OUT / "per_image.csv", index=False, lineterminator="\n")

    # recognition, LoRA against control, paired by prompt and seed
    pt = pairs_table(per)
    rec = {"per_object": {}, "per_prompt": {}, "pooled": None}
    for obj in OBJECTS:
        s = pt[pt.object == obj]
        rec["per_object"][obj] = {"name": OBJECTS[obj][0], "real_photos": real[obj],
                                  **paired(s.recognized_lora, s.recognized_control),
                                  "per_prompt": {PROMPTS[p].format("X").replace("a photo of sks X", "").strip() or
                                                 "(plain)": {"lora": round(float(q.recognized_lora.mean()), 4),
                                                             "control": round(float(q.recognized_control.mean()), 4),
                                                             "n_pairs": int(len(q))}
                                                 for p, q in s.groupby("prompt_no")}}
    for p, q in pt.groupby("prompt_no"):
        rec["per_prompt"][PROMPTS[p]] = paired(q.recognized_lora, q.recognized_control)
    rec["pooled"] = {"real_photos": real_pooled, **paired(pt.recognized_lora, pt.recognized_control)}
    rec["real_photos_note"] = ("real_photos is the classifier's accuracy on the object's own validation and test "
                               "photos, which no training used: the best score that object's pictures can reach "
                               "under this classifier")
    p1_reading ={obj: bool(v["ci95"][0] is not None and v["ci95"][0] > 0) for obj, v in rec["per_object"].items()}
    p1_reading["pooled"] = bool(rec["pooled"]["ci95"][0] is not None and rec["pooled"]["ci95"][0] > 0)

    # FID and KID against the object's validation and test photos, both sides at 224 x 224
    scorers = sc.Scorers(args.device)
    fk = {}
    for obj in OBJECTS:
        ref_paths = photos[(photos.object == obj) & (photos.role == "reference")].path.tolist()
        f_ref = scorers.inception_features([sc.load_rgb(p, size=IMG) for p in ref_paths])
        fk[obj] = {"n_reference": len(ref_paths)}
        for kind in ("lora", "control"):
            q = per[(per.object == obj) & (per.kind == kind) & (per.flagged == 0)]
            f_gen = scorers.inception_features([sc.load_rgb(WORK / f, size=IMG) for f in q.file])
            kid, lo, hi = sc.kid_with_ci(f_gen, f_ref)
            fk[obj][kind] = {"n": int(len(q)), "fid": round(sc.fid(f_gen, f_ref), 2),
                             "kid_x1000": round(kid, 2), "kid_ci95": [round(lo, 2), round(hi, 2)]}
    warning = ("FID and KID here compare 50 pictures with 28 or 29 photos per object, far below the 2,048 "
               "Inception dimensions: both are unreliable at this size and are reported only as the "
               "pre-registration asks. KID uses all images at once (the full-set form of the subset-size rule).")

    # the cup: missing with the LoRA against without, paired by object and seed
    cp = pt[pt.prompt_no == CUP_PROMPT]
    cup_res = {"per_object": {}, "pooled": None}
    for obj in OBJECTS:
        s = cp[cp.object == obj]
        cup_res["per_object"][obj] = paired(1 - s.cup_present_lora, 1 - s.cup_present_control)
    cup_res["pooled"] = paired(1 - cp.cup_present_lora, 1 - cp.cup_present_control)

    import diffusers
    import peft
    import torchmetrics
    summary = {
        "experiment": "E5, Project 1 objects through LoRA (pre-registered)",
        "preregistration": "docs/m3_preregistration.md, section 5",
        "settings": {"objects": {o: {"name": n, "label": lab} for o, (n, lab) in OBJECTS.items()},
                     "prompts": list(PROMPTS), "control": "the same prompts without 'sks', painted without the LoRA",
                     "seed_ids": list(SEED_IDS), "seed_rule": "100000 x seed_id + prompt number (the M2 rule)",
                     "sampler": "the M2 anchor: DDIM, leading spacing, 30 steps, guidance 7.5, safety checker on",
                     "training": {**TRAIN, "instance_prompt": "a photo of sks <name>", "gradient_checkpointing": True,
                                  "prior_preservation": False,
                                  "script": "third_party/diffusers_v0.42.1/train_dreambooth_lora.py (unchanged)",
                                  "script_sha256": sha256(TRAINER)},
                     "classifier": "Project 1 E_convnext_tiny_finetune/best.pt, rebuilt as its notebook builds it",
                     "classifier_gate": GATE, "classifier_gate_note": GATE_NOTE,
                     "fid_kid": f"m2_scoring {sc.SCORING_VERSION}: Scorers().inception_features, fid, kid_with_ci; "
                                "both sides loaded with load_rgb(path, size=224)",
                     "cup": "M2 judges: Faster R-CNN v2 >= 0.5 or OWL-ViT >= 0.1 on 'cup'",
                     "bootstrap": "2,000 resamples of (prompt, seed) pairs, seed 0 (m2_scoring.mean_with_ci)"},
        "versions": {"diffusers": diffusers.__version__, "peft": peft.__version__, "torch": torch.__version__,
                     "torchmetrics": torchmetrics.__version__, "protocol_sha": m2.protocol_sha(),
                     "script_sha": mt.file_sha(Path(__file__))},
        "counts": {"pictures": int(len(per)), "blacked_out": int(per.flagged.sum()),
                   "blacked_out_lora": int(per[per.kind == "lora"].flagged.sum()),
                   "blacked_out_control": int(per[per.kind == "control"].flagged.sum()),
                   "pairs_used": int(len(pt)), "cup_pairs_used": int(len(cp))},
        "recognition": rec,
        "P1_lora_recognised_more_often": {"rule": "interval of the paired difference above 0", **p1_reading},
        "fid_kid": fk, "fid_kid_warning": warning,
        "cup_missing": cup_res,
        "P2_cup_missing_more_with_lora": {"note": "exploratory direction; the interval is reported either way",
                                          "difference": cup_res["pooled"]["difference"],
                                          "ci95": cup_res["pooled"]["ci95"]},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    figures(per, photos, real)
    report(summary)


def sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def report(s: dict) -> None:
    c = s["counts"]
    print(f"evaluate: {c['pictures']} pictures ({c['blacked_out']} blacked out); {c['pairs_used']} LoRA-control "
          f"pairs used, {c['cup_pairs_used']} for the cup")
    print("\nrecognised as the object by the Project 1 classifier (share). 'real photos' is the same classifier on "
          "the object's own validation and test photos, the best its pictures can reach; then LoRA, control, and "
          "LoRA minus control with its 95% interval:")
    for obj, v in s["recognition"]["per_object"].items():
        rp = v["real_photos"]
        print(f"  {obj} {v['name']:<18} real photos {rp['accuracy']:.3f} ({rp['correct']}/{rp['n']})  LoRA {v['lora']:.3f}  "
              f"control {v['control']:.3f}  difference {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  "
              f"n={v['n_pairs']}")
        for pname, q in v["per_prompt"].items():
            print(f"      {pname:<22} LoRA {q['lora']:.2f}  control {q['control']:.2f}  n={q['n_pairs']}")
    v = s["recognition"]["pooled"]
    rp = v["real_photos"]
    print(f"  pooled                    real photos {rp['accuracy']:.3f} ({rp['correct']}/{rp['n']})  LoRA {v['lora']:.3f}  "
          f"control {v['control']:.3f}  difference {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  "
          f"n={v['n_pairs']}")
    print("  per prompt, all objects:")
    for pname, q in s["recognition"]["per_prompt"].items():
        print(f"      {pname:<40} LoRA {q['lora']:.3f}  control {q['control']:.3f}  difference {q['difference']:+.3f} "
              f"[{q['ci95'][0]:+.3f}, {q['ci95'][1]:+.3f}]")
    print(f"P1 (interval above 0): {json.dumps({k: v for k, v in s['P1_lora_recognised_more_often'].items() if k != 'rule'})}")
    print("\nFID and KID x 1000 against each object's validation and test photos:")
    for obj, v in s["fid_kid"].items():
        print(f"  {obj} (n_ref {v['n_reference']}): LoRA FID {v['lora']['fid']:.1f}, KID {v['lora']['kid_x1000']:.1f} "
              f"[{v['lora']['kid_ci95'][0]:.1f}, {v['lora']['kid_ci95'][1]:.1f}]; control FID {v['control']['fid']:.1f}, "
              f"KID {v['control']['kid_x1000']:.1f} [{v['control']['kid_ci95'][0]:.1f}, {v['control']['kid_ci95'][1]:.1f}]")
    print(f"  WARNING: {s['fid_kid_warning']}")
    print("\ncup missing in 'next to a cup' (share; LoRA minus control):")
    for obj, v in s["cup_missing"]["per_object"].items():
        print(f"  {obj}: LoRA {v['lora']:.2f}  control {v['control']:.2f}  difference {v['difference']:+.2f} "
              f"[{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]  n={v['n_pairs']}")
    v = s["cup_missing"]["pooled"]
    print(f"  pooled: LoRA {v['lora']:.3f}  control {v['control']:.3f}  difference {v['difference']:+.3f} "
          f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  n={v['n_pairs']}", flush=True)


def figures(per: pd.DataFrame, photos: pd.DataFrame, real: dict | None = None, seed_id: int = 0,
            n_real: int = 5) -> None:
    """Per object: the control row and the LoRA row (one picture per prompt, seed_id 0), and a few of
    the training photos the LoRA learned from."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    d = OUT / "figures"
    d.mkdir(parents=True, exist_ok=True)
    short = ["plain", "on a wooden table", "in a living room", "outdoors", "next to a cup"]
    for obj, (name, _) in OBJECTS.items():
        fig, axes = plt.subplots(3, len(PROMPTS), figsize=(2.2 * len(PROMPTS), 7.2))
        for r, kind in enumerate(("control", "lora")):
            for p in range(len(PROMPTS)):
                ax = axes[r][p]
                row = per[(per.object == obj) & (per.kind == kind) & (per.prompt_no == p) & (per.seed_id == seed_id)].iloc[0]
                ax.imshow(Image.open(WORK / row.file))
                ok = "recognised" if row.recognized else f"read as {row.pred_object}"
                ax.set_title(f"{short[p]}\n{ok}", fontsize=7, color="#0b0b0b" if row.recognized else "#b3261e")
                ax.axis("off")
            axes[r][0].text(-0.08, 0.5, "control" if kind == "control" else "LoRA", transform=axes[r][0].transAxes,
                            rotation=90, va="center", ha="right", fontsize=9)
        shown = photos[(photos.object == obj) & (photos.role == "train")].head(n_real)
        for k, ax in enumerate(axes[2]):
            ax.axis("off")
            if k < len(shown):
                ax.imshow(Image.open(shown.path.iloc[k]).convert("RGB"))
                ax.set_title("training photo", fontsize=7)
        axes[2][0].text(-0.08, 0.5, "real", transform=axes[2][0].transAxes, rotation=90, va="center", ha="right",
                        fontsize=9)
        best = f"; the classifier reads {real[obj]['correct']} of {real[obj]['n']} real photos right" if real else ""
        fig.suptitle(f"{obj} {name}: control and LoRA (seed_id {seed_id}), and real photos{best}", fontsize=9)
        fig.tight_layout()
        fig.savefig(d / f"{obj}_grid.png", dpi=130)
        plt.close(fig)


# ------------------------------------------------------------------ command line

PHASES = {"prepare": prepare, "classifier-check": classifier_check, "train": train, "generate": generate,
          "evaluate": evaluate}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_trainer":         # internal: runs the example script
        run_trainer(sys.argv[2:])
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("phase", choices=list(PHASES))
    ap.add_argument("--object", choices=list(OBJECTS), help="train: only this object")
    ap.add_argument("--p1", help="the Project 1 folder (read only)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--full-test", action="store_true", help="classifier-check: also every Project 1 test photo")
    args = ap.parse_args()
    PHASES[args.phase](args)


if __name__ == "__main__":
    main()
