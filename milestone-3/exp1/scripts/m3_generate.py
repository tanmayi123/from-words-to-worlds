"""Milestone 3 shared generation: one slice of one model's images, on Colab, Kaggle or a laptop.

Models
  clip         Stable Diffusion 1.5 with its own CLIP text encoder: exactly the M2 anchor path
               (m2_protocol.generate), so these images match M2's pixel for pixel on one GPU type.
  <folder>     a stage-1 connector checkpoint folder holding connector_best.pt, target_stats.pt
               and config.json. The encoder named in config.json reads the caption, the connector
               turns its token states into the 77 x 768 states the UNet expects, and the empty
               prompt for classifier-free guidance goes through the same connector, so no CLIP
               text encoder is used at inference. Give it a short --name (clip-connector, bert, t5).

Everything else is the shared M2 protocol (m2_protocol.py, sha256 starting 8b9a21852c0f): the
seed rule, the CPU-drawn starting noise, the samplers, the safety checker and the generation log.

Each run writes its own folder, so two GPUs or two people never write to the same log:
  <out>/runs.csv, <out>/images.csv, <out>/images/<split>/<config_id>/<key>_s<seed_id>.png
Run the same command again to resume: finished images are skipped, and the log is tidied
(one row per image, no row without its file) at the start and the end of every run.

Usage
  python m3_generate.py --model clip --split dev_500 --guidance 3 --sampler dpmpp2m --steps 10 \
      --owner Praniti --out "runs/praniti-clip-dev_500-g3"
  python m3_generate.py --model "connectors/bert" --name bert --split eval_2000 --seed-ids 0 1 \
      --owner Mukul --out "runs/mukul-bert-eval_2000" --shard 0 --of 2 --device cuda:0
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

PROTOCOL_SHA = "8b9a21852c0f"
SD_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"


# ------------------------------------------------------------------ the shared protocol

def load_protocol(protocol_dir: str | Path):
    """Import m2_protocol.py from `protocol_dir` and check it is the group's unchanged file."""
    path = Path(protocol_dir) / "m2_protocol.py"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    if sha != PROTOCOL_SHA:
        raise SystemExit(f"{path} has sha256 {sha}, expected {PROTOCOL_SHA}: use the group's unchanged protocol file")
    spec = importlib.util.spec_from_file_location("m2_protocol", path)
    m2 = importlib.util.module_from_spec(spec)
    sys.modules["m2_protocol"] = m2
    spec.loader.exec_module(m2)
    return m2


# ------------------------------------------------------------------ the connector (as trained in M2)

def connector_class():
    import torch
    import torch.nn as nn

    class Connector(nn.Module):
        """77 learned query slots cross-attend to the encoder's token states (stage 1, M2 exp2)."""

        def __init__(s, d_in, d=768, n=77, layers=4, heads=12):
            super().__init__()
            s.proj, s.q = nn.Linear(d_in, d), nn.Parameter(torch.randn(n, d) * 0.02)
            layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
            s.dec, s.out = nn.TransformerDecoder(layer, layers), nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))

        def forward(s, h, mask):
            return s.out(s.dec(s.q.expand(h.size(0), -1, -1), s.proj(h), memory_key_padding_mask=~mask))

    return Connector


class ConnectorText:
    """Caption to the UNet's 77 x 768 states through a trained connector."""

    def __init__(self, tokenizer, encoder, net, mu, sd, device):
        self.tok, self.enc, self.net, self.mu, self.sd, self.device = tokenizer, encoder, net, mu, sd, device

    def states(self, texts: list[str]):
        import torch
        with torch.no_grad():
            b = self.tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
            h = self.enc(input_ids=b.input_ids, attention_mask=b.attention_mask).last_hidden_state.float()
            cuda = str(self.device).startswith("cuda")
            with torch.autocast("cuda", torch.float16, enabled=cuda):
                p = self.net(h, b.attention_mask.bool()).float()
            return (p * self.sd + self.mu).half()


def encoder_kind(name: str) -> str:
    name = name.lower()
    if "t5" in name:
        return "t5"
    if "clip" in name:
        return "clip"
    return "auto"


def load_connector(folder: str | Path, device: str) -> tuple[ConnectorText, dict]:
    """Load a stage-1 connector folder. config.json names the encoder: a Hugging Face id such as
    bert-base-uncased or t5-base, or anything containing "clip" for Stable Diffusion's own CLIP
    text encoder (the CLIP-through-connector control). T5 runs in float32, since it overflows in
    float16 (the T4 has no bfloat16); the others run in float16, as in training."""
    import torch
    from transformers import AutoModel, AutoTokenizer, CLIPTextModel, CLIPTokenizer, T5EncoderModel
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    name, kind = cfg["encoder"], encoder_kind(cfg["encoder"])
    if kind == "clip":
        tok = CLIPTokenizer.from_pretrained(SD_ID, subfolder="tokenizer")
        enc = CLIPTextModel.from_pretrained(SD_ID, subfolder="text_encoder", torch_dtype=torch.float16)
        d_in = enc.config.hidden_size
    elif kind == "t5":
        tok = AutoTokenizer.from_pretrained(name)
        enc = T5EncoderModel.from_pretrained(name, torch_dtype=torch.float32)
        d_in = enc.config.d_model
    else:
        tok = AutoTokenizer.from_pretrained(name)
        enc = AutoModel.from_pretrained(name, torch_dtype=torch.float16)
        d_in = enc.config.hidden_size
    enc = enc.to(device).eval()
    net = connector_class()(d_in, layers=cfg.get("layers", 4), heads=cfg.get("heads", 12))
    net.load_state_dict(torch.load(folder / "connector_best.pt", map_location="cpu"))
    net = net.to(device).eval()
    stats = torch.load(folder / "target_stats.pt", map_location="cpu")
    text = ConnectorText(tok, enc, net, stats["mu"].to(device), stats["sd"].to(device), device)
    return text, cfg


# ------------------------------------------------------------------ settings and generation

class ModelConfig:
    """A protocol GenConfig plus the model's name. The config_id gets the name in front for a
    connector model (bert-ddim-leading-s30-g7.5); the CLIP model keeps M2's ids unchanged."""

    def __init__(self, gen, model: str):
        self.gen, self.model = gen, model

    def __getattr__(self, k):
        return getattr(self.gen, k)

    @property
    def config_id(self) -> str:
        return self.gen.config_id if self.model == "clip" else f"{self.model}-{self.gen.config_id}"


def generate_embeds(m2, pipe, pe, ne, gen, seed: int):
    """m2_protocol.generate with the caption's states given directly: (PIL image, flagged, seconds)."""
    import torch
    m2.configure(pipe, gen)
    lat = m2.start_noise(seed, pipe.unet.config.sample_size).to(pipe.device, pipe.unet.dtype)
    kw = dict(prompt_embeds=pe, negative_prompt_embeds=ne, guidance_scale=gen.guidance, latents=lat)
    ts = m2.custom_timesteps(gen)
    if ts is not None:
        kw["timesteps"] = ts
    else:
        kw["num_inference_steps"] = gen.steps
    cuda = pipe.device.type == "cuda"
    with torch.no_grad():
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = pipe(**kw)
        if cuda:
            torch.cuda.synchronize()
    flags = out.nsfw_content_detected
    return out.images[0], bool(flags[0]) if flags is not None else False, time.perf_counter() - t0


def shard_rows(items, shard: int, of: int):
    """Contiguous block `shard` of `of` (0-based), in split order."""
    if not 0 <= shard < of:
        raise ValueError(f"shard must be in 0..{of - 1}, got {shard}")
    n = len(items)
    lo, hi = shard * n // of, (shard + 1) * n // of
    return items.iloc[lo:hi], (lo, hi)


def tidy_log(m2, root: Path) -> int:
    """Keep one images.csv row per (config_id, split, key, seed_id), the last one, and only rows
    whose file exists. A run stopped between saving a picture and logging it, or the reverse,
    leaves the log consistent after this. Returns the number of rows removed."""
    path = root / "images.csv"
    if not path.exists():
        return 0
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    images_dir = root / "images"
    kept = {}
    for r in rows:
        if (images_dir / r["file"]).exists():
            kept[(r["config_id"], r["split"], r["key"], r["seed_id"])] = r
    keep = list(kept.values())
    if len(keep) != len(rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=m2.IMAGE_COLUMNS, lineterminator="\n", extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
    return len(rows) - len(keep)


def run(args, pipe=None, text=None, m2=None) -> dict:
    """Generate the slice. `pipe`, `text` and `m2` can be passed in (tests); otherwise loaded."""
    m2 = m2 or load_protocol(args.protocol)
    gen = m2.GenConfig(args.sampler, args.schedule, args.steps, args.guidance)
    model = "clip" if args.model == "clip" else args.name
    if model is None:
        raise SystemExit("a connector model needs --name (for example clip-connector, bert or t5)")
    mcfg = ModelConfig(gen, model)
    if pipe is None:
        pipe = m2.load_pipeline(args.device)
    if model != "clip" and text is None:
        text, _ = load_connector(args.model, args.device)
    items = m2.load_split(args.split, root=args.splits_dir)
    if args.first is not None:
        items = items.head(args.first)
    items, (lo, hi) = shard_rows(items, args.shard, args.of)
    root = Path(args.out)
    log = m2.RunLog(root, owner=args.owner, axis=args.axis)
    removed = tidy_log(m2, root)
    if removed:
        print(f"log tidied: {removed} rows without a picture or repeated were removed", flush=True)
    key_col, prompt_col, seed_col = m2.split_columns(items)
    out = log.images_dir / args.split / mcfg.config_id
    out.mkdir(parents=True, exist_ok=True)
    ne = text.states([""]) if model != "clip" else None
    started, times, made = m2._now(), [], 0
    t_start = time.time()
    for i, r in enumerate(items.itertuples(index=False)):
        key, prompt, seed_key = getattr(r, key_col), str(getattr(r, prompt_col)), int(getattr(r, seed_col))
        todo = [sid for sid in args.seed_ids if not (out / f"{key}_s{sid}.png").exists()]
        if todo:
            pe = text.states([prompt]) if model != "clip" else None
            for sid in todo:
                seed = m2.seed_for(seed_key, sid)
                if model == "clip":
                    img, flagged, dt = m2.generate(pipe, prompt, gen, seed)
                else:
                    img, flagged, dt = generate_embeds(m2, pipe, pe, ne, gen, seed)
                path = out / f"{key}_s{sid}.png"
                tmp = path.with_suffix(".tmp.png")
                img.save(tmp)
                tmp.replace(path)
                log.image(mcfg, args.split, key, sid, seed, path.relative_to(log.images_dir).as_posix(), flagged, dt)
                times.append(dt)
                made += 1
        if args.every and (i + 1) % args.every == 0:
            rate = f"{np.mean(times):.2f} s/image" if times else "already done"
            print(f"[{(time.time() - t_start) / 60:5.1f} min] {mcfg.config_id} {args.split} rows {lo}-{hi}: "
                  f"{i + 1}/{len(items)} captions, {rate}", flush=True)
    tidy_log(m2, root)
    notes = f"m3 shared generation; rows {lo} to {hi} of {args.split}; {args.notes}".strip("; ")
    row = log.add_run(mcfg, args.split, len(items), args.seed_ids, started=started,
                      dtype=str(pipe.unet.dtype).replace("torch.", ""), notes=notes)
    print(f"done: {mcfg.config_id} on {args.split} rows {lo}-{hi}: {row['n_images']} images in the log, "
          f"{made} new, {row['n_flagged']} flagged, {row['sec_per_image']} s/image", flush=True)
    return row


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help='"clip", or a connector checkpoint folder')
    ap.add_argument("--name", default=None, help="short model name for a connector: clip-connector, bert, t5")
    ap.add_argument("--split", required=True, choices=["eval_2000", "eval_500", "dev_500", "stress_prompts"])
    ap.add_argument("--seed-ids", type=int, nargs="+", default=[0])
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--sampler", default="ddim", choices=["ddim", "pndm", "dpmpp2m"])
    ap.add_argument("--schedule", default="leading")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--shard", type=int, default=0, help="this machine's block of the split, 0-based")
    ap.add_argument("--of", type=int, default=1, help="number of blocks the split is cut into")
    ap.add_argument("--first", type=int, default=None, help="only the first N captions (checks)")
    ap.add_argument("--owner", required=True)
    ap.add_argument("--axis", default="m3 encoder and guidance")
    ap.add_argument("--out", required=True, help="this run's own folder")
    ap.add_argument("--protocol", required=True, help="folder holding m2_protocol.py (milestone-2/protocol)")
    ap.add_argument("--splits-dir", default=None, help="folder holding the split CSVs (milestone-2/splits)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--notes", default="")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse())
