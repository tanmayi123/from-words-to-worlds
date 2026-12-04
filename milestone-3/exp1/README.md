# milestone-3 / exp1: Possible futures, stress prompts, VQAScore and our own objects

**Author:** Santhoshkumar Chandrasekar · IE 7615 Deep Learning for AI · Northeastern University

Part of [From Words to Worlds](../../README.md). Images use the shared protocol in [`milestone-2/protocol`](../../milestone-2/protocol) (m2-v1) and the captions in [`milestone-2/splits`](../../milestone-2/splits). Continues [`milestone-2/exp1`](../../milestone-2/exp1), whose package, word-timing runs and early-warning recordings this folder builds on.

**Result in one line:** a missing object is lost gradually, not at once: it comes back in 0.49 [0.44, 0.55] of repaints from the starting noise and in 0.23 [0.18, 0.27] of futures that keep the first 12 of 30 steps, and rewinding to step 8 fixes the painting while keeping the picture in 13.3% [10.2, 17.0] of futures against 0.1% [0.0, 0.3] for repainting (report, Sections VI and VII).

## What this tests

1. **The shared generation script** that all four of us painted the Milestone 3 images with (report, Section I).
2. **When is a missing object lost for good, and is rewinding better than repainting?** Possible futures (E2), pre-registered in [`../m3_preregistration.md`](../m3_preregistration.md), section 3 (report, Sections VI and VII).
3. **Do the stress prompts still fail under the protocol, and do the connectors fail them more?** Not pre-registered; asked for by the Milestone 2 feedback (report, Section V).
4. **A second judge.** VQAScore (CLIP-FlanT5-XL), used for evaluation only, on the futures, the checking replay and the encoder comparison (report, Sections I, III, VI, VII and IX).
5. **Can the model learn our own objects?** Four objects from our first course project taught with LoRA (E5), pre-registered in section 5 and judged by that project's classifier (report, Section VIII).

## What I did

- **Shared script.** [`scripts/m3_generate.py`](scripts/m3_generate.py) (12 CPU tests) paints one slice of one model's images for any of the four text inputs and refuses to run under any other protocol file. [`notebooks/m3_generate_v2.ipynb`](notebooks/m3_generate_v2.ipynb) runs it on Colab or Kaggle; its third cell is the script, byte for byte. On this laptop it repainted the 10 Milestone 2 check pictures exactly (largest pixel difference 0).
- **My runs for the encoder comparison** (all DDIM, 30 steps, leading spacing, guidance 7.5, RTX 5070 laptop GPU):
  - CLIP, `eval_2000`, seed_ids 3 and 4 for the 1,149 captions Milestone 2 had not painted under them: 2,298 images, 10 blacked out, 3.21 s per image. With Milestone 2's run this gives 10,000 CLIP images under seed_ids 0 to 4 (40 blacked out) for the FID sample-size study ([`Results/m3_runs/`](Results/m3_runs)).
  - BERT through the connector, `eval_2000` seed_id 1 (2,000 images, 8 blacked out) and `eval_500` seed_id 2 (500, 2 blacked out), 3.39 s per image.
  - CLIP `eval_500` seed_id 2: Milestone 2's `eval_2000` seed_id 2 pictures of the same 500 captions, relabelled, not repainted.
  - [`scripts/m3_pack.py`](scripts/m3_pack.py) packed these four runs into the shared Drive folder `runs/`; every run is in [`../logs/`](../logs).
- **Possible futures (E2).** 184 failing paintings (190 missing objects) and 100 controls from the Milestone 2 one-time test, each first repainted pixel for pixel (284 of 284). From the starting noise and after 4, 8 and 12 steps, six futures each with fresh noise (DDIM at eta 1, noise drawn on the CPU from a fixed seed): 6,816 futures, 21 blacked out, 2.5 s each. Each judged by the Milestone 2 rule, and LPIPS (AlexNet) under 0.40 counts as keeping the picture. Code: [`scripts/m3_futures.py`](scripts/m3_futures.py).
- **Stress prompts.** The 200 Milestone 2 stress prompts (five families of 40) at the anchor under seed_ids 0, 1 and 2, for all four text inputs: 2,400 pictures, 8 blacked out, scored by the Milestone 2 rules unchanged. Code: [`scripts/m3_stress.py`](scripts/m3_stress.py).
- **VQAScore.** Each object as "Is there a {class} in the image?" (present at 0.5 or more) on every original and future of E2 (13,100 rows) and every E3 painting (3,399), and each `eval_500` picture against its full caption for the four text inputs (5,993 pictures). Code: [`scripts/m3_vqa.py`](scripts/m3_vqa.py), [`scripts/m3_vqa_e1.py`](scripts/m3_vqa_e1.py); E2 read under both judges by [`scripts/m3_futures_vqa.py`](scripts/m3_futures_vqa.py).
- **Our own objects (E5).** One LoRA per object (rank 8, 800 steps, learning rate 1e-4) on its 66 or 67 training photos, with diffusers' DreamBooth LoRA example from v0.42.1, unchanged ([`third_party/`](third_party/diffusers_v0.42.1)). Five prompts under ten seeds with and without the LoRA: 400 pictures, 11 blacked out, 189 pairs used. The judge is Project 1's ConvNeXt-Tiny, rebuilt exactly (largest difference 0.0 against its saved test probabilities). Code: [`scripts/m3_p1_lora.py`](scripts/m3_p1_lora.py).
- **All-black check.** Every picture on this laptop was opened: 160 of 40,225 flagged, the same 160 all black, no mismatch ([`Results/m3_checks/`](Results/m3_checks)).

Dated notes on every run, development and test values side by side, are in [`docs/research_log.md`](docs/research_log.md).

## How to run

On a GPU with the packages in `requirements.txt` (we used an RTX 5070 Laptop, PyTorch 2.11, diffusers 0.42.1), from this folder, after `pip install -e .`. The scripts read and write `Results/` and `data/` here; `m3_futures.py` also imports `m2_detector.py` and `m2_timing.py`, and `m3_p1_lora.py` imports `m2_scoring.py`, so copy those three in from [`milestone-2/exp1/scripts`](../../milestone-2/exp1/scripts) and [`milestone-2/exp4/code`](../../milestone-2/exp4/code) first. VQAScore runs in a separate environment with `t2v_metrics` 3.0.

| File | Runtime | What it does | Time |
|---|---|---|---|
| `pytest` | laptop CPU | 50 tests: the shared script, futures, stress, E5 helpers and rewind | a few minutes |
| `notebooks/m3_generate_v2.ipynb` | Colab T4, Kaggle T4 x2 or laptop | machine check, then one slice of one model's images | 3 to 6 s per image |
| `scripts/m3_futures.py select \| paint \| judge \| score \| analyze` | laptop | E2: the futures and H1 to H4 | 5 h paint, 20 min judge and score |
| `scripts/m3_stress.py generate \| score \| analyze` | laptop | stress prompts for one model at a time, then the comparison | 35 min per model |
| `scripts/m3_vqa.py check \| e2 \| e3 \| shares` | laptop, `vqa` environment | VQAScore on objects | 66 min |
| `scripts/m3_vqa_e1.py score \| compare` | laptop, `vqa` environment | VQAScore on whole captions for E1 | 50 min |
| `scripts/m3_futures_vqa.py` | laptop CPU | E2 readings under both judges | 1 min |
| `scripts/m3_p1_lora.py prepare \| classifier-check \| train \| generate \| evaluate` | laptop | E5: four LoRAs, 400 pictures, the classifier's verdicts | 40 min train, 50 min paint |
| `scripts/m3_pack.py` | laptop | packs the four test runs for the shared Drive | minutes |

## Results

| Measure | Value | 95% interval |
|---|---|---|
| E2 H1: q of missing objects, from the starting noise | 0.49 | [0.44, 0.55] |
| E2 H1: q after 12 steps | 0.23 | [0.18, 0.27] |
| E2 H1: drop q(0) − q(12) (SUPPORTED) | 0.268 | [0.217, 0.319] |
| E2 H2: D around the commit step, against shuffled commit steps (NOT SUPPORTED) | 0.159, placebo 0.152 | [0.111, 0.208]; p = 0.23, 0.45 after Holm |
| E2 H3a: fix and keep after 8 steps, against the starting noise | 13.3% against 0.1% | [10.2, 17.0] against [0.0, 0.3] |
| E2 H3b: fix rate after 8 steps over the rate from the starting noise, bar 0.6 (M2 judges; NOT SUPPORTED) | 0.62 | [0.54, 0.70], p = 0.325 |
| E2 H3b under VQAScore | 0.68 | [0.61, 0.75], p = 0.007 |
| E2 H4: q of found objects in the controls after 12 steps | 0.987 | [0.975, 0.996] |
| E2: failing paintings rescued by one of six futures after 12 steps (M2 judges / VQAScore) | 44.6% / 53.8% | |
| Stress, several objects: BERT and T5 against CLIP, pass rate | −12.9 and −10.8 points | [−19.6, −6.2] and [−18.3, −4.2] |
| Stress, colour binding: CLIP against each connector | 7 of 120 against about 1 of 120 | −5.0 points [−10.0, −0.8] |
| E1 VQAScore: CLIP through the connector against CLIP | −0.038 | [−0.050, −0.026] |
| E1 VQAScore: BERT and T5 against CLIP through the connector | −0.050 and −0.031 | [−0.064, −0.036] and [−0.044, −0.019] |
| E5 P1: classifier recognises the object, LoRA against plain name (189 pairs) | 95.2% against 33.9%, +61.4 points | [46.7, 74.1] resampling prompts as registered |
| E5 P2: cup kept next to the object, LoRA against control (38 pairs) | 57.9% against 34.2% | reaches 0 when resampled by seed |

Intervals are 2,000 bootstrap resamples of captions (prompts for the stress set and E5), seed 0.

## Files

| File | What it is |
|---|---|
| `README.md`, `.gitignore` | this page; keeps `data/` and caches out of git |
| `pyproject.toml`, `requirements.txt` | the `w2w` package and the exact versions used |
| `src/w2w/` | the package from Milestone 2 (data, encoding, attention recorder, `Painter` with rewind, steering, live viewer, the protocol); `rewind.py` adds CPU noise for futures, so a future comes out the same on any machine |
| `scripts/m3_generate.py` | the shared generation script (all four text inputs, shards, resume, one log row per picture) |
| `scripts/m3_futures.py` | E2: select, paint, judge, score, analyze |
| `scripts/m3_futures_vqa.py` | E2 readings under the M2 rule and under VQAScore |
| `scripts/m3_stress.py` | stress prompts under the protocol: generate, score, analyze |
| `scripts/m3_vqa.py` | VQAScore on objects for E2 and E3 |
| `scripts/m3_vqa_e1.py` | VQAScore on whole captions for E1, and the paired comparisons |
| `scripts/m3_p1_lora.py` | E5: prepare, classifier check, train, generate, evaluate |
| `scripts/m3_pack.py` | packs this laptop's test images into the shared Drive layout |
| `notebooks/m3_generate_v2.ipynb` | the group's Colab and Kaggle notebook for `m3_generate.py` |
| `tests/test_m3_generate.py`, `test_m3_futures.py`, `test_m3_stress.py`, `test_m3_p1_lora.py`, `test_rewind.py` | 12, 12, 14, 4 and 8 tests |
| `third_party/diffusers_v0.42.1/train_dreambooth_lora.py` | the LoRA training script, unchanged, with its Apache 2.0 header |
| `docs/research_log.md` | dated research log, Milestones 1 to 3 |
| `Results/m3_runs/runs.csv`, `images.csv` | log of the 2,298 CLIP images that filled seed_ids 3 and 4 |
| `Results/m3_futures/selection.csv` | the 184 failing and 100 control paintings |
| `Results/m3_futures/originals.csv` | each repainted original and whether it equals the stored picture |
| `Results/m3_futures/futures.csv` | one row per future: rewind point, number, noise seed, flag, seconds |
| `Results/m3_futures/judges.csv` | the three detectors' scores per future and object, and present by the M2 rule |
| `Results/m3_futures/scores.csv` | LPIPS from every future to its original, and kept |
| `Results/m3_futures/curves.csv` | q, fix, fix and keep, kept by rewind point; q aligned on the commit step with the placebo band |
| `Results/m3_futures/summary.json` | counts, H1 to H4 with intervals, p-values, Holm and readings, settings, script sha256 |
| `Results/m3_stress/per_image.csv`, `per_object.csv` | every stress picture's verdict, and every named object's detector scores |
| `Results/m3_stress/by_family.csv`, `summary.json` | pass rates per model and family with intervals, the Milestone 2 baseline and the paired differences from CLIP |
| `Results/m3_vqa/e2_vqa.csv`, `e3_vqa.csv` | VQAScore per object on every E2 original and future, and every E3 painting |
| `Results/m3_vqa/e2_readings.json` | E2's H1, H3 and H4 and the six-future rescue rate under both judges |
| `Results/m3_vqa/check.json`, `shares.json` | the 20-object sanity check and timing; share present by VQAScore beside the M2 rule |
| `Results/m3_vqa/e1_vqa_clip.csv`, `e1_vqa_clip-connector.csv`, `e1_vqa_bert.csv`, `e1_vqa_t5.csv` | VQAScore per `eval_500` picture and model |
| `Results/m3_vqa/e1_readings_vqascore.csv`, `e1_vqa_summary.json`, `e1_vqa_timing.json` | the four paired comparisons in the group's readings format, means, counts and timing |
| `Results/m3_p1_lora/photo_counts.csv`, `photos.csv` | each object's training, validation and test photos (file names only) |
| `Results/m3_p1_lora/classifier_check.json` | the rebuilt classifier against its saved probabilities, and its accuracy on real photos |
| `Results/m3_p1_lora/training.csv`, `unload_check.json` | minutes, memory and weights sha256 per LoRA; the plain model repaints a control exactly after each unload |
| `Results/m3_p1_lora/generated.csv`, `per_image.csv`, `summary.json` | the 400 pictures, the classifier's verdicts and cup scores, and P1, P2, FID and KID |
| `Results/m3_checks/black_scan_santhosh_v1.csv`, `blacked_out_santhosh_v1.csv`, `scan_totals_santhosh.csv` | the all-black scan: every flagged or black picture, the group-format list, totals per run |
| `figures/q_by_rewind_point.png`, `q_aligned_on_commit_step.png` | E2: q by rewind point, and q aligned on the commit step with the placebo band |
| `figures/by_family.png` | stress prompts: correct, drawn but wrong and not drawn, per family and model |
| `figures/OBJ012_grid.png`, `OBJ037_grid.png`, `OBJ041_grid.png`, `OBJ046_grid.png` | E5 per object: a control row, a LoRA row and five training photos |

## Data on the Drive

- My four test runs: `runs/santhosh-clip-eval_2000-g7.5-ddim30-s0-1-2-3-4`, `santhosh-clip-eval_500-g7.5-ddim30-s2`, `santhosh-bert-eval_2000-g7.5-ddim30-s1`, `santhosh-bert-eval_500-g7.5-ddim30-s2` ([runs/](https://drive.google.com/drive/folders/1YviiyREyWsHLyvNxfVtfbM0_j2yKpc2d)).
- The futures (2.9 GB), the stress pictures, the 400 E5 pictures and the LoRA weights are on my laptop, not in the repo or on the Drive; ask and I will share them. The own-object photos stay private.
