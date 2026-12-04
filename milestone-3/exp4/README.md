# milestone-3 / exp4: Encoder-comparison scoring (FID, KID, IS, CMMD, CLIPScore, recall)

**Author:** Tanmayi Shurpali · IE 7615 Deep Learning for AI · Northeastern University

Part of [From Words to Worlds](../../README.md). Images use the shared protocol in
[`milestone-2/protocol`](../../milestone-2/protocol) (m2-v1) and the captions in
[`milestone-2/splits`](../../milestone-2/splits). The scoring code builds on
[`milestone-2/exp4`](../../milestone-2/exp4) (m2-score-v2.1, unchanged).

**Result in one line:** routing CLIP through the connector costs 2.0 points of object recall
(−2.00, 95% CI [−3.22, −0.84], Holm-adjusted [−3.49, −0.53], DIFFERENT), and behind the same
connector BERT and T5 show no recall difference from CLIP either way (NOT_SHOWN). Base SD is best
on FID, KID and CMMD (FID 22.83 at 3,956 images, against a real floor of 11.52). Report Section II
and Table II.

## What this tests

Which text encoder serves Stable Diffusion 1.5 best: its own CLIP encoder, or CLIP, BERT or T5 each
passed through a trained connector (experiment E1 of the pre-registration). I scored every test image
of the four models: picture quality (FID, KID, CMMD, Inception Score) against 10,000 real photos,
and caption faithfulness (object recall with the two Milestone 2 judges, CLIPScore). I also ran the
five pre-registered checks that 4,000 images per model are enough, the leakage check, and two
sensitivity reruns. This feeds Section II, Table II and Fig. 1 of the report.

## What I did

- **Test images, CLIP through the connector** (`clip-connector-ddim-leading-s30-g7.5`, Colab T4):
  `eval_2000` seed 0, 2,000 images, 5 blacked out, 5.67 s per image
  (`notebooks/donem3_generate_v2.ipynb`); `eval_500` seed 2, 500 images, 0 blacked out, 5.85 s per
  image (`notebooks/eval_500_m3_generate_v2.ipynb`). Both use the shared generation notebook
  (`../exp1/notebooks/m3_generate_v2.ipynb`); the machine check passed (largest pixel difference
  9.26 out of 255).
- **Real-photo reference** (`notebooks/run_m3_real_reference.ipynb`). I drew 10,000 COCO train2017
  photos as the reference and a disjoint 4,000 as the real floor, with a fixed seed (2033). Left out:
  the 3,150 photos of the Milestone 1 LoRA list, the 72,932 photos behind the connectors' training
  captions, and 822 photos with a short side under 256 px. Of 118,287 photos, 43,791 were
  eligible. Each photo is centre-cropped and resized to 512 exactly like the generated images. I kept
  its Inception pool features, Inception logits and CLIP ViT-L/14-336 embedding.
- **Scoring all four models** (`notebooks/run_m3_scoring_models.ipynb`, Colab T4, about 1.5 hours).
  I copied 24,000 images from everyone's runs. Every model is measured on the same 3,956 (caption,
  seed) pairs: `eval_2000` seeds 0 and 1, less the 44 pairs blacked out in any model. Outputs:
  - FID, KID (unbiased, ×1000, with a 95% interval that resamples captions), CMMD and the Inception
    Score (10 splits), each against the 10,000 reference photos;
  - both judges and CLIPScore on `eval_500` under three seeds;
  - E1's four paired comparisons, with one Holm family for recall and two one-sided tests against
    the margins (recall 1 point, KID 0.5, CLIPScore 0.15).
- **Follow-ups** (`notebooks/run_m3_followups.ipynb`, CPU):
  - the list of test captions identical to a connector-training caption, and E1 rerun without them;
  - the real floor at exactly 3,956 photos (fixed draw, seed 0);
  - check 3 (seed halves).
- **Final checks** (`notebooks/run_m3_final_checks.ipynb`, CPU): FID and KID with only each model's
  own black images removed, then the sha256 manifest of `scoring/m3/` and `scoring/real/`, made last
  (`../logs/manifest_sha256.csv`).
- **Code:** `scripts/m3_scoring.py` (m3-score-v2) holds everything new: the reference draw, copying
  the runs, features, KID with a cached reference term, CMMD, IS splits, the Holm and equivalence
  readings, and the sample-size checks. It imports `scripts/m2_scoring.py`, which is copied unchanged
  from `milestone-2/exp4/code/`.

## How to run

The notebooks read and write the shared Drive folder `Deep Learning : Project 2` (added as a
shortcut in My Drive) and take the two scripts from its `scoring/code/`. Run them in this order.

| File | Runtime | What it does | Time |
|---|---|---|---|
| `notebooks/donem3_generate_v2.ipynb` | Colab T4 | clip-connector test images, `eval_2000` seed 0 | 3.2 h |
| `notebooks/eval_500_m3_generate_v2.ipynb` | Colab T4 | clip-connector test images, `eval_500` seed 2 | 50 min |
| `notebooks/run_m3_real_reference.ipynb` | Colab T4 | draws the 10,000 reference and 4,000 floor photos, their features and the floor | 45 min |
| `notebooks/run_m3_scoring_models.ipynb` | Colab T4 | features, judges, quality table, E1 readings, sample-size checks, leakage count | 1.5 h |
| `notebooks/run_m3_followups.ipynb` | Colab CPU | leakage list and rerun, floor at 3,956, seed halves | 5 min |
| `notebooks/run_m3_final_checks.ipynb` | Colab CPU | per-model sensitivity check, manifest | 5 min |

Every notebook saves as it goes, so after a disconnect *Run all* carries on where it stopped.

## Results

**Picture quality**, 3,956 images per model (`eval_2000`, seeds 0 and 1) against 10,000 COCO
train2017 photos. For FID, KID and CMMD lower is better; for IS higher is better. FID and IS
depend on the number of images, so read them only against each other and against the floor at the
same size.

| Model | FID | KID ×1000 | 95% interval | CMMD | IS (10 splits) |
|---|---|---|---|---|---|
| CLIP (base SD) | 22.83 | 4.16 | 3.78, 4.66 | 0.500 | 33.27 ± 1.55 |
| CLIP through the connector | 23.70 | 4.74 | 4.34, 5.27 | 0.559 | 32.37 ± 0.98 |
| BERT through the connector | 23.50 | 4.67 | 4.26, 5.18 | 0.539 | 31.21 ± 1.63 |
| T5 through the connector | 24.62 | 5.02 | 4.63, 5.52 | 0.673 | 31.15 ± 1.54 |
| Real photos (floor, 3,956) | 11.52 | −0.01 | −0.05, 0.04 | 0.002 | 31.64 ± 1.97 |

**E1, object recall**: `eval_500` under three seeds, about 1,700 judged objects per comparison,
difference in points of recall (first minus second), one Holm family.

| Comparison | Difference | 95% interval | Holm-adjusted interval | Reading |
|---|---|---|---|---|
| (a) CLIP through the connector vs CLIP | −2.00 | −3.22, −0.84 | −3.49, −0.53 | DIFFERENT |
| (b) BERT vs CLIP through the connector | −0.71 | −2.09, +0.59 | −2.25, +0.85 | NOT_SHOWN |
| (c) T5 vs CLIP through the connector | +0.18 | −1.09, +1.49 | −1.09, +1.49 | NOT_SHOWN |
| (d) T5 vs BERT | +0.88 | −0.42, +2.29 | −0.76, +2.62 | NOT_SHOWN |

Per model, recall is 94.36 [92.98, 95.64] for CLIP, 92.36 [90.70, 94.01] through the connector,
91.64 [89.94, 93.32] for BERT and 92.53 [90.90, 94.09] for T5.

**Secondary measures**, same comparisons, plain 95% intervals:

| Comparison | KID ×1000 | 95% interval | Reading | CLIPScore | 95% interval | Reading |
|---|---|---|---|---|---|---|
| (a) | +0.59 | 0.33, 0.87 | DIFFERENT | −0.95 | −1.08, −0.80 | DIFFERENT |
| (b) | −0.08 | −0.41, 0.26 | EQUIVALENT | −1.16 | −1.34, −0.98 | DIFFERENT |
| (c) | +0.28 | −0.04, 0.57 | NOT_SHOWN | −1.06 | −1.24, −0.89 | DIFFERENT |
| (d) | +0.36 | 0.04, 0.64 | DIFFERENT | +0.10 | −0.05, 0.24 | NOT_SHOWN |

**Are 4,000 images enough?** These are the five pre-registered checks.

| Check | Result |
|---|---|
| 1. More images than Inception's 2,048 dimensions | yes, 3,956 |
| 2. Base SD's FID by number of images | 50.10 at 1,000; 31.97 at 2,000; 22.93 at 4,000; 18.22 at 9,960; 15.13 extrapolated to unlimited (FID∞, fitted on 5,000 to 10,000) |
| 3. Seed-0 and seed-1 halves rank the models alike | no: BERT and CLIP through the connector swap (seed 0: 31.85 and 31.74; seed 1: 31.23 and 31.80); CLIP is best and T5 worst in both |
| 4. 2,000 and 3,956 images rank the models alike | no: the same pair swaps (BERT 31.87 and CLIP through the connector 31.85 at 2,000; 23.50 and 23.70 at 3,956) |
| 5. KID and CMMD rank the models as FID does | yes, both |

Checks 3 and 4 fail only on the BERT and clip-connector pair, which the paired KID reads as
EQUIVALENT, so that pair is reported as a tie.

**Leakage and sensitivity.**

- **Leakage:** 105 of the 2,000 `eval_2000` captions, 27 of them in `eval_500`, are word for word a
  caption of a connector-training photo. These are short, common COCO captions on different photos.
  Without them, every E1 reading is unchanged; recall (a) becomes −2.11 [−3.32, −0.87], DIFFERENT
  (`results/e1_leak_comparison.csv`).
- **Own black images only:** when each model keeps all its own unflagged images (3,983 to 3,989),
  the FID and KID rankings are unchanged; the largest change is 0.07 in FID and 0.01 in KID
  (`results/quality_per_model_own_flags.csv`).

## Files

| File | What it is |
|---|---|
| `README.md` | this file |
| `scripts/m3_scoring.py` | M3 scoring code (m3-score-v2): reference draw, run copying, features, KID, CMMD, IS, Holm and equivalence readings, sample-size checks |
| `scripts/m2_scoring.py` | the Milestone 2 scorer (m2-score-v2.1), unchanged; `m3_scoring.py` imports it |
| `notebooks/donem3_generate_v2.ipynb` | clip-connector test images, `eval_2000` seed 0, with outputs |
| `notebooks/eval_500_m3_generate_v2.ipynb` | clip-connector test images, `eval_500` seed 2, with outputs |
| `notebooks/run_m3_real_reference.ipynb` | the reference and floor draw, features and floor, with outputs |
| `notebooks/run_m3_scoring_models.ipynb` | the scoring of all four models, with outputs |
| `notebooks/run_m3_followups.ipynb` | leakage list and rerun, floor at 3,956, seed halves, with outputs |
| `notebooks/run_m3_final_checks.ipynb` | per-model sensitivity check and manifest, with outputs |
| `results/quality_eval2000_s0-1.csv` | FID, KID with interval, CMMD and IS per model, with the 4,000-photo floor |
| `results/quality_eval2000_s0-1_floor3956.csv` | the same table with the floor at 3,956 photos (the one the report uses) |
| `results/quality_per_model_own_flags.csv` | FID and KID with only each model's own black images removed, beside the shared values |
| `results/e1_readings.csv` | E1: every comparison and measure, with point, 95%, Holm-level and 90% intervals, p-values and reading |
| `results/e1_readings_no_leak.csv` | the same without the 105 leaked captions |
| `results/e1_leak_comparison.csv` | the two side by side, with whether each reading changed |
| `results/e1_per_model.csv` | each model's recall (with interval), CLIPScore, images and blacked-out count on the E1 set |
| `results/leakage.json` | leakage counts |
| `results/leakage_captions.csv` | the 105 captions, `in_eval_500` marked, with the training photo ids |
| `results/sample_size_checks.json` | the five checks' numbers |
| `results/judged/images/*.csv` | per image, E1 set (4 files, one per model): blacked out or not, CLIPScore |
| `results/judged/objects/*.csv` | per labelled object, E1 set (4 files): each judge's score and the verdict |
| `results/dev/images/*.csv` | per image, development grid (12 files, one per model and guidance) |
| `results/dev/objects/*.csv` | per labelled object, development grid (12 files) |
| `results/real/draw_info.json` | counts for the draw: photos, exclusions per list, seed |
| `results/real/ref_10000_train2017.csv` | the 10,000 reference photo ids |
| `results/real/floor_4000_train2017.csv` | the 4,000 floor photo ids |
| `results/real/real_floor_scores.json` | the floor at 4,000 photos |
| `results/real/real_floor_3956_scores.json` | the floor at 3,956 photos, with the photo ids drawn |
| `../logs/manifest_sha256.csv` | size and sha256 of the 108 files in `scoring/m3/` and `scoring/real/` |

## Data on the Drive

All in the shared folder `Deep Learning : Project 2` ([link](https://drive.google.com/drive/folders/1NnJxQi4v_nbQukSa10J_CnXXp9-rKY53?usp=sharing)):

- Images: `runs/tanmayi-clip-connector-eval_2000-g7.5-ddim30-s0` and
  `runs/tanmayi-clip-connector-eval_500-g7.5-ddim30-s2`
- Features of the generated images (Inception pool, logits, CLIP-336): `scoring/m3/gen/` (`.npz`)
- Features of the reference and floor photos: `scoring/real/real_ref_10000.npz`,
  `scoring/real/real_floor_4000.npz`
- Exclusion lists used for the draw: `scoring/exclusions/`

The files in `results/` and the manifest are enough to check every number above without the Drive.
