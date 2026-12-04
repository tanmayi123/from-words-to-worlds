# milestone-3 / exp3: Development grid, guidance curves, final-model rule and qualitative figures

**Author:** Praniti Sunil Kale · IE 7615 Deep Learning for AI · Northeastern University

Part of [From Words to Worlds](../../README.md). Images use the shared protocol in
[`milestone-2/protocol`](../../milestone-2/protocol) (m2-v1) and the captions in
[`milestone-2/splits`](../../milestone-2/splits).

**Result in one line:** at guidance 7.5 on the 470 development captions, no connector replaces CLIP: the paired recall difference against CLIP is −0.57 points [−2.34, +1.32] for the CLIP connector, +0.00 [−1.83, +2.03] for BERT and −1.91 [−3.95, +0.19] for T5, so no recall interval lies above 0 (report: development results and final-model rule).

## What this tests

How the four text encoders (CLIP, and the CLIP, BERT and T5 connectors) respond to the guidance scale on the development split, and whether any connector should replace CLIP under the pre-registered final-model rule: a connector replaces CLIP only if its object recall is higher (paired 95% interval above 0) and its KID × 1000 is no worse by more than 0.5. It also produces the report's qualitative figures: the prompt-vs-image grid, the guidance panel and the failure gallery.

## What I did

- **Development grid (dev_500, seed 0, DPM++ 2M, leading, 10 steps):** 11 of the 12 cells (CLIP at guidance 3 and 12; CLIP connector, BERT and T5 at 3, 7.5 and 12), 500 images each. CLIP at 7.5 is Mukul's run (`mukul-clip-dev_500-g7.5-dpmpp2m10-leading-s0`).

  | Run folder (Drive `runs/`) | Images | Blacked out | GPU | s / image |
  |---|---|---|---|---|
  | `praniti-clip-dev_500-g3-dpmpp2m10-s0` | 500 | 6 | Colab T4 | 1.77 |
  | `praniti-clip-dev_500-g12-dpmpp2m10-s0` | 500 | 6 | Colab T4 | 1.78 |
  | `praniti-clip-connector-dev_500-g3-dpmpp2m10-s0` | 500 | 4 | Colab T4 | 1.75 |
  | `praniti-clip-connector-dev_500-g7.5-dpmpp2m10-s0` | 500 | 1 | Colab T4 | 1.76 |
  | `praniti-clip-connector-dev_500-g12-dpmpp2m10-s0-gpu0/-gpu1` | 250 + 250 | 1 + 0 | Kaggle T4 × 2 | 1.94 / 1.83 |
  | `praniti-bert-dev_500-g3-dpmpp2m10-s0-gpu0/-gpu1` | 250 + 250 | 5 + 2 | Kaggle T4 × 2 | 1.91 / 1.81 |
  | `praniti-bert-dev_500-g7.5-dpmpp2m10-s0-gpu0/-gpu1` | 250 + 250 | 2 + 1 | Kaggle T4 × 2 | 1.91 / 1.81 |
  | `praniti-bert-dev_500-g12-dpmpp2m10-s0-gpu0/-gpu1` | 250 + 250 | 0 + 1 | Kaggle T4 × 2 | 1.95 / 1.83 |
  | `praniti-t5-dev_500-g3-dpmpp2m10-s0-gpu0/-gpu1` | 250 + 250 | 3 + 4 | Kaggle T4 × 2 | 1.91 / 1.81 |
  | `praniti-t5-dev_500-g7.5-dpmpp2m10-s0-gpu0/-gpu1` | 250 + 250 | 2 + 0 | Kaggle T4 × 2 | 1.92 / 1.82 |
  | `praniti-t5-dev_500-g12-dpmpp2m10-s0-gpu0/-gpu1` | 250 + 250 | 1 + 2 | Kaggle T4 × 2 | 1.95 / 1.83 |

- **CLIP-connector test images (eval_2000, seed 1, DDIM, leading, 30 steps, guidance 7.5):** `praniti-clip-connector-eval_2000-g7.5-ddim30-s1-gpu0/-gpu1`, 1,000 + 1,000 images, 3 + 3 blacked out, Kaggle T4 × 2, 5.37 / 5.12 s per image.
- **Blacked-out scan:** every image in my runs was checked. All 47 images flagged by the safety checker are all black, and no image is all black without being flagged (no numeric failures). Lists: `results/blacked_out_praniti_v1.csv`, `results/blacked_out_praniti_v2.csv`.
- **Development scoring:** the 12 cells were scored with the group's unchanged `m2_scoring.py` and `m3_scoring.py` (see [`../exp4`](../exp4)): object recall from both judges (Faster R-CNN and OWL-ViT; present if either finds the object), CLIPScore (CLIP ViT-L/14), and KID × 1000 against the 10,000 real train2017 photos. The 30 captions blacked out in any of the 12 cells are dropped from every cell, leaving 470; this list is identical to the group's `dev-excluded-captions.csv`. Intervals: 95% percentile bootstrap over captions, 2,000 resamples, seed 0. Code: `notebooks/praniti_m3_dev_scoring_v1.ipynb`.
- **Final-model rule at guidance 7.5:** each connector against CLIP on the same 470 captions and starting noise, paired recall and KID differences. Code: the same notebook.
- **Figures:** the development curves (same notebook); the prompt-vs-image grid (the 8 captions in the group's seeded `dev-grid-captions.csv`, guidance 7.5), the guidance panel (grid rows 1–2 across guidance 3, 7.5 and 12) and the failure gallery (6 of the 17 eval_500 captions, seeds 0–2, that meet the rule: CLIP draws a named object, either judge finds it, and all three connectors miss it, both judges miss). Code: `notebooks/praniti_m3_figures_grid_gallery_v2.ipynb`.

## How to run

| File | Runtime | What it does | Time |
|---|---|---|---|
| `notebooks/praniti_m3_generate_colab.ipynb` | Colab T4 | My copy of the shared `m3_generate_v2` notebook: the CLIP g3 / g12 and CLIP-connector g3 / g7.5 development runs | ~15 min per run |
| `notebooks/praniti_m3_generate_kaggle.ipynb` | Kaggle T4 × 2 | The same notebook on Kaggle: CLIP-connector g12 and eval_2000 seed 1, and the BERT and T5 development runs | ~8 min per dev run, ~1.3 h for eval_2000 |
| `notebooks/praniti_m3_blacked_out_scan.ipynb` | Colab (CPU) | Lists every flagged image and scans all images for all-black ones the safety checker did not flag | ~5 min |
| `notebooks/praniti_m3_dev_scoring_v1.ipynb` | Colab T4 | Scores the 12 cells, applies the final-model rule, draws the development curves | ~1 h |
| `notebooks/praniti_m3_figures_grid_gallery_v2.ipynb` | Colab (CPU) | Prompt-vs-image grid, guidance panel v2, failure gallery v2 | ~10 min |

All notebooks read and write the shared Drive folder (`runs/`, `scoring/`) through a Drive shortcut; Kaggle writes to `/kaggle/working`, and the run folders were uploaded to `runs/` afterwards.

## Results

**Development scores at guidance 7.5** (470 captions, seed 0, DPM++ 2M 10 steps):

| Measure | CLIP | CLIP connector | BERT connector | T5 connector |
|---|---|---|---|---|
| Object recall (%) | 92.94 [90.59, 94.99] | 92.37 [90.02, 94.43] | 92.94 [90.81, 94.89] | 91.03 [88.53, 93.35] |
| KID × 1000 | 4.15 [3.42, 5.04] | 4.44 [3.72, 5.30] | 4.69 [3.83, 5.75] | 4.52 [3.80, 5.44] |
| CLIPScore | 26.77 [26.47, 27.07] | 25.98 [25.72, 26.26] | 24.78 [24.48, 25.07] | 24.83 [24.55, 25.12] |

**Final-model rule at guidance 7.5** (connector minus CLIP, paired):

| Connector | Recall difference (points) | KID × 1000 difference | Replaces CLIP? |
|---|---|---|---|
| CLIP connector | −0.57 [−2.34, +1.32] | +0.29 [−0.27, +0.84] | No |
| BERT connector | +0.00 [−1.83, +2.03] | +0.54 [−0.16, +1.32] | No |
| T5 connector | −1.91 [−3.95, +0.19] | +0.36 [−0.34, +1.07] | No |

No recall interval lies above 0, so CLIP stays. The guidance 3 and 12 values for every cell are in `results/dev_curves_scores_praniti_v1.csv` and in `figures/praniti_v1_dev_curves.png`.

**Blacked-out images per development cell** (out of 500):

| Model | g3 | g7.5 | g12 |
|---|---|---|---|
| CLIP | 6 | 5 | 6 |
| CLIP connector | 4 | 1 | 1 |
| BERT connector | 7 | 3 | 1 |
| T5 connector | 7 | 2 | 3 |

**Failure gallery note:** in row 2 (caption 2856, "chair") no chair is visible in the CLIP image; the judges most likely counted a dark frame at the image edge as a chair.

## Files

| File | What it is |
|---|---|
| `README.md` | This file |
| `notebooks/praniti_m3_generate_colab.ipynb` | Colab copy of `m3_generate_v2` used for the four Colab development runs |
| `notebooks/praniti_m3_generate_kaggle.ipynb` | Kaggle copy of `m3_generate_v2` used for the Kaggle runs (dev and eval_2000 seed 1) |
| `notebooks/praniti_m3_blacked_out_scan.ipynb` | Flagged-image list and the all-black-but-not-flagged scan |
| `notebooks/praniti_m3_dev_scoring_v1.ipynb` | Development scoring, final-model rule, development curves |
| `notebooks/praniti_m3_figures_grid_gallery_v2.ipynb` | Prompt-vs-image grid, guidance panel, failure gallery |
| `results/dev_curves_scores_praniti_v1.csv` | Recall, KID × 1000 and CLIPScore with 95% intervals for all 12 development cells |
| `results/dev_final_model_rule_praniti_v1.csv` | Paired recall and KID differences against CLIP at 7.5, and the rule outcome |
| `results/dev_excluded_captions_praniti_v1.csv` | The 30 development captions blacked out in at least one cell (identical to the group's list) |
| `results/dev_blacked_out_per_cell_praniti_v1.csv` | Blacked-out images per development cell |
| `results/failure_gallery_selection_praniti_v1.csv` | The 6 gallery captions: caption index, seed, missed object, caption |
| `results/blacked_out_praniti_v1.csv` | Safety-checker hits in my runs before the last four development runs (29) |
| `results/blacked_out_praniti_v2.csv` | All 47 safety-checker hits in my runs, plus the all-black-but-not-flagged scan (0) |
| `figures/praniti_v1_dev_curves.png` | Development curves: recall, KID × 1000 and CLIPScore against guidance, one line per encoder |
| `figures/praniti_v1_prompt_image_grid.png` | Prompt-vs-image grid: 8 captions, real photo and the four encoders at guidance 7.5 |
| `figures/praniti_v2_grid_guidance_panel.png` | Grid rows 1–2 across guidance 3, 7.5 and 12 |
| `figures/praniti_v2_failure_gallery.png` | Failure gallery: 6 of the 17 test captions that meet the rule |

The per-image scores of the development grid are in [`../exp4/results/dev/`](../exp4/results/dev).

## Data on the Drive

- Images: the `runs/praniti-*` folders and `runs/mukul-clip-dev_500-g7.5-dpmpp2m10-leading-s0-gpu0/-gpu1` in the shared project folder ([Google Drive](https://drive.google.com/drive/folders/1NnJxQi4v_nbQukSa10J_CnXXp9-rKY53))
- Development scores per image and features: `scoring/m3/dev/` in the same folder
