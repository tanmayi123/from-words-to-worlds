# milestone-3 / exp2: Three text-encoder connectors, the BERT and T5 test images, and sampler schedules under three seeds

**Author:** Mukul Sridar Haladhi · IE 7615 Deep Learning for AI · Northeastern University

Milestone 3 compares four ways of conditioning Stable Diffusion 1.5 on a caption: its own CLIP text encoder, and CLIP, BERT and T5 each passed through a trained connector. This folder builds the three connectors, paints the BERT and T5 test images the comparison is scored on, and answers two pieces of the Milestone 2 feedback. It asks four questions:

1. **Can BERT and T5 be mapped onto the states Stable Diffusion reads, and what does the connector itself cost?** Three connectors trained with one recipe; CLIP through the same connector is the control.
2. **Test images for the encoder comparison.** BERT on eval_2000 seed 0, and every T5 test image: eval_2000 seeds 0 and 1, eval_500 seed 2.
3. **Do the four DPM-Solver++ timestep schedules still differ under three seeds?** Milestone 2 compared them on one seed; its feedback asked for more.
4. **Do the 20 hand-written Milestone 2 prompts hold up under the shared protocol?** They predated it; the feedback asked for a rerun with three seeds.

| Milestone 3 requirement | Here |
|---|---|
| Sensitivity to the embedding choice | three connectors (BERT, T5, and CLIP as the control) trained identically (`connectors/`); scored in exp4 and report Sections I and III |
| Test images for the model comparison | BERT eval_2000 seed 0 and all T5 test images: 6,500 images, all logged |
| Fine-tuned models scored on images they never saw | every photo used to train or select the connectors (72,932) and the M1 LoRA's 3,150 training photos are kept out of the FID reference |
| Milestone 2 feedback: single-seed schedule results | leading, trailing, Karras and AYS under seeds 0 to 2 on the same 500 captions (report Section IV) |
| Milestone 2 feedback: hand-written prompts predate the protocol | the 20 prompts rerun under the protocol, seeds 0 to 2 |

## Results

### 1. The connectors

A connector is a small transformer (77 learned query slots, 4 decoder layers, 12 heads) that reads an encoder's token states and writes the 77×768 states the UNet expects. All three were trained with one recipe: 100,000 COCO train2017 captions (text only), 8,000 steps, batch 128, learning rate 3e-4 with a cosine schedule, seed 0, and the best checkpoint by loss on 2,000 held-out captions. For a connector model the empty prompt of classifier-free guidance also goes through the connector, so the UNet never sees CLIP's own text states.

| Encoder | Held-out loss | Held-out cosine to CLIP's states | Training time (Kaggle T4) |
|---|---|---|---|
| BERT (bert-base-uncased) | 0.2418 | 0.904 | 56 min |
| T5 (t5-base) | 0.2211 | 0.913 | 75 min |
| CLIP through the connector (control) | 0.0786 | 0.970 | 52 min |

T5 fits CLIP's states more closely than BERT, but a closer fit did not give better pictures: in the encoder comparison (exp4) T5 is last on FID (24.62 against 23.50 for BERT), and behind the same connector no recall difference is shown between BERT, T5 and CLIP through the connector. The connector itself costs CLIP 2.0 points of recall [0.5, 3.5]. Training curves: `figures/connector_training_curves.png`.

### 2. Test images

All on the shared protocol (m2-v1): DDIM, 30 steps, guidance 7.5.

| Run | Images | Blacked out | GPU | Seconds per image |
|---|---|---|---|---|
| BERT, eval_2000, seed 0 | 2,000 | 9 | Colab T4 | 4.79 |
| T5, eval_2000, seeds 0 and 1 | 4,000 | 11 | Kaggle T4 x2 | 4.98 to 4.99 |
| T5, eval_500, seed 2 | 500 | 1 | Kaggle T4 x2 | 4.98 to 5.03 |

BERT seeds 1 and 2 and the other models' images were painted by the rest of the group (exp1, exp3, exp4).

### 3. Sampler schedules under three seeds (not pre-registered)

DPM-Solver++, 10 steps, guidance 7.5, Stable Diffusion 1.5 with CLIP, the 500 development captions under seed ids 0, 1 and 2. The Milestone 2 pictures had been lost with the M2 Kaggle session, so seed 0 and leading seeds 1 and 2 on captions 0 to 199 were painted again (2,400 images); the remaining seed 1 and 2 runs are new (3,600 images). A caption and seed pair that is blacked out in any schedule is dropped from all four (34 pairs), so every schedule is scored on the same 1,466 images and 1,634 objects.

| Schedule | Recall (95% interval) | KID×1000 (95% interval) |
|---|---|---|
| leading (the protocol's) | 93.8% [92.1, 95.5] | 4.91 [4.49, 5.87] |
| trailing | 93.4% [91.6, 95.1] | 6.87 [6.28, 8.05] |
| Karras | 93.0% [91.3, 94.7] | 5.01 [4.38, 6.22] |
| AYS | 94.1% [92.4, 95.6] | 5.63 [4.99, 6.85] |

Trailing spacing has clearly higher KID; the other three overlap, and recall overlaps for all four. Leading spacing, which the protocol uses, stays. FID is in `results/schedules_3seed_mukul.csv` but rests on 1,466 images and is not comparable with the E1 FIDs.

**Reproduction check.** Scored with the Milestone 2 report's own function and rule, the regenerated seed-0 images give exactly the Milestone 2 numbers, to three decimals, for all four schedules:

| Schedule | Blacked out | Recall | CLIPScore | KID×1000 | FID |
|---|---|---|---|---|---|
| leading | 5 | 0.933 | 26.870 | 4.483 | 87.346 |
| trailing | 3 | 0.930 | 26.754 | 6.403 | 87.409 |
| Karras | 4 | 0.931 | 26.687 | 4.730 | 84.460 |
| AYS | 1 | 0.932 | 26.625 | 5.782 | 86.058 |

Milestone 2 report and this rerun agree on every cell (`results/schedules_seed0_vs_m2_mukul.csv`). The leading seed-0 run is also the CLIP development point at guidance 7.5 that the final-model rule compares every connector against.

### 4. The 20 hand-written Milestone 2 prompts

Rerun with Stable Diffusion 1.5 and CLIP under the protocol (DDIM 30 steps, guidance 7.5, the protocol's seed rule with the prompt's row as its key), seeds 0 to 2: 60 images. Their split is named `m2_prompts_mukul`, so the scorer keeps them apart from the 200 stress prompts. The prompt list is `results/m2_prompts_mukul.csv`.

### 5. Checks

- **Blacked-out images.** Every one of my 12,560 images was scanned: 64 were blacked out by the safety checker (`results/blacked_out_mukul_v1.csv`), and 0 are all black without being flagged, so none is a numeric failure.
- **Manifest.** sha256 of all 12,560 images (`results/manifest_sha256_images_mukul.csv`).
- **Kept out of the FID reference.** The 72,932 COCO photos behind the connectors' training and held-out captions, and the 3,150 photos the M1 LoRA drew (3,000 trained on and 150 spares, seed 42), recreated exactly from the M1 notebook: 97,799 eligible photos, as M1 printed.

![connector training](figures/connector_training_curves.png)
![schedules](figures/schedules_3seed.png)

## Folder contents

```
milestone-3/exp2/
├── README.md
├── connectors/
│   ├── m3_train_connectors.ipynb        ← trains all three connectors with one recipe, checks they load as m3_generate.py loads them
│   ├── bert/                            ← config.json, target_stats.pt, training_log.csv
│   ├── t5/                              ← config.json, target_stats.pt, training_log.csv
│   └── clip-connector/                  ← config.json, target_stats.pt, training_log.csv
├── notebooks/
│   ├── m3_t5_test_images.ipynb          ← T5 eval_2000 seeds 0-1 and eval_500 seed 2 (with outputs)
│   ├── m3_m2_prompts_rerun.ipynb        ← the 20 M2 prompts, seeds 0-2
│   ├── m3_schedules_seeds1-2.ipynb      ← schedule reruns, seeds 1 and 2
│   ├── m3_schedules_seed0_regen.ipynb   ← the regenerated M2 schedule images
│   ├── m3_schedule_scoring.ipynb        ← scores the four schedules, writes the schedule tables (with outputs)
│   ├── m3_checks_black_scan_manifest.ipynb  ← split-name fix, black scan, sha256 manifest
│   └── m3_m1_lora_exclusion_list.ipynb  ← the M1 LoRA's training photos
├── scripts/
│   └── make_figures.py                  ← the two figures, from the training logs and the schedule table
├── results/
│   ├── schedules_3seed_mukul.csv        ← recall, CLIPScore, KID and FID per schedule, seeds 0-2, with intervals
│   ├── schedules_excluded_pairs_mukul.csv  ← the 34 pairs dropped from all four schedules
│   ├── schedules_seed0_vs_m2_mukul.csv  ← seed 0 next to the Milestone 2 report
│   ├── manifest_sha256_images_mukul.csv ← sha256 of all 12,560 images
│   ├── blacked_out_mukul_v1.csv         ← the 64 safety-checker hits
│   └── m2_prompts_mukul.csv             ← the 20 hand-written prompts
└── figures/
    ├── connector_training_curves.png
    └── schedules_3seed.png
```

Not in the repo (too large; on the shared Drive): the generated images, and the three `connector_best.pt` checkpoints (156 MB each).

## How to run

Each notebook installs what it needs and clones this repository for the protocol and the splits.

1. `connectors/m3_train_connectors.ipynb` on Kaggle (GPU T4 x2, internet on): trains BERT and T5 together, then the CLIP control.
2. `notebooks/m3_t5_test_images.ipynb` on Kaggle T4 x2, with the T5 connector attached as a dataset. The BERT seed-0 run used the group notebook `exp1/notebooks/m3_generate_v2.ipynb` with `MODEL="bert"`, `SPLIT="eval_2000"`, `SEED_IDS=[0]`.
3. `notebooks/m3_schedules_seed0_regen.ipynb` and `notebooks/m3_schedules_seeds1-2.ipynb` on Kaggle T4 x2, then copy their `runs/` folders to the shared Drive.
4. `notebooks/m3_m2_prompts_rerun.ipynb` on Kaggle T4 x2.
5. `notebooks/m3_checks_black_scan_manifest.ipynb` on Colab (CPU is enough), with the shared Drive mounted.
6. `notebooks/m3_schedule_scoring.ipynb` on a Colab T4, with the shared Drive mounted.
7. `python scripts/make_figures.py` from this folder.

`m3_t5_test_images.ipynb` and `m3_schedule_scoring.ipynb` are saved with their outputs; the other notebooks are clean copies of the cells that were run, and their outputs are the runs' `images.csv` and `runs.csv` and the files in `results/`.
