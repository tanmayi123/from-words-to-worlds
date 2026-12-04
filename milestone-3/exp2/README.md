# milestone-3 / exp2: text-encoder connectors, BERT and T5 test images, sampler schedules

**Author:** Mukul Sridar Haladhi · IE 7615 Deep Learning for AI · Northeastern University

Part of [From Words to Worlds](../../README.md). Images use the shared protocol in
[`milestone-2/protocol`](../../milestone-2/protocol) (m2-v1) and the captions in
[`milestone-2/splits`](../../milestone-2/splits).

**Result in one line:** the three connectors reach a held-out cosine to CLIP's states of 0.904 (BERT), 0.913 (T5) and 0.970 (CLIP through the connector) (report Section I); among the four DPM-Solver++ schedules, under three seeds, only trailing spacing is clearly worse on KID×1000, 6.87 [6.28, 8.05] against 4.91 [4.49, 5.87] for leading spacing, and the seed-0 rerun matches the Milestone 2 report to three decimals (report Section IV).

## What this tests

1. **Connectors** (report Sections I and III): can BERT and T5 be mapped onto the 77×768 states Stable Diffusion 1.5 reads, and what does the connector itself cost? CLIP through the same connector is the control.
2. **Sampler schedules** (report Section IV): Milestone 2 compared four timestep schedules on one seed; the M2 feedback asked for more seeds. This reruns them under seeds 0 to 2 on the same 500 development captions.
3. **The 20 hand-written M2 prompts** (M2 feedback, point 1): rerun under the protocol with three seeds.

## What I did

- **Connectors**: three connectors (77 learned queries, 4 decoder layers, 12 heads) trained with one recipe: 100,000 COCO train2017 captions (text only), 8,000 steps, batch 128, lr 3e-4, cosine schedule, seed 0, best checkpoint by held-out loss on 2,000 held-out captions. Kaggle T4 x2, 52 to 75 minutes each. Every photo used for training or selection (72,932) is excluded from the FID reference; the list is `scoring/exclusions/connector_training_images.csv` on the Drive. Code: `connectors/m3_train_connectors.ipynb`. The first session trained all three; it expired before the files were saved, so T5 and the CLIP control were trained again with the same seed and gave the same held-out numbers.
- **BERT test images**: eval_2000, seed 0, DDIM 30 steps, guidance 7.5: 2,000 images, 9 blacked out, Colab T4, 4.79 s/image. Run with the group notebook [`exp1/notebooks/m3_generate_v2.ipynb`](../exp1/notebooks/m3_generate_v2.ipynb) (`OWNER="Mukul"`, `MODEL="bert"`, `SPLIT="eval_2000"`, `SEED_IDS=[0]`).
- **T5 test images**: eval_2000 seeds 0 and 1 (4,000 images, 11 blacked out) and eval_500 seed 2 (500 images, 1 blacked out), DDIM 30 steps, guidance 7.5, Kaggle T4 x2, about 5.0 s/image. Code: `notebooks/m3_t5_test_images.ipynb`.
- **20 M2 prompts**: SD 1.5 with CLIP, DDIM 30 steps, guidance 7.5, seeds 0 to 2, the protocol's seed rule (seed key = row number): 60 images. Split name `m2_prompts_mukul`, so the scorer keeps them apart from the 200 stress prompts. Code: `notebooks/m3_m2_prompts_rerun.ipynb`.
- **Schedules, seeds 1 and 2**: DPM-Solver++ 10 steps, guidance 7.5, SD 1.5 with CLIP: trailing, Karras and AYS on all 500 dev captions, leading on captions 200 to 499 (M2 already had leading seeds 1-2 on 0 to 199): 3,600 images, 29 blacked out, Kaggle T4 x2, about 1.9 s/image. Code: `notebooks/m3_schedules_seeds1-2.ipynb`.
- **Schedules, seed 0 (regenerated)**: the M2 pictures were lost with the M2 Kaggle session, so the four schedules at seed 0 and leading seeds 1-2 on captions 0 to 199 were painted again: 2,400 images, 14 blacked out, Kaggle T4 x2, about 1.8 s/image. The leading seed-0 run is also the CLIP dev point at guidance 7.5 used by the final-model rule. Code: `notebooks/m3_schedules_seed0_regen.ipynb`.
- **Scoring** with `m2_scoring.py`: all four schedules × seeds 0 to 2 in one pass. A caption-seed pair black in any schedule is dropped from all four (34 pairs), leaving 1,466 images and 1,634 objects per schedule. Seed 0 is also scored with the M2 report's own rule as the reproduction check. Colab T4, about one hour. Code: `notebooks/m3_schedule_scoring.ipynb`.
- **Checks**: every one of my 12,560 images scanned: 64 blacked out by the safety checker, 0 all-black images it did not flag; a sha256 manifest of all 12,560. Code: `notebooks/m3_checks_black_scan_manifest.ipynb`.
- **M1 LoRA exclusion list**: the 3,150 train2017 photos the M1 LoRA drew (3,000 trained + 150 spares, seed 42), recreated exactly from the M1 notebook (97,799 eligible photos, as M1 printed), so they stay out of the FID reference. Code: `notebooks/m3_m1_lora_exclusion_list.ipynb`.

## How to run

| File | Runtime | What it does | Time |
|---|---|---|---|
| `connectors/m3_train_connectors.ipynb` | Kaggle T4 x2 | trains the three connectors, checks they load as `m3_generate.py` loads them | about 2.5 h |
| `notebooks/m3_t5_test_images.ipynb` | Kaggle T4 x2 | T5 eval_2000 seeds 0-1 and eval_500 seed 2 | 3 h 15 min |
| `notebooks/m3_m2_prompts_rerun.ipynb` | Kaggle T4 x2 | the 20 M2 prompts, seeds 0-2 | 5 min |
| `notebooks/m3_schedules_seeds1-2.ipynb` | Kaggle T4 x2 | schedule reruns, seeds 1-2 | 1 h 10 min |
| `notebooks/m3_schedules_seed0_regen.ipynb` | Kaggle T4 x2 | schedules seed 0, leading seeds 1-2 on captions 0-199 | 40 min |
| `notebooks/m3_schedule_scoring.ipynb` | Colab T4 | scores the schedules, writes the three schedule tables | 1 h |
| `notebooks/m3_checks_black_scan_manifest.ipynb` | Colab CPU | split-name fix, black scan, image manifest | 40 min |
| `notebooks/m3_m1_lora_exclusion_list.ipynb` | any CPU | the M1 LoRA photo list | 2 min |
| `scripts/make_figures.py` | laptop | the two figures below | seconds |

`m3_t5_test_images.ipynb` and `m3_schedule_scoring.ipynb` are saved with their outputs. The other notebooks are clean copies of the cells that were run; their outputs are the runs' `images.csv` and `runs.csv` on the Drive and the files in `results/`.

## Results

| Measure | Value | 95% interval |
|---|---|---|
| Held-out cosine to CLIP's states, BERT connector | 0.904 | |
| Held-out cosine, T5 connector | 0.913 | |
| Held-out cosine, CLIP through the connector | 0.970 | |
| Recall, leading (1,466 images, seeds 0-2) | 93.8% | [92.1, 95.5] |
| Recall, trailing | 93.4% | [91.6, 95.1] |
| Recall, Karras | 93.0% | [91.3, 94.7] |
| Recall, AYS | 94.1% | [92.4, 95.6] |
| KID×1000, leading | 4.91 | [4.49, 5.87] |
| KID×1000, trailing | 6.87 | [6.28, 8.05] |
| KID×1000, Karras | 5.01 | [4.38, 6.22] |
| KID×1000, AYS | 5.63 | [4.99, 6.85] |
| Seed 0 against the M2 report | identical to 3 decimals on flagged, recall, CLIPScore, KID and FID for all four schedules | |

Trailing spacing has clearly higher KID; the other three overlap, and recall overlaps for all four. FID is in `results/schedules_3seed_mukul.csv` but is on 1,466 images and is not comparable with the E1 FIDs.

![connector training](figures/connector_training_curves.png)
![schedules](figures/schedules_3seed.png)

## Files

| File | What it is |
|---|---|
| `README.md` | this file |
| `connectors/m3_train_connectors.ipynb` | connector training code (one recipe, three encoders) |
| `connectors/bert/config.json`, `connectors/t5/config.json`, `connectors/clip-connector/config.json` | encoder name, recipe, steps done, best held-out loss and cosine |
| `connectors/*/target_stats.pt` | mean and standard deviation of CLIP's states used to normalise the targets (475 KB each) |
| `connectors/*/training_log.csv` | train loss every 50 steps, held-out loss and cosine every 250 |
| `notebooks/m3_t5_test_images.ipynb` | T5 test images, with outputs |
| `notebooks/m3_m2_prompts_rerun.ipynb` | the 20 M2 prompts under the protocol |
| `notebooks/m3_schedules_seeds1-2.ipynb` | schedule reruns, seeds 1-2 |
| `notebooks/m3_schedules_seed0_regen.ipynb` | regenerated M2 schedule images |
| `notebooks/m3_schedule_scoring.ipynb` | schedule scoring, with outputs |
| `notebooks/m3_checks_black_scan_manifest.ipynb` | split fix, black scan, sha256 manifest |
| `notebooks/m3_m1_lora_exclusion_list.ipynb` | M1 LoRA training-photo list |
| `scripts/make_figures.py` | makes the two figures from `connectors/*/training_log.csv` and `results/schedules_3seed_mukul.csv` |
| `results/schedules_3seed_mukul.csv` | recall, CLIPScore, KID and FID per schedule, seeds 0-2, with intervals |
| `results/schedules_excluded_pairs_mukul.csv` | the 34 caption-seed pairs dropped from all four schedules |
| `results/schedules_seed0_vs_m2_mukul.csv` | seed 0 next to the M2 report numbers |
| `results/manifest_sha256_images_mukul.csv` | sha256 of all 12,560 of my images |
| `results/m2_prompts_mukul.csv` | the 20 hand-written M2 prompts with their prompt ids |
| `results/blacked_out_mukul_v1.csv` | the 64 safety-checker hits (run, prompt id, seed id, file) |
| `figures/connector_training_curves.png` | held-out loss and cosine against training step |
| `figures/schedules_3seed.png` | recall and KID per schedule with 95% intervals |

## Data on the Drive

Shared folder: https://drive.google.com/drive/folders/1NnJxQi4v_nbQukSa10J_CnXXp9-rKY53

- Connector checkpoints: `connectors/{Bert,t5,clip-connector}/connector_best.pt` (156 MB each, over GitHub's limit)
- Images: `runs/mukul-bert-eval_2000-g7.5-ddim30-s0`, `runs/mukul-t5-*`, `runs/mukul-clip-m2prompts-*`, `runs/mukul-clip-dev_500-g7.5-dpmpp2m10-*`
- Exclusion lists: `scoring/exclusions/connector_training_images.csv`, `scoring/exclusions/m1_lora_training_images.csv`
