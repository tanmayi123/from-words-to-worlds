# Milestone 3 logs

| File | What it holds |
|---|---|
| `runs_all.csv` | every Milestone 3 run, one row each (52 rows from 51 run folders): who ran it, setting, caption set, seeds, versions, GPU, seconds per image, image and blacked-out counts, start and end |
| `images_all.csv` | every image in those run folders, one row each (35,560 rows, 166 blacked out by the safety checker): who made it, setting, caption set, caption, seed, file, blacked out or not, seconds |
| `e1_excluded_pairs.csv` | the 44 `eval_2000` caption and seed pairs that are black in at least one of the four models, with the models each is black in; they are left out of every model in the encoder comparison (see the [dated note](../m3_preregistration_note.md)) |
| `manifest_sha256.csv` | Tanmayi's list of the 108 scoring files on the Drive (`scoring/m3/` and `scoring/real/`: features, judge and score files, results and the real-photo sets), each with its size in bytes and sha256, written on December 4, 2026; a file whose sha256 matches its line is the file the report's numbers came from |

`runs_all.csv` and `images_all.csv` merge the `runs.csv` and `images.csv` of each of the 51 run folders in the shared Drive folder [`runs/`](https://drive.google.com/drive/folders/1YviiyREyWsHLyvNxfVtfbM0_j2yKpc2d), where the images themselves are. No row is changed: the merge only adds the run folder's name to each row, and the run's owner to each image. Every run uses the protocol `m2-v1` (sha256 starts `8b9a21852c0f`) and its seed rule, and no caption, seed and setting appears twice.

| Member | Caption set | Images | Blacked out |
|---|---|---|---|
| Santhoshkumar | `eval_2000` | 12,000 | 48 |
| Santhoshkumar | `eval_500` | 1,000 | 2 |
| Mukul | `dev_500` | 6,000 | 43 |
| Mukul | `eval_2000` | 6,000 | 20 |
| Mukul | `eval_500` | 500 | 1 |
| Mukul | `m2_prompts_mukul` | 60 | 0 |
| Praniti | `dev_500` | 5,500 | 41 |
| Praniti | `eval_2000` | 2,000 | 6 |
| Tanmayi | `eval_2000` | 2,000 | 5 |
| Tanmayi | `eval_500` | 500 | 0 |
| All | | 35,560 | 166 |

## Columns of `runs_all.csv`

| Column | Meaning |
|---|---|
| `drive_folder` | the run folder in `runs/` the row was read from (added by the merge) |
| `config_id` | the setting: the text input (`bert-`, `t5-`, `clip-connector-`, or no prefix for CLIP), sampler, timestep spacing, steps and guidance, for example `t5-ddim-leading-s30-g7.5` |
| `owner` | who ran it |
| `axis` | what the run was for: `m3 encoder and guidance` (the script's default), `m3 E1 encoders`, `m3 FID sample size`, or `word timing` for the Milestone 2 run |
| `split` | the caption set: `eval_2000`, `eval_500` or `dev_500` from [`milestone-2/splits`](../../milestone-2/splits), or `m2_prompts_mukul`, Mukul's 20 Milestone 2 prompts |
| `n_prompts` | captions painted in this run |
| `seed_ids` | the seed ids painted |
| `seed_rule` | how the starting noise is drawn: seed `100000 × seed_id + key`, noise drawn on the CPU in float32 (the same on every row) |
| `sampler`, `schedule`, `steps`, `unet_calls`, `guidance` | the sampling setting: DDIM or DPM-Solver++ 2M, timestep spacing (leading, trailing, Karras or Align Your Steps), steps, network calls per image, guidance scale |
| `dtype`, `gpu`, `diffusers_version`, `torch_version` | the machine and versions (float16 and diffusers 0.42.1 on every row) |
| `protocol_version`, `protocol_sha` | `m2-v1` and the first 12 characters of the protocol file's sha256 |
| `git_commit` | the commit of the git checkout the code ran from (`1f76ad0` on Colab and Kaggle), or `n/a` where the code was not in a git checkout (the laptop) |
| `sec_per_image` | seconds per image on the run's GPU (a run spread over two GPUs has one folder and one row per GPU, ending `-gpu0` and `-gpu1`) |
| `n_images`, `n_flagged` | images painted, and images the safety checker blacked out |
| `started`, `finished` | start and end, UTC |
| `notes` | the run's own notes |

## Columns of `images_all.csv`

| Column | Meaning |
|---|---|
| `owner`, `drive_folder` | who made the image and the run folder it is in (added by the merge) |
| `config_id`, `split` | as in `runs_all.csv` |
| `key` | the caption's `caption_idx` in `milestone-2/splits`, or the prompt's name (`m2_mukul_00` to `m2_mukul_19`) in `m2_prompts_mukul` |
| `seed_id` | 0 to 4 |
| `seed` | `100000 × seed_id + key` (for a named prompt, its number in place of the key); checked on every row |
| `file` | the image's path inside its run folder, for example `eval_2000/t5-ddim-leading-s30-g7.5/4924_s0.png` |
| `flagged` | 1 if the safety checker blacked the image out |
| `seconds` | seconds to paint the image |

## Where the two files differ

In three run folders the counts in `runs.csv` and the rows in `images.csv` differ, for a known reason:

- `santhosh-bert-eval_2000-g7.5-ddim30-s1`: `runs.csv` counts 2,030 images, the 2,000 at seed_id 1 and 30 at seed_id 0 painted on the laptop before seed_id 0 moved to a Colab T4. `images.csv` lists only the 2,000; BERT's seed_id 0 is `mukul-bert-eval_2000-g7.5-ddim30-s0`.
- `santhosh-clip-eval_2000-g7.5-ddim30-s0-1-2-3-4`: two `runs.csv` rows, the Milestone 2 run (November 18 to 19, 8,553 images under seed_ids 0 to 5) and the December 1 run that filled seed_ids 3 and 4 (2,298 images). `images.csv` lists the 10,000 images of seed_ids 0 to 4 (40 blacked out); seed_id 5 is not used in Milestone 3.
- `santhosh-clip-eval_500-g7.5-ddim30-s2`: its `runs.csv` row is that same Milestone 2 run. The 500 images are its `eval_2000` seed_id 2 pictures of the 500 `eval_500` captions, listed under `eval_500`.

Two smaller points. In Mukul's two-GPU runs over part of `dev_500`, the `notes` count rows from the start of the part, so `leading-rows200-499-s1-2-gpu0` says "rows 0 to 150" for rows 200 to 349. The two `m2prompts` runs say `stress_prompts` in their `notes`, the name the script was given; their prompts are Mukul's 20 Milestone 2 prompts.
