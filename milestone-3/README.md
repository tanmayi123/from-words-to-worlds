# Milestone 3: Evaluation and Intervention

Part of [From Words to Worlds](../README.md). Report: [`report/IE7615_P2_M3_Group7_report.pdf`](report/IE7615_P2_M3_Group7_report.pdf) (10 pages, with a one-page summary on page 1).

We compared four ways of conditioning Stable Diffusion 1.5 on a caption: its own CLIP text encoder, and CLIP, BERT and T5 each passed through a trained connector into the 77 states the model reads. We also tested the question this project is named for: once a painting has lost an object, how far back in time do we have to go to get it back? The main designs, hypotheses and decision rules were pre-registered on November 30, before any test image was scored. Test and development images went through the Milestone 2 protocol unchanged, on a laptop GPU and on Colab and Kaggle T4s: **35,560 logged images in 51 run folders**. The futures add 6,816 pictures, the stress prompts 2,400 and our own objects 400.

## Layout

| Path | Contents | Lead |
|---|---|---|
| [`m3_preregistration.md`](m3_preregistration.md) | the registered plan, unchanged since November 30 (sha256 starts `27df5e70`) | Santhoshkumar |
| [`m3_preregistration_note.md`](m3_preregistration_note.md) | dated note: the blacked-out rule and the 470-caption development set (December 2), and the per-model sensitivity check | Santhoshkumar |
| [`logs/`](logs) | every Milestone 3 run and image, merged from the Drive; the 44 caption and seed pairs left out of the encoder comparison; the sha256 manifest of the scoring files | Santhoshkumar, Tanmayi |
| [`report/`](report) | the Milestone 3 report and its LaTeX source | all |
| [`exp1/`](exp1) | the shared generation script; possible futures: when a missing object is lost for good, and rewind or repaint; stress prompts under the protocol; VQAScore as a second judge; our own objects through LoRA | Santhoshkumar |
| [`exp2/`](exp2) | the three connectors; the BERT and T5 test images; the three-seed noise-schedule comparison | Mukul |
| [`exp3/`](exp3) | the development grid; the guidance curves and panel; the failure gallery; the prompt and image grid | Praniti |
| [`exp4/`](exp4) | encoder scoring (FID, KID, IS, CMMD, CLIPScore, recall); the real-photo reference; the sample-size, sensitivity and caption-overlap checks | Tanmayi |

The protocol (`m2-v1`) and the caption splits did not change, so they stay in [`milestone-2/protocol`](../milestone-2/protocol) and [`milestone-2/splits`](../milestone-2/splits). Each experiment folder has its own README with what it tests, how to run it and its results.

## What changed from the Milestone 2 protocol

| | Milestone 3 |
|---|---|
| Model and sampling | unchanged: Stable Diffusion 1.5 in float16 with the safety checker on; test images at the anchor (DDIM, 30 steps, leading spacing, guidance 7.5), development images with DPM-Solver++ 2M at 10 steps |
| Text inputs | four: CLIP, and CLIP, BERT and T5 each through a connector with 77 learned query slots, trained for 8,000 steps on captions to reproduce CLIP's states (held-out cosine 0.904 for BERT, 0.913 for T5, 0.970 for CLIP through the connector) |
| Generation | one shared script, [`exp1/scripts/m3_generate.py`](exp1/scripts/m3_generate.py) (run from [`exp1/notebooks/m3_generate_v2.ipynb`](exp1/notebooks/m3_generate_v2.ipynb)), which refuses to run under any other protocol file. On the laptop that made the Milestone 2 pictures it reproduces them exactly (10 of 10, largest pixel difference 0); every other machine first passed the same check (identical starting noise and timesteps, pictures within the rounding expected between GPUs) |
| Blacked-out images | the 44 caption and seed pairs black in any model are left out of all four, so every model is scored on the same 3,956 images ([dated note](m3_preregistration_note.md)) |
| Second judge | VQAScore (CLIP-FlanT5-XL), for evaluation only: no detector, policy or checker uses it, so no method is graded by a judge it was built on |

## Milestone 3 results

| Question | Answer |
|---|---|
| FID and IS: how many images, and is that enough? (exp4) | 3,956 generated images per model against 10,000 real photos. Three of the five sample-size checks fixed in advance pass; the other two fail on one tie, BERT against CLIP through the connector (paired KID × 1000 difference −0.08 [−0.41, 0.26], inside the 0.5 margin). CLIP is best on every measure: FID 22.8, KID × 1000 4.16 [3.78, 4.66], IS 33.3. T5 is worst: 24.6, 5.02 [4.63, 5.52], 31.2. Real photos score an FID of 11.5 at the same size. |
| Which text encoder? (exp2, exp4) | CLIP. Passing CLIP through the connector alone costs 2.0 points of object recall [0.5, 3.5]. Behind the same connector, BERT and T5 change recall by −0.71 and +0.18 points (no difference shown either way) but follow the whole caption less well: CLIPScore −1.16 and −1.06, VQAScore −0.050 and −0.031. The pre-registered rule, applied to 470 development captions at guidance 7.5, keeps CLIP: no connector has higher recall (−0.57 [−2.34, 1.32] through the connector, 0.00 [−1.83, 2.03] for BERT, −1.91 [−3.95, 0.19] for T5). |
| How do the models respond to guidance? (exp3) | The same way for all four. From guidance 3 to 7.5, recall rises by 2.5 to 4.6 points and CLIPScore by about one point; from 7.5 to 12 recall stops rising (only T5 gains another 1.5) while KID × 1000 keeps getting worse, from about 2.3 at guidance 3 to 4.5 at 7.5 and 6.1 at 12. |
| Which noise schedule? (exp2) | Under three seeds recall is flat (93.0% to 94.1%). KID × 1000 ranks leading spacing 4.91 [4.49, 5.87], Karras 5.01, Align Your Steps 5.63 and trailing spacing 6.87 [6.28, 8.05]; only trailing is clearly worse, so the protocol's leading spacing stays. |
| Does the picture match the prompt? (exp3, exp1) | For the subject, yes; for the rest of the list, less so through a connector. On 17 test captions CLIP draws a named object that all three connectors miss. On stress prompts that name several objects, BERT and T5 pass 12.9 and 10.8 points less often than CLIP, and colour binding passes 7 times in 120 for CLIP against about once in 120 through any connector. |
| When is a missing object lost for good? (exp1) | Gradually, not at once. A missing object comes back in 0.49 [0.44, 0.55] of repaints from the starting noise and in 0.23 [0.18, 0.27] of futures that keep the first 12 of 30 steps. The Milestone 2 commit step is not a point of no return: shuffled commit steps do almost as well (p = 0.23, 0.45 after Holm). |
| Rewind or repaint? (exp1) | Rewinding keeps the picture: 13.3% [10.2, 17.0] of futures from step 8 bring the object back and keep the picture, against 0.1% [0.0, 0.3] for repainting. Rewinding also had to bring the object back at least 60% as often as repainting, the pre-registered bar. By the Milestone 2 judges, which decide the test, it does so 62% as often [54, 70], not clear of the bar, so the test fails; by VQAScore, 68% [61, 75]. Six futures after 12 steps rescue 44.6% of failing paintings without losing the picture. |
| Can the model learn our own objects? (exp1) | Yes. A LoRA per object makes our first project's classifier recognise it in 95.2% of pictures against 33.9% for the plain name (+61.4 points [46.7, 74.1], 189 pairs). Against our prediction, a cup in the same picture survives more often with the LoRA (57.9% against 34.2%, 38 pairs). |
| When does checking early pay? (report, Section IX) | Not on COCO captions. Checking the finished picture finds 97.4% of objects at 33.7 network calls per caption; a watchdog that restarts a painting when the Milestone 2 draft flags it finds 96.3% at 35.4. At equal cost, checking afterwards finds 0.9 [−0.1, 1.8], 1.2 [0.2, 2.1] and 1.1 [0.3, 2.0] points more, every lower bound above the registered margin of −1 point. |

All intervals are 95% bootstrap intervals over captions (2,000 resamples, seed 0); comparisons between settings are paired on the same captions and starting noise, and each experiment's hypotheses form one Holm family.

## Data and licences

COCO data is not stored in this repo: annotations are CC BY 4.0, and images keep their Flickr licences and are used for research only. Generated images, connector checkpoints, LoRA weights, feature files and the photos of our own objects are on Drive and linked from each experiment's README.
