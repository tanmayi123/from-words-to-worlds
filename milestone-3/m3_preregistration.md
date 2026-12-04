# Milestone 3 pre-registration

Written on Nov 30, 2026, before any Milestone 3 test image was scored and before any future or LoRA existed. It fixes the designs, the hypotheses, the measures and how each is read. Anything not written here is exploratory and is labelled exploratory wherever it is reported. This file is not edited after the first M3 run; corrections go in a dated note at the end.

## 0. Shared settings

- Model: Stable Diffusion 1.5 in float16 through the M2 protocol, `m2_protocol.py` (version m2-v1, sha256 starting 8b9a21852c0f). Anchor: DDIM, 30 steps, leading spacing, guidance 7.5, eta 0. Starting noise: seed = 100000 x seed_id + caption_idx, drawn on the CPU in float32.
- Object judges (as in M2): an object named in a caption is present if Faster R-CNN v2 scores it at least 0.5 or OWL-ViT scores "a photo of a {class}" at least 0.1. RetinaNet's score is recorded beside them.
- Evaluation-only judge: VQAScore (CLIP-FlanT5-XL) with the question "Is there a {class} in the image?" for objects and the caption for whole pictures. No detector, policy or checker uses it, so no method is graded by a judge it was built on.
- Intervals: 95% percentile bootstrap, 2,000 resamples, seed 0, resampling captions (a caption's seeds, objects and futures move together). Paired comparisons resample the same captions on both sides.
- Development and test: settings are chosen on `dev_500` only. Test captions (`eval_2000`, `eval_500`) are scored once.

## 1. The final model and the encoder comparison (E1)

**Final model, "Rewind-SD":** Stable Diffusion 1.5 with its own CLIP text encoder, guidance 7.5, run through our sampler (`src/w2w/rewind.py`, pixel-identical to the pipeline). It stays the final model unless a connector model has higher development object recall at guidance 7.5 (95% interval of the paired difference above 0) and a development KID no worse by more than 0.5; a connector that only ties does not replace CLIP, which needs no extra network.

**Models.** (1) CLIP, as Stable Diffusion uses it. (2) CLIP through the connector, the control that measures what the connector itself loses. (3) BERT through the connector. (4) T5 through the connector. All connectors are stage 1 (trained on captions to reproduce CLIP's states); the T5 encoder runs in float32. For a connector model, the empty prompt of classifier-free guidance also goes through the connector, so no CLIP text encoder is used at inference. The comparison therefore measures how well each encoder can be mapped onto CLIP's states, not each encoder's quality on its own.

**Runs.** Development curves: `dev_500`, seed_id 0, guidance 3, 7.5 and 12, DPM-Solver++ 2M with leading spacing at 10 steps (M2 showed it matches the anchor), all four models. Test: `eval_2000`, seed_ids 0 and 1, guidance 7.5, the anchor sampler (4,000 images per model, for FID, IS and KID); plus seed_id 2 on the `eval_500` rows, so per-caption comparisons have three seeds.

**Primary comparisons** (Holm family E1, four comparisons): (a) CLIP-connector against CLIP; (b) BERT against CLIP-connector; (c) T5 against CLIP-connector; (d) T5 against BERT. Primary measure: object recall on `eval_500` under three seeds. Secondary: KID (4,000 images), CLIPScore, VQAScore.

**Reading.** DIFFERENT if the Holm-adjusted interval of the paired difference excludes 0. EQUIVALENT if the 90% interval lies inside the margin (two one-sided tests). Otherwise NOT_SHOWN. Margins: recall 1 point, KID 0.5 (x 1000), CLIPScore 0.15, VQAScore 0.01.

**Leakage check.** No connector training caption may equal a test caption after whitespace is normalised; the count is reported.

## 2. FID and Inception Score

- **Generated:** 4,000 images per model (all 2,000 test captions, seed_ids 0 and 1), compared only at equal sample sizes.
- **Real reference:** 10,000 COCO train2017 photos, none used in any fine-tuning: the 3,000 photos of the M1 LoRA are left out, and so are the photos behind the connector's training captions if that list exists. Photos are centre-cropped and resized as in M2 (bicubic to 512), and every image goes through the same TF-compatible Inception network (torchmetrics, as in `m2_scoring.py` version m2-score-v2.1).
- **Real floor:** a second, disjoint set of 4,000 train2017 photos against the same 10,000.
- **Inception Score:** 4,000 images per model, 10 splits, mean and standard deviation; the real floor set's IS beside it.
- **Why 4,000 is enough, five checks:** (1) above the 2,048 Inception dimensions, so the covariance is full rank; (2) base SD's FID at 1,000, 2,000, 4,000 and 10,000 images, with the value extrapolated to unlimited images (Chong and Forsyth) fitted on 5,000 to 10,000 only, where that method was validated; (3) the seed-0 half and the seed-1 half (2,000 each) must rank the models the same way; (4) the ranking at 2,000 and at 4,000 must agree; (5) KID and CMMD must rank the models as FID does.
- **Inference:** FID is descriptive. KID, which is unbiased at any sample size, carries the intervals and the tests.

## 3. Possible futures: when is a missing object lost for good? (E2)

**Paintings.** Every M2 prospective painting (`eval_2000` rows 1000 to 1999, seed_ids 3, 4 and 5) with at least one object judged missing and not blacked out; plus 100 control paintings in which every object was found, drawn at random (seed 0) so their numbers of objects match the failing paintings' distribution. Each painting is repainted with the anchor and must match its stored picture pixel for pixel; a painting that does not is left out and counted.

**Futures.** From the starting noise and from the states after 4, 8 and 12 steps, six futures each. A future keeps the painting's state up to its rewind point and continues with DDIM at eta 1, with the continuation noise drawn on the CPU from the seed int("9" + seed_id + caption_idx as 5 digits + rewind step as 2 digits + future number). The futures from the starting noise are the regeneration baseline: the same sampler on both sides of every comparison.

**Measures.** For each future and labelled object: present or missing (the M2 rule) and the VQAScore question. Picture kept: LPIPS (AlexNet) between the future and the original painting under 0.40 (M1's threshold, half the distance between two unrelated paintings of a caption). The object committor at rewind point k, q(k), is the share of its six futures in which the object is present.

**Hypotheses.** H1, H2 and H3 form the Holm family E2. Each has a one-sided p-value and is supported if its Holm-adjusted p is below 0.05; its 95% interval is reported beside it. H4 is descriptive.

- **H1.** For objects missing in the original, q falls from the starting noise to the state after 12 steps. Statistic: the mean of q(0) - q(12) over missing objects. p: the share of bootstrap means at or below 0.
- **H2, the proposal's interventional test.** The commit step marks the point of no return. For each missing object whose M2 commit step c (r 0.8) lies between 1 and 12, D = mean q at rewind points before c minus mean q at rewind points at or after c. Statistic: mean D. p: the share of 2,000 placebo means at or above the observed one, the placebo shuffling commit steps among missing objects of the same class. Mean D's bootstrap interval is reported beside it.
- **H3.** Rewinding to step 8 keeps the picture better than regeneration. A future fixes a failing painting when every object missing in the original is present in it, and keeps it when its LPIPS to the original is under 0.40. (a) The share of futures that fix and keep is higher after 8 steps than from the starting noise: statistic, the mean over failing paintings of the paired difference; p_a, the share of bootstrap means at or below 0. (b) The fix rate after 8 steps is at least 0.6 of the fix rate from the starting noise: statistic, the ratio of the two mean fix rates; p_b, the share of bootstrap ratios below 0.6. H3's p is the larger of p_a and p_b, so H3 is supported only if both parts hold.
- **H4 (population level).** In the control paintings, objects that were found stay found: the mean q after 12 steps is at least 0.9. Point estimate and interval reported.

Failing and control paintings are always reported side by side, so a change seen in both is not read as a property of failures.

**Exploratory.** The same futures at eta 0.5 on 50 failing paintings after 8 steps, if time allows; a pooled logistic model of presence on the rewind point relative to the commit step.

## 4. When does early checking pay? (E3)

- The sealed M2 detector's scores are replayed on the prospective paintings; the next seed (3, then 4, then 5) is the restart; at most two restarts. Thresholds are fixed on the development paintings' out-of-fold scores at 5%, 10% and 20% flagged.
- Cost in network calls per caption: the watchdog pays 1 step and a 5-step draft per try, plus 29 steps for the try it keeps; the last allowed try skips the draft. Paint-then-check pays 30 per try and checks the finished picture with RetinaNet.
- Outcome: recall by the M2 judges and by VQAScore. Results are cost-recall curves with bootstrap intervals.
- **Prediction:** on COCO captions, where 7.2% of paintings fail (below the break-even share c / (N - 1) = 5 / 29), paint-then-check does at least as well as the watchdog at equal cost: its recall is at most 1 point lower, the lower bound of the 95% interval of the difference lying above -1 point (E1's recall margin).

## 5. Project 1 objects (E5)

- **Objects:** one per team member, from the Project 1 dataset: OBJ012 Computer Keyboard (Santhoshkumar), OBJ037 Candle (Praniti), OBJ041 Table fan (Tanmayi), OBJ046 iWatch (Mukul).
- **Training:** for each object, a separate LoRA (rank 8 on the UNet's attention projections, as in M1) on that object's Project 1 training-split photos only (66 or 67 per object; `split.csv` lists no background-only photo). Prompt "a photo of sks {name}", resolution 512 (the photos are 224 x 224, upscaled), 800 steps, learning rate 1e-4, seed 0.
- **Evaluation:** five prompts x ten seeds per object with the LoRA, and the same prompts with the plain name and no LoRA as the control. Measures: the Project 1 classifier (ConvNeXt-Tiny, 99.4% on its own test photos) on every picture, as the share predicted as the object; FID and KID of the LoRA pictures and of the control pictures against the object's validation and test photos, which no training used (28 or 29 per object; pictures resized to 224 x 224 like the photos; KID's subset size is the smaller set's size; both measures are reported as unreliable at this size); in the prompt "a photo of sks {name} next to a cup", whether the cup is present (M2 judges), with against without the LoRA.
- **Hypotheses:** P1, LoRA pictures are recognised as the object more often than control pictures (paired by prompt and seed, per object and pooled). P2, the cup goes missing more often with the LoRA than without (exploratory direction, interval reported either way).

## 6. Hygiene

Before the report is written, a sha256 manifest of every result file is saved, and a second team member recomputes every reported number from the raw files. Every number in the report names its sample size and, where one applies, its interval.
