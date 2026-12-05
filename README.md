# Time Travel Inside a Diffusion Model
### Watching, Rewinding and Changing Stable Diffusion While It Paints

**IE 7615 Deep Learning for AI · Northeastern University, Boston, MA · Group 7**

Tanmayi Shurpali · Santhoshkumar Chandrasekar · Praniti Sunil Kale · Mukul Sridar Haladhi

📄 **Proposal:** [milestone-1/proposal/IE7615_P2_M1_Group7_proposal.pdf](milestone-1/proposal/IE7615_P2_M1_Group7_proposal.pdf)

📄 **Milestone 2 report:** [milestone-2/report/IE7615_P2_M2_Group7_report.pdf](milestone-2/report/IE7615_P2_M2_Group7_report.pdf)

📄 **Milestone 3 report:** [milestone-3/report/IE7615_P2_M3_Group7_report.pdf](milestone-3/report/IE7615_P2_M3_Group7_report.pdf)

---

## I. Question

A text-to-image model receives a whole sentence at once but paints it over many denoising steps, and it often leaves out an object the sentence names. We ask:

1. **When** does each word get painted?
2. Can a word that is about to be dropped be **seen coming**?
3. Can **going back** to an earlier step save it without losing the rest of the picture?

Earlier work shows that cross-attention maps fix an image's layout in the first steps, aggregates them into per-word heatmaps, and repairs neglected objects by boosting their attention or by resampling. To our knowledge, none of it measures, word by word and across a dataset, the step at which a word's position is settled or an object is lost, or what a repair costs the rest of the picture. We measure both on 2,000 COCO captions, test whether they predict which objects appear, and test repairs by rewinding the generation.

## II. Dataset

| | |
|---|---|
| Source | MS-COCO 2017 validation: 5,000 photos, 25,004 captions after cleaning; labels for 80 object categories |
| Cleaning | whitespace repaired in 3,832 captions, 10 duplicates dropped, wording never edited; every caption fits CLIP's 77-token window |
| Images | converted to RGB (10 were grayscale), center-cropped and resized to 512 × 512; the crop keeps 72% of an average frame; 42 photos with a short side under 256 px left out |
| Splits (fixed seeds, disjoint) | 2,000 test pairs · 500 development pairs for choosing settings · 2,000 real photos as the FID/KID reference |
| Stress prompts | 200 (word order, counting, colour binding, spatial, multi-object) |
| Training data | a cleaned 3,000-image subset of the 118,287-image train2017 split for LoRA fine-tuning; train2017 captions for the connector's first stage |

## III. Model

- **Backbone:** pretrained **Stable Diffusion 1.5**, frozen except for LoRA adapters and the connector.
- **Text encoder:** **CLIP ViT-L/14** turns each prompt into a 77 × 768 matrix. The UNet denoises a 64 × 64 × 4 latent over 20–50 steps, reading that matrix through cross-attention, and a VAE decodes the result.
- **Our own sampling loop** controls classifier-free guidance, the DDPM and DDIM samplers, and attention recording.
- **Word timing:** each word's cross-attention heatmap is recorded at every step. A word **commits** at the first step after which its heatmap stays correlated (Pearson r ≥ 0.8) with its final layout.
- **Encoder comparison:** BERT and T5 (in place of GPT-2, see Milestone 2) reach the UNet through a connector with 77 learned query slots. It is trained first on captions to reproduce CLIP's states, then on image–caption pairs, with an identical CLIP connector as the control.

## IV. Evaluation

- **Image quality:** FID, KID and Inception Score, each next to the score real photos get at the same sample size. Guidance and step-count sweeps trace the fidelity–diversity trade-off.
- **Text alignment:** CLIPScore, object recall from two detectors of different design, and VQAScore for actions and relations where compute allows.
- **Rigour:** settings are chosen on the development pairs only. Comparisons share captions and seeds, use three seeds for every headline comparison, and report bootstrap confidence intervals.

## Repository layout

| Folder | Contents | Lead |
|---|---|---|
| `milestone-1/proposal/` | project proposal | all |
| `milestone-1/exp1/` | data and text → embedding pipeline, attention recorder, commit measure, rewind loop and pilots | Santhoshkumar |
| `milestone-1/exp2/` | LoRA fine-tuning; CLIP vs BERT through a connector | Mukul |
| `milestone-1/exp3/` | evaluation sets, object labels, stress prompts, training-free encoder comparison, re-captioning study | Praniti |
| `milestone-1/exp4/` | combined evaluation: FID/KID/IS against the real-photo floor, object judges calibrated on real photos, word timing under LoRA; initial training-subset run | Tanmayi |
| `milestone-2/` | Measurement: the shared generation protocol, caption sets, merged generation and training logs, and the report ([README](milestone-2/README.md)) | all |
| `milestone-2/exp1/` | word timing on 2,000 test captions; seeing a missing object coming (pre-registered, tested once on new paintings); human check of the judges | Santhoshkumar |
| `milestone-2/exp2/` | noise schedules on DPM-Solver++ 2M; BERT connector, stage 1 | Mukul |
| `milestone-2/exp3/` | stress-prompt benchmark; sampler and guidance grid | Praniti |
| `milestone-2/exp4/` | guidance and step-count sweeps; the shared scoring code (FID, KID, IS, CLIPScore, both judges) | Tanmayi |
| `milestone-3/` | Evaluation and intervention: four text inputs through one protocol, possible futures, the pre-registration and its dated note, merged logs, and the report ([README](milestone-3/README.md)) | all |
| `milestone-3/exp1/` | the shared generation script; possible futures (when a missing object is lost, rewind or repaint); stress prompts under the protocol; VQAScore; our own objects through LoRA | Santhoshkumar |
| `milestone-3/exp2/` | the three connectors; BERT and T5 test images; noise schedules under three seeds | Mukul |
| `milestone-3/exp3/` | the development grid; guidance curves and panel; failure gallery; prompt and image grid | Praniti |
| `milestone-3/exp4/` | encoder scoring (FID, KID, IS, CMMD, CLIPScore, recall); the real-photo reference; sample-size, sensitivity and caption-overlap checks | Tanmayi |
| `milestone-4/` | Final report | |

Each experiment folder has its own README with what it tests, how to run it and its results.

## Milestone 1 results

| Check | Result |
|---|---|
| Text → embedding | all 25,004 captions encoded and cached; images from the cache are pixel-identical to Stable Diffusion's own output |
| Retrieval sanity check | CLIP ranks the correct photo first among all 5,000 for 35.5% of captions, top five for 59.9% (chance 0.02%) |
| Generation | 30 steps, guidance 7.5, 3.0 s per image on a laptop RTX 5070; named objects usually appear, actions and relations mostly don't |
| Development pilot | of 378 named objects, the 36 both detectors miss commit later than the 342 they find (median step 13 vs 5, AUROC 0.82) |
| Rewind pilot | for 34 failures, a new seed brings the object back 85% of the time but never keeps the picture; going back to step 12 brings it back 41% of the time and keeps the picture for 35% |
| Image quality (exp4) | FID vs real reference: real photos 77.1, base 91.1, LoRA 88.4; LoRA does not measurably change KID |
| Object judges (exp4) | calibrated on real photos: the two detectors find 98.4% of named objects there, 93.8% in base SD images |
| Other directions | LoRA gave a small CLIPScore gain; BERT trails CLIP without training; longer recaptions gave no detectable gain in objects drawn |

## Milestone 2 results

All four members generated through one shared protocol (same captions, same starting noise, same judges, same log): 23,673 images in 47 runs. Intervals are 95% bootstrap intervals over captions.

| Question | Result |
|---|---|
| Guidance and step count (exp4) | only guidance 3 lowers object recall detectably (−2.0 points); on 500 test captions, DDIM at 10 steps keeps recall (+0.0 points [−1.0, +1.0]) at 1.7 s per image instead of 4.7 s |
| Noise schedule (exp2) | DPM-Solver++ 2M with leading spacing at 10 steps matches the 30-step DDIM anchor on recall and KID at 37% of the time |
| Stress prompts (exp3) | colour binding passes 3%, multi-object 13%, spatial 21%, counting 29%; the usual failure is an object never drawn, and no sampler or guidance setting fixes it |
| Text encoder (exp2) | the BERT connector reaches held-out loss 0.24 and cosine 0.90 to CLIP's states; T5 replaces GPT-2 as the third encoder |
| When words are painted (exp1) | a word's commit step predicts whether its object goes missing (AUROC 0.68 under each of 3 seeds); only 26 of 196 lost objects are lost under every seed |
| Seeing a missing object coming (exp1) | pre-registered, sealed, tested once on 2,553 new paintings: a 5-step draft after the first step scores AUROC 0.947 against a ceiling of 0.986 |
| Are the judges right? (exp1) | 240 judge calls labelled blind by two of us: people agree 95% of the time (kappa 0.90); the rule's "missing" is right 97% of the time |

## Milestone 3 results

Four text inputs (CLIP, and CLIP, BERT and T5 each through a trained connector) through the shared protocol: 35,560 logged images, plus 6,816 futures, 2,400 stress-prompt pictures and 400 pictures of our own objects. Designs and decision rules were pre-registered before any test image was scored. Intervals are 95% bootstrap intervals over captions.

| Question | Result |
|---|---|
| How many images, and is that enough? (exp4) | 3,956 per model against 10,000 real photos; three of five sample-size checks pass, the other two on a tie; CLIP is best (FID 22.8, KID × 1000 4.16 [3.78, 4.66], IS 33.3) and T5 worst (24.6, 5.02 [4.63, 5.52], 31.2) |
| Which text encoder? (exp2, exp4) | CLIP: the connector alone costs 2.0 points of object recall [0.5, 3.5]; behind it BERT and T5 show no recall difference but follow the whole caption less well (CLIPScore −1.16 and −1.06, VQAScore −0.050 and −0.031); the pre-registered rule keeps CLIP |
| Guidance and schedules (exp3, exp2) | all four models respond to guidance alike: recall rises 2.5 to 4.6 points from 3 to 7.5 and stops rising at 12 while KID worsens; under three seeds only trailing spacing is clearly worse (KID × 1000 6.87 [6.28, 8.05] against 4.91 [4.49, 5.87] for leading) |
| When is a missing object lost for good? (exp1) | gradually: it comes back in 0.49 [0.44, 0.55] of repaints and in 0.23 [0.18, 0.27] of futures that keep the first 12 of 30 steps; the commit step is not a point of no return (p = 0.23) |
| Rewind or repaint? (exp1) | after 8 steps 13.3% [10.2, 17.0] of futures fix the painting and keep the picture, against 0.1% for repainting; the pre-registered 60% bar on bringing objects back is missed by the Milestone 2 judges (62% [54, 70]) and cleared by VQAScore (68% [61, 75]) |
| Our own objects (exp1) | a LoRA per object makes our first project's classifier recognise it in 95.2% of pictures against 33.9% for the plain name (+61.4 points [46.7, 74.1]) |

## V. Plan

| Milestone | Focus |
|---|---|
| **2: Measurement** | commit steps on all 2,000 test captions; image-quality baseline; sweeps of guidance, step count and sampler; train the connector's first stage so BERT and GPT-2 can drive the model |
| **3: Intervention** | rewind a painting to find when a missing object is lost for good, and whether going back saves it better than repainting from a new seed; the Rewind viewer; text encoders through the connector; LoRA to paint objects from our first course project, judged by that project's classifier |
| **4: Final report** | full evaluation; ethics (biases inherited from COCO and the model's training data, and misuse of tools that paint specific real objects) |

## VI. Team

Each member leads one area, and all four review every result and write the reports.

| Member | Leads |
|---|---|
| **Tanmayi Shurpali** | image-quality evaluation (FID, KID, Inception Score against the real-photo floor), the guidance and step-count sweeps, and calibrating the object judges on real photos |
| **Santhoshkumar Chandrasekar** | the data and text-to-embedding pipeline, the attention recorder and commit measure, and the rewind loop with its experiments and the Rewind viewer |
| **Praniti Sunil Kale** | the evaluation sets, object labels and stress prompts, and the training-free encoder comparison |
| **Mukul Sridar Haladhi** | LoRA fine-tuning, the encoder connector, and painting objects from our first course project |

## Running the code

Notebooks run on a free Google Colab T4 GPU (*Runtime → Change runtime type → T4 GPU → Run all*) and download COCO and the model weights themselves. COCO data is not stored in this repo: annotations are CC BY 4.0, and images keep their Flickr licences and are used for research only.
