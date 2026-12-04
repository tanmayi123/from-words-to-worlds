# Note on the Milestone 3 pre-registration

Added December 4, 2026. It records two decisions taken on December 2, before any test or development image was scored, and one check added on December 4.

[`m3_preregistration.md`](m3_preregistration.md) is kept exactly as it was registered on November 30 (sha256 `27df5e706d828b3b74eab436eb7b8062768fb117b79ce8d3900e073fe3eb75c7`), because the report quotes its hash. The plan says that corrections go in a dated note, so they are here.

## 1. Blacked-out test images (December 2)

The plan had no rule for images that the safety checker blacks out. It blacked out between 3 and 9 of each model's 2,000 test images per seed, and across the four models 44 of the 4,000 caption and seed pairs are black in at least one model. So that every model is scored at the same sample size, on identical captions and starting noise:

- the 44 pairs are removed from all four models, so FID, IS, KID and CMMD use 3,956 images per model;
- the real-photo floor is cut to 3,956 photos by a fixed random draw (seed 0);
- paired measures drop a pair when either side is black;
- each model's blacked-out count is reported.

The 44 pairs, with the models each one is black in, are listed in [`logs/e1_excluded_pairs.csv`](logs/e1_excluded_pairs.csv).

## 2. Development set (December 2)

For the same reason, the guidance curves and the final-model rule use the 470 development captions that are not black in any of the 12 development cells (four text inputs at guidance 3, 7.5 and 12). The 30 removed captions are listed in [`exp3/results/dev_excluded_captions_praniti_v1.csv`](exp3/results/dev_excluded_captions_praniti_v1.csv).

## 3. Sensitivity check (added December 4)

As a check on rule 1, FID and KID were also computed for each model with only its own blacked-out images removed. This moves FID by at most 0.07 and KID × 1000 by at most 0.01 ([`exp4/results/quality_per_model_own_flags.csv`](exp4/results/quality_per_model_own_flags.csv)).

Section X of the report lists all ten differences from the registered plan; its first two items are the decisions above.
