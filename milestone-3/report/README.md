# Milestone 3 report

`IE7615_P2_M3_Group7_report.pdf` is the submitted report (10 pages). `source/` holds what builds it: `main.tex` (the full LaTeX, two-column IEEE layout), `main_body.tex` (the same text before `scripts/build.py` inserts the bibliography), `figs/` (every figure and picture tile the report uses, and `ink-clock.pdf`, the project mark on page 1) and `scripts/` (`figs.py` draws the FID against sample size and the encoder-difference plots from `../exp4/results` and `../exp1/Results`; `tiles.py`, `cut.py` and `cut2.py` crop the picture tiles; `build.py` writes `main.tex`; `ink_clock.py` draws the mark).

Ten tiles are left out under the repo's data rules: the six real COCO photos of the gallery (`figs/tiles/gal_r1_real.jpg` to `gal_r6_real.jpg`) and the four photos of our own objects (`figs/tiles/obj012_real.jpg`, `obj037_real.jpg`, `obj041_real.jpg`, `obj046_real.jpg`). `main.tex` compiles once those ten files are put back; every other file is here.
