"""Figures for exp2: connector training curves and the three-seed schedule comparison.
Run from exp2/:  python scripts/make_figures.py"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"bert": "BERT", "t5": "T5", "clip-connector": "CLIP through the connector"}

# 1. connector training curves (held-out loss and cosine, every 250 steps)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for m, label in NAMES.items():
    d = pd.read_csv(f"connectors/{m}/training_log.csv").dropna(subset=["heldout_loss"])
    ax[0].plot(d.step, d.heldout_loss, label=label)
    ax[1].plot(d.step, d.heldout_cos, label=label)
ax[0].set(xlabel="training step", ylabel="held-out MSE (normalised CLIP states)", title="Held-out loss (lower is better)")
ax[1].set(xlabel="training step", ylabel="cosine to CLIP's states", title="Held-out cosine (higher is better)")
ax[0].legend(); [a.grid(alpha=0.3) for a in ax]
fig.tight_layout(); fig.savefig("figures/connector_training_curves.png", dpi=150)

# 2. schedules, seeds 0-2, 1,466 caption-seed pairs each
s = pd.read_csv("results/schedules_3seed_mukul.csv")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
x = range(len(s))
ax[0].errorbar(x, 100 * s.recall, yerr=[100 * (s.recall - s.recall_lo), 100 * (s.recall_hi - s.recall)], fmt="o", capsize=4)
ax[0].set(ylabel="object recall (%)", title="Recall (higher is better)")
ax[1].errorbar(x, s.kid, yerr=[s.kid - s.kid_lo, s.kid_hi - s.kid], fmt="o", capsize=4, color="C3")
ax[1].set(ylabel="KID x 1000", title="KID (lower is better)")
for a in ax:
    a.set_xticks(list(x)); a.set_xticklabels(s.schedule); a.grid(alpha=0.3)
fig.suptitle("DPM-Solver++ 10 steps, guidance 7.5, seeds 0-2, 1,466 images per schedule (95% intervals)", fontsize=9)
fig.tight_layout(); fig.savefig("figures/schedules_3seed.png", dpi=150)
print("figures written")
