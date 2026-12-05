import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
# usage: python figs.py <output folder> [milestone-3 folder, default: three levels above this file]
OUT = sys.argv[1]
M3 = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[3]
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42, "savefig.dpi": 300})
INK, MID, LIGHT = "#222222", "#777777", "#e6e6e6"

# ---------- Fig: FID against sample size (CLIP), x = 1000/n ----------
s = json.load(open(M3 / "exp4/results/sample_size_checks.json"))
fit_n = np.array(list(s["2_fid_inf_fit"]["n"].values()), float); fit_f = np.array(list(s["2_fid_inf_fit"]["fid"].values()))
sz_n = np.array(list(s["2_fid_at_sizes"]["n"].values()), float); sz_f = np.array(list(s["2_fid_at_sizes"]["fid"].values()))
A = np.vstack([np.ones_like(fit_n), 1 / fit_n]).T
(a, b), *_ = np.linalg.lstsq(A, fit_f, rcond=None)
print("fit intercept", a, "file", s["2_fid_infinity"])
fig, ax = plt.subplots(figsize=(3.45, 2.25))
x = lambda n: 1000.0 / n
xx = np.linspace(0, x(1000), 200)
ax.plot(xx[xx <= x(5000)], a + b * xx[xx <= x(5000)] / 1000, color=MID, lw=1.0, ls=(0, (3, 2)), zorder=1)
ax.plot(xx[xx >= x(5000)], a + b * xx[xx >= x(5000)] / 1000, color=MID, lw=1.0, ls=(0, (3, 2)), zorder=1)
ax.plot(x(fit_n), fit_f, "o", ms=3.2, mfc="white", mec=INK, mew=0.7, zorder=3, label="15 sizes used for the fit (5,000 to 9,960)")
ax.plot(x(sz_n), sz_f, "o", ms=5, color=INK, zorder=4, label="CLIP at 1,000, 2,000, 4,000 and 9,960")
ax.plot([0], [a], "o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=4)
ax.annotate(f"{a:.1f} with unlimited images", (0, a), xytext=(0.035, a - 4.6), fontsize=7.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MID, lw=0.6, shrinkA=0, shrinkB=3))
for n_, f_ in zip(sz_n, sz_f):
    off = (-4, 6) if n_ == 9960 else (5, 2)
    ax.annotate(f"{f_:.1f}", (x(n_), f_), xytext=off, textcoords="offset points", fontsize=7.5, color=INK, ha="right" if n_ == 9960 else "left")
ax.axvline(x(3956), color=LIGHT, lw=3, zorder=0)
ax.text(x(3956) + 0.02, 50.5, "3,956 per model,\nthe size we compare at", fontsize=7.5, color=MID, ha="left", va="top")
ticks = [np.inf, 10000, 4000, 2000, 1000]
ax.set_xticks([0 if t == np.inf else x(t) for t in ticks]); ax.set_xticklabels(["∞", "10,000", "4,000", "2,000", "1,000"])
ax.set_xlim(-0.03, 1.08); ax.set_ylim(8, 53)
ax.set_xlabel("generated images (axis linear in 1/n)"); ax.set_ylabel("FID against 10,000 photos")
ax.grid(axis="y", color=LIGHT, lw=0.6); ax.set_axisbelow(True)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.2), frameon=False, handletextpad=0.3, borderaxespad=0.1)
fig.tight_layout(pad=0.3); fig.savefig(OUT + "/fid_vs_n.pdf"); fig.savefig(OUT + "/fid_vs_n.png", dpi=200); plt.close(fig)

# ---------- Fig: E1 paired differences ----------
r = pd.concat([pd.read_csv(M3 / "exp4/results/e1_readings.csv"), pd.read_csv(M3 / "exp1/Results/m3_vqa/e1_readings_vqascore.csv")])
r["m"] = r.measure.str.split(" ").str[0]
panels = [("recall", "Object recall (points)"), ("KID", "KID × 1000 (lower is better)"), ("CLIPScore", "CLIPScore"), ("VQAScore", "VQAScore")]
TICKS = {"recall": [-3, -2, -1, 0, 1, 2], "KID": [-0.5, 0, 0.5], "CLIPScore": [-1.2, -0.8, -0.4, 0], "VQAScore": [-0.06, -0.03, 0, 0.03]}
labels = {"(a)": "(a) CLIP conn. vs CLIP", "(b)": "(b) BERT vs CLIP conn.", "(c)": "(c) T5 vs CLIP conn.", "(d)": "(d) T5 vs BERT"}
style = {"DIFFERENT": dict(marker="o", mfc=INK, mec=INK), "NOT_SHOWN": dict(marker="o", mfc="white", mec=INK),
         "EQUIVALENT": dict(marker="s", mfc="white", mec=INK)}
fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.85), sharey=True)
for ax, (m, title) in zip(axs, panels):
    d = r[r.m == m].copy(); d["k"] = d.comparison.str[:3]; d = d.set_index("k").loc[["(a)", "(b)", "(c)", "(d)"]]
    mg = float(d.margin.iloc[0])
    ax.axvspan(-mg, mg, color="#efefef", zorder=0, lw=0)
    ax.axvline(0, color=MID, lw=0.6, zorder=1)
    for i, (k, row) in enumerate(d.iterrows()):
        y = 3 - i
        ax.plot([row.adj_lo, row.adj_hi], [y, y], color=INK, lw=0.8, zorder=2, solid_capstyle="butt")
        ax.plot([row.ci90_lo, row.ci90_hi], [y, y], color=INK, lw=2.6, zorder=2, solid_capstyle="butt")
        st = style[row.reading]
        ax.plot([row["diff"]], [y], ms=5.2 if st["marker"] == "o" else 4.6, mew=0.9, zorder=3, ls="none", **st)
    ax.set_title(title, pad=3)
    lo = min(d.adj_lo.min(), -mg); hi = max(d.adj_hi.max(), mg); pad = 0.12 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xticks(TICKS[m])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=LIGHT, lw=0.5); ax.set_axisbelow(True)
axs[0].set_yticks([3, 2, 1, 0]); axs[0].set_yticklabels([labels[k] for k in ["(a)", "(b)", "(c)", "(d)"]])
axs[0].set_ylim(-0.6, 3.6)
h = [Line2D([], [], ls="none", **style["DIFFERENT"], ms=5, label="different"), Line2D([], [], ls="none", **style["EQUIVALENT"], ms=4.6, label="equivalent"),
     Line2D([], [], ls="none", **style["NOT_SHOWN"], ms=5, label="not shown"),
     Line2D([], [], color=INK, lw=2.6, label="90% interval"), Line2D([], [], color=INK, lw=0.8, label="interval the reading uses"),
     plt.Rectangle((0, 0), 1, 1, color="#efefef", label="equivalence margin")]
fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.55, -0.02), handlelength=1.6, columnspacing=1.2)
fig.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1), w_pad=1.2); fig.savefig(OUT + "/e1_diffs.pdf"); fig.savefig(OUT + "/e1_diffs.png", dpi=200); plt.close(fig)
print("done")
