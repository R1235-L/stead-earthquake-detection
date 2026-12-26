"""Figures of the Notion page for the supervisor, "STEAD earthquake detection: answers to the eight requests" (2026-10-30).

fig1 STEAD content (magnitude, distance), fig2 split_v3, fig3 confusion matrix of the selected model (STEAD test,
Kaggle notebook 09), fig4 errors of the three models (official per-notebook metrics). fig0 is
results/figures/02_earthquake_vs_noise.png.

Usage (from the project folder):
    python src/supervisor_figures.py results/figures/supervisor_page
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1. What the earthquake recordings contain
m = pd.read_csv("data/STEAD/merge.csv", usecols=["trace_category", "source_magnitude", "source_distance_km"], low_memory=False)
e = m[m.trace_category == "earthquake_local"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
mag = pd.to_numeric(e.source_magnitude, errors="coerce").dropna()
ax[0].hist(mag, bins=np.arange(-0.5, 8.01, 0.25), color=BLUE, edgecolor=SURFACE, linewidth=1)
ax[0].set_title(f"Magnitude of the {len(e):,} earthquake recordings")
ax[0].set_xlabel("Magnitude (median 1.3; 74 % below 2)")
ax[0].set_ylabel("Recordings")
dist = pd.to_numeric(e.source_distance_km, errors="coerce").dropna()
ax[1].hist(dist, bins=np.arange(0, 351, 10), color=BLUE, edgecolor=SURFACE, linewidth=1)
ax[1].set_title("Distance between the earthquake and the station")
ax[1].set_xlabel("Epicentral distance, km (median 39 km; 93 % within 110 km)")
for a in ax:
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "fig1_stead_content.png")

# 2. The split (split_v3.csv)
s = pd.read_csv("data/splits/split_v3.csv", usecols=["split", "label"])
order = ["train", "validation", "test"]
names = {"train": "Training", "validation": "Validation", "test": "Test"}
eq = s[s.label == 1].split.value_counts().reindex(order)
no = s[s.label == 0].split.value_counts().reindex(order)
tot = eq + no
fig, ax = plt.subplots(figsize=(10, 3.2))
y = np.arange(len(order))[::-1]
ax.barh(y, eq.values, color=BLUE, height=0.55, label="Earthquake (label 1)", edgecolor=SURFACE, linewidth=2)
ax.barh(y, no.values, left=eq.values, color=ORANGE, height=0.55, label="Noise (label 0)", edgecolor=SURFACE, linewidth=2)
for yi, k in zip(y, order):
    ax.text(tot[k] + 4000, yi, f"{tot[k]:,}  ({tot[k] / tot.sum():.0%})", va="center", color=INK, fontsize=11)
ax.set_yticks(y, [names[k] for k in order])
ax.set_xlim(0, tot.max() * 1.25)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_xlabel("Recordings")
ax.grid(axis="y", visible=False)
ax.set_title(f"Split 80 / 10 / 10 of the {tot.sum():,} balanced recordings (half earthquakes, half noise in every set)")
ax.legend(loc="lower right", frameon=False)
save(fig, "fig2_split.png")
print("split", tot.to_dict(), eq.to_dict(), no.to_dict())

# 3. Confusion matrix of the selected model (STEAD test, Kaggle notebook 09)
cm = np.array([[21313, 19], [98, 21374]])
fig, ax = plt.subplots(figsize=(6.4, 5))
ax.grid(False)
for i in range(2):
    for j in range(2):
        big = i == j
        ax.add_patch(plt.Rectangle((j, 1 - i), 0.98, 0.98, color="#1c5cab" if big else "#cde2fb"))
        name = [["True positives", "False negatives (missed)"], ["False positives (false alarms)", "True negatives"]][i][j]
        share = cm[i, j] / cm[i].sum()
        ax.text(j + 0.49, 1 - i + 0.58, f"{cm[i, j]:,}", ha="center", va="center", fontsize=20, fontweight="bold",
                color="white" if big else INK)
        ax.text(j + 0.49, 1 - i + 0.36, f"{name}\n{share:.2%} of the row", ha="center", va="center", fontsize=9.5,
                color="white" if big else INK2)
ax.set_xlim(0, 2)
ax.set_ylim(0, 2)
ax.set_xticks([0.49, 1.49], ["Predicted: earthquake", "Predicted: noise"])
ax.set_yticks([1.49, 0.49], ["Actual: earthquake\n(21,332)", "Actual: noise\n(21,472)"])
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title("Selected model, STEAD test set (42,804 recordings, threshold 0.5)")
save(fig, "fig3_confusion_matrix.png")

# 4. Errors of the three models on the same test set
models = ["Model 1: Random Forest", "Model 2: 1D CNN", "Model 3: CNN + BiLSTM (selected)"]
missed, alarms = [309, 28, 19], [286, 22, 98]
fig, ax = plt.subplots(figsize=(10, 3.8))
x = np.arange(2)
w = 0.26
for k, (name, c) in enumerate(zip(models, [BLUE, ORANGE, AQUA])):
    vals = [missed[k], alarms[k]]
    bars = ax.bar(x + (k - 1) * w, vals, w - 0.02, color=c, label=name)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v}", ha="center", va="bottom", color=INK, fontsize=10)
ax.set_xticks(x, ["Missed earthquakes (of 21,332)", "False alarms (of 21,472 noise)"])
ax.set_ylabel("Recordings")
ax.grid(axis="x", visible=False)
ax.set_ylim(0, 350)
ax.set_title("Errors of the three models on the same STEAD test set (42,804 recordings)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
save(fig, "fig4_model_errors.png")
print("ok")
