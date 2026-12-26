import json, sys

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# 02 · Understanding the STEAD dataset before training

This notebook answers the supervisor's questions **before any model is trained**:

1. What is the **output**, and which **column** defines it? Is the task **binary** or **multi-class**?
2. What is the **input**?
3. Why can the other metadata columns **not** be used as inputs?
4. How is the dataset **split**, with which **ratio**, and why?
5. What does the model return? A **probability plus a remark** depending on a threshold.

Runs locally on the full dataset stored in `data/STEAD/` (`merge.csv` + `merge.hdf5`).
""")

code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config
from src.data import load_metadata, load_split, read_waveform, preprocess
from src.predict import format_result

config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

print("CSV :", config.CSV_PATH, f"({config.CSV_PATH.stat().st_size / 1e6:.0f} MB)")
print("HDF5:", config.HDF5_PATH, f"({config.HDF5_PATH.stat().st_size / 1e9:.1f} GB)")
""")

md("""
## 1. The output: which column, binary or multi-class?

The output is defined by the column **`trace_category`**. It has exactly **two values**,
so the task is **binary classification**:

| `trace_category` | Label y | Meaning |
|---|---|---|
| `earthquake_local` | 1 | The 60 s window contains an earthquake signal |
| `noise` | 0 | The window contains only background noise |
""")

code("""
df = load_metadata()
counts = df[config.LABEL_COLUMN].value_counts()
table = pd.DataFrame({
    "label y": counts.index.map(config.LABEL_MAP),
    "traces": counts.values,
    "share (%)": (counts.values / len(df) * 100).round(2),
}, index=counts.index)
print(f"Total traces: {len(df):,} | distinct values in {config.LABEL_COLUMN}: {df[config.LABEL_COLUMN].nunique()}")
table
""")

md("""
## 2. Why the other columns are never inputs (data leakage)

For every **noise** trace, all columns describing an earthquake are empty: there is no earthquake to describe.
If any of them were given to the model, it would learn *"empty cell = noise"* and reach ~100% accuracy
**without ever looking at the signal**. Such a model would be useless on new recordings.

The trace name leaks the answer too: it ends with `_EV` (event) or `_NO` (noise).
""")

code("""
cols = ["source_magnitude", "source_distance_km", "source_depth_km", "p_arrival_sample",
        "s_arrival_sample", "snr_db", "coda_end_sample", "receiver_type", "trace_start_time"]
missing = (df.groupby(config.LABEL_COLUMN)[cols]
             .apply(lambda g: g.isna().mean().mul(100).round(1)).T)
missing.columns = [f"% missing ({c})" for c in missing.columns]
missing
""")

code("""
suffix = df["trace_name"].str[-3:]
pd.crosstab(suffix, df[config.LABEL_COLUMN])
""")

md("""
## 3. The input: the waveform

The input is **not a column of the CSV**. It is the seismic signal stored in `merge.hdf5`,
found with `trace_name` as a key. Each trace is a matrix of shape **(6000, 3)**:

- 6000 samples = 60 seconds at 100 Hz
- 3 components = East (E), North (N), Vertical (Z)

Before entering any model, each trace goes through the same `preprocess` function:
remove the mean of each component, then divide by the largest absolute value, so every trace lies in [-1, 1].
""")

code("""
h5 = h5py.File(config.HDF5_PATH, "r")
eq_name = df.loc[(df.trace_category == "earthquake_local") & (df.source_magnitude >= 3)].sample(1, random_state=7).trace_name.iloc[0]
# Noise example taken from the cleaned split, so it is not one of the defective traces
nz_name = load_split().query("label == 0").sample(1, random_state=7).trace_name.iloc[0]

raw = read_waveform(h5, eq_name)
x = preprocess(raw)
pd.DataFrame({
    "": ["shape", "dtype", "min", "max"],
    "raw waveform": [raw.shape, raw.dtype, f"{raw.min():.1f}", f"{raw.max():.1f}"],
    "model input (preprocessed)": [x.shape, x.dtype, f"{x.min():.3f}", f"{x.max():.3f}"],
}).set_index("")
""")

code("""
def plot_trace(ax_col, name, title, wave=None):
    meta = df.loc[df.trace_name == name].iloc[0]
    wave = read_waveform(h5, name) if wave is None else wave
    t = np.arange(config.N_SAMPLES) / config.SAMPLING_RATE
    for i, comp in enumerate(config.COMPONENTS):
        ax_col[i].plot(t, wave[:, i], lw=0.5, color="k")
        ax_col[i].set_ylabel(comp)
        if pd.notna(meta.p_arrival_sample):
            ax_col[i].axvline(meta.p_arrival_sample / 100, color="tab:blue", lw=1.2, label="P arrival")
            ax_col[i].axvline(meta.s_arrival_sample / 100, color="tab:red", lw=1.2, label="S arrival")
    ax_col[0].set_title(title, fontsize=10)
    ax_col[-1].set_xlabel("Time (s)")
    if pd.notna(meta.p_arrival_sample):
        ax_col[0].legend(loc="upper right", fontsize=8)

meta = df.loc[df.trace_name == eq_name].iloc[0]
fig, axes = plt.subplots(3, 2, figsize=(14, 7), sharex=True)
plot_trace(axes[:, 0], eq_name, f"Earthquake (label 1): M{meta.source_magnitude:.1f}, {meta.source_distance_km:.0f} km")
plot_trace(axes[:, 1], nz_name, "Noise (label 0)")
fig.tight_layout()
fig.savefig(config.FIGURES_DIR / "02_earthquake_vs_noise.png", dpi=150)
plt.show()
""")

code("""
# The same earthquake before and after preprocessing: the shape is kept, only the scale changes
fig, axes = plt.subplots(3, 2, figsize=(14, 7), sharex=True)
plot_trace(axes[:, 0], eq_name, "Raw waveform (sensor counts)")
plot_trace(axes[:, 1], eq_name, "Model input after preprocess (range -1 to 1)", wave=preprocess(raw))
fig.tight_layout()
fig.savefig(config.FIGURES_DIR / "02_raw_vs_preprocessed.png", dpi=150)
plt.show()
""")

code("""
# Six earthquakes of increasing magnitude, vertical component only
eqs = df[df.trace_category == "earthquake_local"]
bins = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 8)]
fig, axes = plt.subplots(len(bins), 1, figsize=(14, 12), sharex=True)
t = np.arange(config.N_SAMPLES) / config.SAMPLING_RATE
for ax, (lo, hi) in zip(axes, bins):
    m = eqs[(eqs.source_magnitude >= lo) & (eqs.source_magnitude < hi)].sample(1, random_state=3).iloc[0]
    ax.plot(t, preprocess(read_waveform(h5, m.trace_name))[:, 2], lw=0.5, color="k")
    ax.axvline(m.p_arrival_sample / 100, color="tab:blue", lw=1)
    ax.axvline(m.s_arrival_sample / 100, color="tab:red", lw=1)
    ax.set_title(f"M{m.source_magnitude:.1f}, {m.source_distance_km:.0f} km, S-P = {(m.s_arrival_sample - m.p_arrival_sample) / 100:.1f} s", fontsize=9, loc="left")
axes[-1].set_xlabel("Time (s)")
fig.suptitle("Vertical component (Z) of six earthquakes, blue = P, red = S")
fig.tight_layout()
fig.savefig(config.FIGURES_DIR / "02_magnitude_gallery.png", dpi=150)
plt.show()
""")

md("""
## 4. The split: ratio and method

Training on all 1.27 million traces is unnecessary for binary detection and would be slow.
We draw a **balanced subset** of 100,000 earthquakes and 100,000 noise traces, then split it **80 / 10 / 10**:

| Set | Role |
|---|---|
| **Train (80%)** | The model learns from these traces |
| **Validation (10%)** | Used during training to tune the model and the threshold, and to stop training before overfitting |
| **Test (10%)** | Used **once**, at the end, to report the final metrics |

Two precautions:
- **Balanced classes (50/50)**: on the full data (81% earthquakes), a model always answering "earthquake" would already score 81% accuracy.
- **Grouped by earthquake** (`source_id`): all traces of one event go to the same set, so the model is never tested on an earthquake it has seen through another station.

The split is saved once in `data/splits/split_v1.csv` and reused by all three models, so they are compared on exactly the same data.
""")

code("""
split = load_split()
order = ["train", "validation", "test"]
summary = (split.groupby("split")["label"].agg(traces="size", earthquakes="sum")
             .reindex(order)
             .assign(noise=lambda t: t.traces - t.earthquakes,
                     ratio=lambda t: (t.traces / len(split) * 100).round(1),
                     pct_earthquakes=lambda t: (t.earthquakes / t.traces * 100).round(1)))
events = {s: set(g.source_id.dropna()) for s, g in split.groupby("split")}
shared = len(events["train"] & events["test"]) + len(events["train"] & events["validation"]) + len(events["validation"] & events["test"])
print(f"Earthquakes shared between sets: {shared}")
summary
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
summary[["earthquakes", "noise"]].plot.bar(stacked=True, ax=axes[0], color=["tab:red", "tab:gray"], rot=0)
for i, (n, r) in enumerate(zip(summary.traces, summary.ratio)):
    axes[0].text(i, n, f"{n:,}\\n({r}%)", ha="center", va="bottom", fontsize=9)
axes[0].set(title="Train / validation / test split (80 / 10 / 10)", ylabel="Number of traces", ylim=(0, summary.traces.max() * 1.18))

for s, c in zip(order, ["tab:blue", "tab:orange", "tab:green"]):
    split.loc[(split.split == s) & (split.label == 1), "source_magnitude"].plot.hist(
        bins=50, ax=axes[1], density=True, histtype="step", lw=1.5, color=c, label=s)
axes[1].set(title="Magnitude distribution is the same in each set", xlabel="Magnitude", ylabel="Density")
axes[1].legend()
fig.tight_layout()
fig.savefig(config.FIGURES_DIR / "02_split.png", dpi=150)
plt.show()
""")

md("""
## 5. The output format: probability plus remark

Every model returns a **probability** between 0 and 1. It is compared with a **threshold** (0.5 by default,
it can be tuned on the validation set), and a remark is attached:

| Probability | Prediction | Remark |
|---|---|---|
| ≥ threshold | Earthquake | High probability of earthquake occurrence |
| < threshold | Noise | Low probability of earthquake occurrence |

Example with made-up probabilities (no model yet):
""")

code("""
pd.DataFrame([format_result(p) for p in [0.03, 0.31, 0.50, 0.77, 0.98]]).drop(columns="trace_name")
""")

md("""
## 6. Summary

| Question | Answer |
|---|---|
| Task | Binary classification: earthquake (1) or noise (0) |
| Output column | `trace_category` (`earthquake_local` → 1, `noise` → 0) |
| Input | Waveform from `merge.hdf5`, shape (6000, 3), preprocessed to [-1, 1] |
| Metadata columns as input | Never: they are empty for noise and would leak the label |
| Subset | 200,000 traces, 50% earthquakes / 50% noise |
| Split ratio | 80 / 10 / 10 (train / validation / test), grouped by earthquake |
| Model output | Probability + prediction + remark, threshold 0.5 |
""")

code("""
h5.close()
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", len(cells))
