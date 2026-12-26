import json, sys

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# 03 · Model 1: Random Forest

**Task:** binary classification, earthquake (1) or noise (0), from a 60 s three-component waveform.
**Data:** cleaned balanced split `split_v3.csv` (428,886 traces, 80 / 10 / 10, grouped by earthquake), read from the compact dataset built by notebook 04. The three models use exactly the same data.
**Preprocessing:** mean removed, **band-pass 1-45 Hz** (for real stations), scaled to [-1, 1]. Same function for every model.

A Random Forest is a set of decision trees that vote. It cannot read the 18,000 raw values of a trace,
so each trace is first summarized by **45 hand-crafted features**.

### How to run this notebook (interactive mode)
Open it on Kaggle with **Edit**, set `START = True` in the start-switch cell, check that the two inputs are attached (`stead-internship-code` and the output of `STEAD 04 Compact Dataset`),
then run the cells **one by one** with Shift+Enter and read the output of each step before going on.
Progress messages and charts appear live under each cell.

**Steps**
1. Feature extraction (cached: running it again is instant)
2. Choosing the tree size on the validation set
3. Training round by round, with live train / validation curves (the Random Forest equivalent of epochs)
4. Learning curve: does more data help?
5. Decision threshold (validation set)
6. Final evaluation on the test set, used once
7. Error analysis and feature importance
8. Saving the model
""")

code("""
import os, sys, glob, time, json
from pathlib import Path

if os.path.exists("/kaggle/input"):
    PROJECT = Path(glob.glob("/kaggle/input/**/src/config.py", recursive=True)[0]).parents[1]
else:
    PROJECT = Path(os.environ.get("STEAD_PROJECT_DIR", Path.cwd().parent))
sys.path.insert(0, str(PROJECT))

import h5py, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import clear_output, display
from sklearn.ensemble import RandomForestClassifier

from src import config
from src import compact
from src.features import extract_features, feature_names
from src import evaluate as ev

MODEL = "random_forest"
SMOKE = int(os.environ.get("SMOKE", 0))   # > 0: quick local test on a few thousand traces
for d in (config.FIGURES_DIR, config.METRICS_DIR, config.MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})
RUN_START = time.time()

def log(msg):
    # Timestamped progress message
    print(f"[{time.strftime('%H:%M:%S')} | +{(time.time() - RUN_START) / 60:5.1f} min] {msg}", flush=True)

log(f"Ready | Kaggle: {config.ON_KAGGLE} | band-pass {config.BANDPASS_HZ} Hz | smoke test: {SMOKE}")
""")

md("""
## Start switch

Kaggle runs a notebook automatically in the background when it is uploaded. Training must be run by hand,
so this switch stops any automatic run here. **In the Kaggle editor, change `START = False` to `START = True`,
then run this cell and the next ones one by one.**
""")

code("""
START = False   # <- set to True in the Kaggle editor to begin training
if config.ON_KAGGLE and not START:
    raise RuntimeError("Training is run by hand: set START = True in this cell, then run the cells one by one.")
log("Start switch on: go ahead, run the next cells one by one")
""")

md("""
## 0. Data

The traces come from the compact dataset (notebook 04): already preprocessed (band-pass 1-45 Hz, scaled
to [-1, 1]) and stored as float16. Each set is a memory-mapped array: it is read from disk as needed.
""")

code("""
COMPACT_DIR = compact.find_compact_dir()
data, meta = {}, {}
for s in ["train", "validation", "test"]:
    data[s], meta[s] = compact.load(s, COMPACT_DIR)
    if SMOKE:
        meta[s] = meta[s].iloc[:SMOKE]
log(f"Compact dataset: {COMPACT_DIR}")
pd.DataFrame({s: {"traces": len(meta[s]), "earthquakes": int(meta[s].label.sum()),
                  "noise": int((meta[s].label == 0).sum()), "array shape": str(data[s].shape)} for s in meta}).T
""")

md("""
## 1. Feature extraction

Each preprocessed trace becomes 45 numbers:

| Feature (per component E, N, Z) | What it captures |
|---|---|
| std, kurtosis, skewness, crest factor | Shape of the amplitude distribution: an earthquake is impulsive (high kurtosis and crest factor), noise is more uniform |
| zero-crossing rate | How fast the signal oscillates |
| energy share in 0-1, 1-2, 2-5, 5-10, 10-20, 20-50 Hz | Where the energy sits in frequency (the 0-1 Hz share is now near zero because of the filter) |
| dominant frequency | The strongest frequency |
| STA/LTA max | Classic seismic trigger: 1 s over 10 s average energy |
| energy concentration | Share of the total energy inside the strongest 5 s window |
| **3 cross-component correlations** | How E, N and Z move together |

This is the longest step (it reads the 15 GB compact dataset). The result is saved, so running the cell again is instant.
""")

code("""
CACHE = config.OUTPUT_DIR / f"features_rf_{config.SPLIT_PATH.stem}_bp{int(config.BANDPASS_HZ[0])}-{int(config.BANDPASS_HZ[1])}{'_smoke' if SMOKE else ''}.npz"

def build_features(X_set, n, set_name, batch_size=4000):
    feats = np.empty((n, 45), dtype=np.float32)
    t = time.time()
    for i in range(0, n, batch_size):
        j = min(i + batch_size, n)
        feats[i:j] = extract_features(np.asarray(X_set[i:j], dtype=np.float32))
        speed = j / (time.time() - t)
        log(f"features {set_name:10s} {j:>7,}/{n:,} ({j / n:4.0%}) | {speed:,.0f} traces/s "
            f"| remaining ~{(n - j) / speed / 60:.1f} min")
    return feats

X, y = {}, {}
if CACHE.exists():
    data = np.load(CACHE)
    for s in ["train", "validation", "test"]:
        X[s], y[s] = data[f"X_{s}"], data[f"y_{s}"]
    log(f"Features loaded from cache {CACHE.name}")
else:
    for s in ["train", "validation", "test"]:
        X[s] = build_features(data[s], len(meta[s]), s)
        y[s] = meta[s]["label"].values
    np.savez_compressed(CACHE, **{f"X_{s}": X[s] for s in X}, **{f"y_{s}": y[s] for s in y})
    log(f"Features saved to {CACHE.name}")
FEATURE_NAMES = feature_names()
pd.DataFrame(X["train"][:5], columns=FEATURE_NAMES).T.head(16)
""")

md("""
## 2. Choosing the tree size on the validation set

`min_samples_leaf` is the minimum number of traces allowed in a leaf of a tree. Small values let trees
memorize details (risk of overfitting, very large model); large values make them generalize more.
Three values are compared with 100 trees each, on the **validation** set. The test set is not touched.
""")

code("""
rows = []
for leaf in [2, 5, 10]:
    t = time.time()
    rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=leaf, max_features="sqrt",
                                n_jobs=-1, random_state=config.SEED).fit(X["train"], y["train"])
    tr = ev.compute_metrics(y["train"], rf.predict_proba(X["train"])[:, 1])
    va = ev.compute_metrics(y["validation"], rf.predict_proba(X["validation"])[:, 1])
    rows.append({"min_samples_leaf": leaf, "train_f1": tr["f1"], "val_f1": va["f1"], "val_recall": va["recall"],
                 "val_roc_auc": va["roc_auc"], "gap_train_val": tr["f1"] - va["f1"], "fit_seconds": round(time.time() - t, 1)})
    log(f"min_samples_leaf={leaf:2d} | train F1 {tr['f1']:.4f} | validation F1 {va['f1']:.4f} | gap {tr['f1'] - va['f1']:.4f}")
selection = pd.DataFrame(rows)
selection.to_csv(config.METRICS_DIR / f"{MODEL}_model_selection.csv", index=False)
BEST_LEAF = int(selection.loc[selection["val_f1"].idxmax(), "min_samples_leaf"])
log(f"Selected min_samples_leaf = {BEST_LEAF} (best validation F1)")
selection.round(4)
""")

md("""
## 3. Training round by round (the Random Forest equivalent of epochs)

A neural network improves its weights a little at each **epoch**. A Random Forest has no epochs: each tree
is built once, in a single pass. The closest equivalent is to grow the forest **round by round**:
each round adds 30 trees, then train and validation scores are measured. The chart below updates live
after every round.

How to read it:
- both curves improve, then flatten: adding trees stops helping
- a large, lasting gap between train and validation means overfitting
""")

code("""
ROUNDS, TREES_PER_ROUND = 10, 30
rf = RandomForestClassifier(n_estimators=0, warm_start=True, min_samples_leaf=BEST_LEAF, max_features="sqrt",
                            n_jobs=-1, random_state=config.SEED)
history = []
for r in range(1, ROUNDS + 1):
    t = time.time()
    rf.n_estimators += TREES_PER_ROUND
    rf.fit(X["train"], y["train"])
    tr = ev.compute_metrics(y["train"], rf.predict_proba(X["train"])[:, 1])
    va = ev.compute_metrics(y["validation"], rf.predict_proba(X["validation"])[:, 1])
    history.append({"round": r, "trees": rf.n_estimators, "seconds": round(time.time() - t, 1),
                    **{f"train_{k}": tr[k] for k in ["log_loss", "accuracy", "f1", "roc_auc"]},
                    **{f"val_{k}": va[k] for k in ["log_loss", "accuracy", "f1", "roc_auc"]}})
    h = pd.DataFrame(history)

    clear_output(wait=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, k, title in zip(axes, ["log_loss", "accuracy", "f1"], ["Loss (lower is better)", "Accuracy", "F1-score"]):
        ax.plot(h.trees, h[f"train_{k}"], "o-", label="train")
        ax.plot(h.trees, h[f"val_{k}"], "o-", label="validation")
        ax.set(xlabel="Number of trees", title=title)
        ax.legend()
    fig.suptitle(f"Random Forest training, round {r}/{ROUNDS}")
    fig.tight_layout()
    plt.show()
    log(f"round {r:2d}/{ROUNDS} | {rf.n_estimators} trees | {history[-1]['seconds']:.0f} s | "
        f"train loss {tr['log_loss']:.4f} acc {tr['accuracy']:.4f} F1 {tr['f1']:.4f} | "
        f"val loss {va['log_loss']:.4f} acc {va['accuracy']:.4f} F1 {va['f1']:.4f} AUC {va['roc_auc']:.4f}")
    display(h[["round", "trees", "train_log_loss", "val_log_loss", "train_f1", "val_f1", "val_roc_auc"]].round(4))

best = rf
h.to_csv(config.METRICS_DIR / f"{MODEL}_training_rounds.csv", index=False)
fig.savefig(config.FIGURES_DIR / f"{MODEL}_training_rounds.png", dpi=150, bbox_inches="tight")
""")

md("""
## 4. Learning curve: does more data help?

The same model is trained on growing parts of the training set (5,000 traces up to all of it) and scored on
the full validation set. The chart updates live after each size.

How to read it:
- validation still rising at the right end: more data would help
- validation flat: the model has reached its limit with these features
- the gap between train and validation should shrink as data grows
""")

code("""
sizes = [s for s in [5_000, 10_000, 20_000, 40_000, 80_000, 160_000] if s < len(y["train"])] + [len(y["train"])]
rng = np.random.default_rng(config.SEED)
perm = rng.permutation(len(y["train"]))
lc = []
for n in sizes:
    idx = perm[:n]
    m = RandomForestClassifier(n_estimators=100, min_samples_leaf=BEST_LEAF, max_features="sqrt",
                               n_jobs=-1, random_state=config.SEED).fit(X["train"][idx], y["train"][idx])
    tr = ev.compute_metrics(y["train"][idx], m.predict_proba(X["train"][idx])[:, 1])
    va = ev.compute_metrics(y["validation"], m.predict_proba(X["validation"])[:, 1])
    lc.append({"train_size": n, "train_f1": tr["f1"], "val_f1": va["f1"], "val_roc_auc": va["roc_auc"]})
    l = pd.DataFrame(lc)
    clear_output(wait=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(l.train_size, l.train_f1, "o-", label="train")
    ax.plot(l.train_size, l.val_f1, "o-", label="validation")
    ax.set(xscale="log", xlabel="Number of training traces", ylabel="F1-score", title="Random Forest: learning curve")
    ax.legend()
    plt.show()
    log(f"train size {n:>7,} | train F1 {tr['f1']:.4f} | validation F1 {va['f1']:.4f}")
    display(l.round(4))
l.to_csv(config.METRICS_DIR / f"{MODEL}_learning_curve.csv", index=False)
fig.savefig(config.FIGURES_DIR / f"{MODEL}_learning_curve.png", dpi=150, bbox_inches="tight")
""")

md("""
## 5. Decision threshold (validation set)

The model gives a probability; the threshold turns it into a decision and a remark.
This chart shows precision, recall and F1 for every threshold on the validation set.
""")

code("""
p_val = best.predict_proba(X["validation"])[:, 1]
fig, best_threshold = ev.plot_threshold(MODEL, y["validation"], p_val)
plt.show()
log(f"Threshold giving the best validation F1: {best_threshold:.2f} (threshold used: {config.THRESHOLD})")
""")

md("""
## 6. Final evaluation on the test set

The test set is used **once**, with the settings chosen above. Train and validation scores are shown next
to it: a large gap between train and test would reveal overfitting.
""")

code("""
p_test = best.predict_proba(X["test"])[:, 1]
results = {
    "train": ev.compute_metrics(y["train"], best.predict_proba(X["train"])[:, 1]),
    "validation": ev.compute_metrics(y["validation"], p_val),
    "test": ev.compute_metrics(y["test"], p_test),
}
table = ev.save_metrics(MODEL, results, extra={
    "min_samples_leaf": BEST_LEAF, "n_estimators": best.n_estimators,
    "bandpass_hz": config.BANDPASS_HZ, "best_validation_threshold": best_threshold, "smoke": SMOKE})
for s in ["train", "validation", "test"]:
    m = results[s]
    log(f"{s:10s} acc {m['accuracy']:.4f} | precision {m['precision']:.4f} | recall {m['recall']:.4f} | "
        f"F1 {m['f1']:.4f} | AUC {m['roc_auc']:.4f} | TP {m['TP']} TN {m['TN']} FP {m['FP']} FN {m['FN']}")
table.loc[["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "log_loss",
           "TP", "TN", "FP", "FN", "n"]].round(4)
""")

code("""
ev.plot_confusion_matrix(MODEL, results["test"]); plt.show()
ev.plot_roc_pr(MODEL, y["test"], p_test); plt.show()
ev.plot_probability_hist(MODEL, y["test"], p_test); plt.show()
""")

md("""
## 7. Error analysis and feature importance

Which earthquakes does the model miss? Magnitude and distance were never given to the model,
but they help explain its errors.
""")

code("""
test_df = meta["test"].reset_index(drop=True)
fig, mag, dist = ev.error_analysis(MODEL, test_df, p_test)
plt.show()
display(mag.round(4)); display(dist.round(4))
""")

code("""
imp = pd.Series(best.feature_importances_, index=FEATURE_NAMES).sort_values()
imp.to_csv(config.METRICS_DIR / f"{MODEL}_feature_importance.csv")
fig, ax = plt.subplots(figsize=(8, 7))
imp.tail(20).plot.barh(ax=ax, color="tab:green")
ax.set(xlabel="Importance (mean decrease in impurity)", title="Random Forest: 20 most important features")
fig.tight_layout()
fig.savefig(config.FIGURES_DIR / f"{MODEL}_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
## 8. Saving the model

The model is saved with its settings. Prediction on new traces (STEAD traces outside the split, then real
station data) is done afterwards with `src/predict.py`, which applies exactly the same preprocessing.
""")

code("""
def rf_predict_proba(batch):
    return best.predict_proba(extract_features(batch))[:, 1]

model_path = config.MODELS_DIR / f"{MODEL}.joblib"
joblib.dump({"model": best, "feature_names": FEATURE_NAMES, "min_samples_leaf": BEST_LEAF,
             "threshold": config.THRESHOLD, "bandpass_hz": config.BANDPASS_HZ}, model_path, compress=3)
size_mb = model_path.stat().st_size / 1e6

sample = np.asarray(data["test"][:1000], dtype=np.float32)
t = time.time(); rf_predict_proba(sample); ms_per_trace = (time.time() - t) / len(sample) * 1000
info = {"model_file_mb": round(size_mb, 2), "inference_ms_per_trace": round(ms_per_trace, 3),
        "train_seconds_total": float(h.seconds.sum()), "n_trees": best.n_estimators, "n_features": len(FEATURE_NAMES)}
json.dump(info, open(config.METRICS_DIR / f"{MODEL}_cost.json", "w"), indent=2)
log(f"Model saved: {size_mb:.1f} MB | {ms_per_trace:.2f} ms per trace")
info
""")

md("""
## Packing the results

Packs the model, figures and tables into one zip: download it from the **Output** panel (right side, `/kaggle/working`).
""")

code("""
import shutil
export = config.OUTPUT_DIR / "export"
shutil.rmtree(export, ignore_errors=True)
for sub in ["results/figures", "results/metrics", "models"]:
    (export / sub).mkdir(parents=True, exist_ok=True)
for f in config.FIGURES_DIR.glob(f"{MODEL}_*"):
    shutil.copy2(f, export / "results/figures" / f.name)
for f in config.METRICS_DIR.glob(f"{MODEL}_*"):
    shutil.copy2(f, export / "results/metrics" / f.name)
shutil.copy2(model_path, export / "models" / model_path.name)
zip_path = shutil.make_archive(str(config.OUTPUT_DIR / f"{MODEL}_results"), "zip", export)
log(f"Packed {zip_path} ({Path(zip_path).stat().st_size / 1e6:.1f} MB): download it from the Output panel")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", len(cells))
