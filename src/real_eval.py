"""Evaluation of the three models on the real KOERI test set (src/realdata.py).

Two scenarios, each with the same noise windows:
- "standard": P arrival 5-9 s into the window, as in STEAD
- "shifted": P arrival 15-40 s into the window, as on a continuous station

Reference: the classic STA/LTA trigger (1 s / 10 s on the vertical component), used in seismology for
decades. Every window also gets the probability and the remark of each model.

Usage (from the project folder):
    python -m src.real_eval
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from . import config, deep
from . import evaluate as ev
from .data import preprocess
from .features import extract_features
from .predict import remark_for
from .realdata import REAL_DIR

MODELS = {"random_forest": "Model 1: Random Forest", "cnn1d": "Model 2: CNN 1D", "cnn_bilstm": "Model 3: CNN + BiLSTM", "cnn_bilstm_v2": "Model 3 v2: CNN + BiLSTM, realistic shifts"}
COLORS = {"random_forest": "tab:green", "cnn1d": "tab:blue", "cnn_bilstm": "tab:red", "cnn_bilstm_v2": "tab:purple", "sta_lta": "tab:gray"}
OUT = config.METRICS_DIR / "real"
FIG = config.FIGURES_DIR / "real"


def scores(X):
    """Probability of each model, plus the STA/LTA score, for raw windows X (n, 6000, 3)."""
    warnings.filterwarnings("ignore")
    plain = np.stack([preprocess(w) for w in X])
    tapered = np.stack([preprocess(w, taper=True) for w in X])
    # joblib (pickle) only on our own Random Forest file, trained in this project
    rf = joblib.load(config.MODELS_DIR / "random_forest.joblib")["model"]
    feats = extract_features(plain)
    out = {"random_forest": rf.predict_proba(feats)[:, 1]}
    for name, cls in [("cnn1d", deep.CNN1D), ("cnn_bilstm", deep.CNNBiLSTM), ("cnn_bilstm_v2", deep.CNNBiLSTM)]:
        ck = torch.load(config.MODELS_DIR / f"{name}.pt", map_location="cpu", weights_only=True)
        m = cls()
        m.load_state_dict(ck["state_dict"])
        taper = bool(ck.get("taper_seconds", 0))
        x = tapered if taper else plain
        out[name] = np.concatenate([deep.predict_proba(m, x[i:i + 500]) for i in range(0, len(x), 500)])
    names = __import__("src.features", fromlist=["feature_names"]).feature_names()
    out["sta_lta"] = feats[:, names.index("Z_sta_lta_max")]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    X = np.load(REAL_DIR / "windows_X.npy")
    meta = pd.read_csv(REAL_DIR / "windows_meta.csv")
    s = scores(X)
    for k, v in s.items():
        meta[f"p_{k}"] = v
    for k in MODELS:
        meta[f"remark_{k}"] = [remark_for(p) for p in meta[f"p_{k}"]]
    meta.to_csv(OUT / "real_predictions.csv", index=False)

    rows = []
    for scen in ["standard", "shifted"]:
        sub = meta[meta.window.isin([scen, "noise"])]
        y = sub.label.values
        for k, label in MODELS.items():
            m = ev.compute_metrics(y, sub[f"p_{k}"].values)
            rows.append({"scenario": scen, "model": label, **{x: m[x] for x in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "TP", "TN", "FP", "FN", "n"]}})
        rows.append({"scenario": scen, "model": "Classic STA/LTA (reference)", "roc_auc": roc_auc_score(y, sub["p_sta_lta"].values), "n": len(sub)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "real_metrics.csv", index=False)
    print(table.round(4).to_string(index=False))

    # Recall by SNR, magnitude and distance (shifted and standard earthquake windows)
    eq = meta[meta.label == 1].copy()
    groups = {"snr_db": [-50, 0, 5, 10, 20, 100], "magnitude": [2.4, 2.75, 3.0, 3.5, 4.0, 6], "distance_km": [0, 50, 100, 150, 200]}
    by = []
    for col, bins in groups.items():
        g = pd.cut(eq[col], bins)
        for scen in ["standard", "shifted"]:
            e = eq[eq.window == scen]
            gg = pd.cut(e[col], bins)
            for k in MODELS:
                rec = (e[f"p_{k}"] >= config.THRESHOLD).groupby(gg, observed=True).agg(["mean", "size"])
                for idx, r in rec.iterrows():
                    by.append({"group": col, "bin": str(idx), "scenario": scen, "model": MODELS[k], "recall": r["mean"], "n": r["size"]})
    by = pd.DataFrame(by)
    by.to_csv(OUT / "real_recall_by_group.csv", index=False)

    # Figures
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, scen in zip(axes, ["standard", "shifted"]):
        sub = meta[meta.window.isin([scen, "noise"])]
        y = sub.label.values
        for k in list(MODELS) + ["sta_lta"]:
            fpr, tpr, _ = roc_curve(y, sub[f"p_{k}"].values)
            name = MODELS.get(k, "Classic STA/LTA")
            ax.plot(fpr, tpr, lw=2 if k != "sta_lta" else 1.5, ls="-" if k != "sta_lta" else "--", color=COLORS[k],
                    label=f"{name} (AUC {roc_auc_score(y, sub[f'p_{k}'].values):.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)",
               title=f"Real KOERI data, {scen} windows (P at {'5-9' if scen == 'standard' else '15-40'} s)")
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "real_roc.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    keys = ["recall", "specificity", "f1"]
    for ax, scen in zip(axes, ["standard", "shifted"]):
        t = table[(table.scenario == scen) & table.model.isin(MODELS.values())]
        for i, k in enumerate(MODELS):
            vals = t[t.model == MODELS[k]][keys].values[0]
            bars = ax.bar(np.arange(3) + (i - 1.5) * 0.2, vals, 0.2, color=COLORS[k], label=MODELS[k])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(np.arange(3), keys)
        ax.set(ylim=(0, 1.08), title=f"Real data, {scen} windows (threshold 0.5)")
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "real_metrics.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for ax, col in zip(axes, groups):
        t = by[(by.group == col) & (by.scenario == "shifted")]
        for k in MODELS:
            tt = t[t.model == MODELS[k]]
            ax.plot(range(len(tt)), tt.recall.values, "o-", color=COLORS[k], label=MODELS[k])
        ax.set_xticks(range(len(tt)), [f"{b}\nn={n}" for b, n in zip(tt.bin, tt.n)], fontsize=7)
        ax.set(xlabel=col, ylabel="Recall", ylim=(0, 1.05), title=f"Recall by {col} (shifted windows)")
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "real_recall_by_group.png", dpi=150); plt.close(fig)
    print("saved", OUT, FIG)


if __name__ == "__main__":
    main()
