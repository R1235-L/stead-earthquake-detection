"""Comparison of the three trained models on the same test set (split v3).

Every model is applied through its real-use path: original STEAD trace, float32 preprocessing
(with the edge taper for Model 3 only), then the model. Probabilities are cached, then the script
writes a comparison table and the comparison figures for the report.

Usage (from the project folder):
    python -m src.compare
"""
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve, roc_curve

from . import config, deep
from . import evaluate as ev
from .data import FastReader, load_split, preprocess
from .features import extract_features

MODELS = {
    "random_forest": "Model 1: Random Forest",
    "cnn1d": "Model 2: CNN 1D",
    "cnn_bilstm": "Model 3: CNN + BiLSTM",
    "cnn_bilstm_v2": "Model 3 v2: CNN + BiLSTM, realistic shifts",
}
COLORS = {"random_forest": "tab:green", "cnn1d": "tab:blue", "cnn_bilstm": "tab:red", "cnn_bilstm_v2": "tab:purple"}
CACHE = config.METRICS_DIR / "comparison_test_probabilities.npz"


def load_models():
    # joblib (pickle) is only used here on our own Random Forest file, trained in this project;
    # never load model files from an untrusted source this way
    import warnings
    warnings.filterwarnings("ignore")
    rf = joblib.load(config.MODELS_DIR / "random_forest.joblib")["model"]
    out = {"random_forest": (lambda b: rf.predict_proba(extract_features(b))[:, 1], False)}
    for name, cls in [("cnn1d", deep.CNN1D), ("cnn_bilstm", deep.CNNBiLSTM), ("cnn_bilstm_v2", deep.CNNBiLSTM)]:
        ck = torch.load(config.MODELS_DIR / f"{name}.pt", map_location="cpu", weights_only=True)
        m = cls()
        m.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
        m.eval()
        out[name] = ((lambda b, m=m: deep.predict_proba(m, b)), bool(ck.get("taper_seconds", 0)) if isinstance(ck, dict) else False)
    return out


def test_probabilities():
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=True)
        return d["names"], d["y"], {k: d[k] for k in MODELS}
    torch.set_num_threads(4)
    r = FastReader()
    s = load_split()
    t = s[s["split"] == "test"]
    order = np.argsort(t["trace_name"].map(r.offsets).values)
    names, y = t["trace_name"].values[order], t["label"].values[order]
    probs = {k: [] for k in MODELS}
    models = load_models()
    start = time.time()
    for i in range(0, len(names), 1000):
        raw = [r.read(n) for n in names[i:i + 1000]]
        plain = np.stack([preprocess(w) for w in raw])
        tapered = np.stack([preprocess(w, taper=True) for w in raw])
        for k, (fn, taper) in models.items():
            probs[k].append(fn(tapered if taper else plain))
        print(f"{min(i + 1000, len(names)):,}/{len(names):,} test traces ({time.time() - start:.0f} s)", flush=True)
    probs = {k: np.concatenate(v) for k, v in probs.items()}
    np.savez_compressed(CACHE, names=names, y=y, **probs)
    return names, y, probs


def main():
    names, y, probs = test_probabilities()
    s = load_split().set_index("trace_name").loc[names]

    rows = []
    for k, label in MODELS.items():
        m = ev.compute_metrics(y, probs[k])
        meta = json.load(open(config.METRICS_DIR / f"{k}_metrics.json"))
        cost = json.load(open(config.METRICS_DIR / f"{k}_cost.json"))
        val = meta["results"]["validation"]
        rows.append({"model": label, **{x: m[x] for x in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "log_loss"]},
                     "missed_earthquakes": m["FN"], "false_alarms": m["FP"],
                     "val_f1": val["f1"], "val_recall": val["recall"],
                     "parameters_or_trees": cost.get("n_parameters", cost.get("n_trees")),
                     "model_file_mb": cost["model_file_mb"]})
    table = pd.DataFrame(rows).set_index("model")

    rob = {"Model 1: Random Forest": (60, 64, 57, 201, 64, 136), "Model 2: CNN 1D": (6, 3, 7, 345, 62, 9)}
    for key in ["cnn_bilstm", "cnn_bilstm_v2"]:
        r3 = pd.read_csv(config.METRICS_DIR / f"{key}_edge_robustness.csv")
        rob[MODELS[key]] = tuple(int(v) for pair in zip(r3["missed earthquakes"], r3["false alarms"]) for v in pair)
    robust = pd.DataFrame(rob, index=["original: missed", "original: false alarms", "extra taper: missed",
                                      "extra taper: false alarms", "zero edges: missed", "zero edges: false alarms"]).T
    table = table.join(robust)
    table.to_csv(config.METRICS_DIR / "comparison.csv")
    print(table.T.to_string())

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3})

    # 1. Metrics side by side
    keys = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
    fig, ax = plt.subplots(figsize=(12, 5))
    w = 0.2
    for i, k in enumerate(MODELS):
        vals = [table.loc[MODELS[k], m] for m in keys]
        bars = ax.bar(np.arange(len(keys)) + (i - 1.5) * w, vals, w, label=MODELS[k], color=COLORS[k])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(np.arange(len(keys)), keys)
    ax.set(ylim=(0.975, 1.004), ylabel="Score (test set)", title="Test-set metrics of the three models (42,804 traces)")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "comparison_metrics.png", dpi=150); plt.close(fig)

    # 2. ROC and precision-recall curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for k in MODELS:
        fpr, tpr, _ = roc_curve(y, probs[k])
        pr, rc, _ = precision_recall_curve(y, probs[k])
        axes[0].plot(fpr, tpr, lw=2, color=COLORS[k], label=f"{MODELS[k]} (AUC {table.loc[MODELS[k], 'roc_auc']:.5f})")
        axes[1].plot(rc, pr, lw=2, color=COLORS[k], label=f"{MODELS[k]} (PR-AUC {table.loc[MODELS[k], 'pr_auc']:.5f})")
    axes[0].set(xscale="log", xlim=(1e-4, 1), ylim=(0.9, 1.001), xlabel="False positive rate (log scale)", ylabel="True positive rate (recall)", title="ROC curves (zoomed)")
    axes[1].set(xlim=(0.9, 1.001), ylim=(0.9, 1.001), xlabel="Recall", ylabel="Precision", title="Precision-recall curves (zoomed)")
    for a in axes:
        a.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "comparison_roc_pr.png", dpi=150); plt.close(fig)

    # 3. Errors on the test set
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(MODELS))
    for j, (col, lab, c) in enumerate([("missed_earthquakes", "Missed earthquakes (FN)", "tab:orange"), ("false_alarms", "False alarms (FP)", "tab:gray")]):
        vals = table[col].values
        bars = ax.bar(x + (j - 0.5) * 0.38, vals, 0.38, label=lab, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, str(int(v)), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [v.replace(', realistic shifts', '') for v in MODELS.values()], fontsize=8)
    ax.set(ylabel="Number of test traces", title="Errors on the test set (21,332 earthquakes, 21,472 noise)")
    ax.legend()
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "comparison_errors.png", dpi=150); plt.close(fig)

    # 4. Edge robustness
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    tests = ["original", "extra taper", "zero edges"]
    for a, kind in zip(axes, ["false alarms", "missed"]):
        for i, k in enumerate(MODELS):
            vals = [table.loc[MODELS[k], f"{t}: {kind}"] for t in tests]
            bars = a.bar(np.arange(3) + (i - 1.5) * 0.2, vals, 0.2, color=COLORS[k], label=MODELS[k])
            for b, v in zip(bars, vals):
                a.text(b.get_x() + b.get_width() / 2, v, str(int(v)), ha="center", va="bottom", fontsize=8)
        a.set_xticks(np.arange(3), ["original traces", "same 3 s taper\non all traces", "first and last 1 s\nset to zero"])
        a.set(ylabel=f"{kind.capitalize()} (out of 4,000)", title=f"Edge robustness check: {kind}")
        a.legend(fontsize=8)
    fig.suptitle("Do the models use the tapered edges of STEAD earthquake traces as a shortcut? (8,000 test traces)")
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "comparison_edge_robustness.png", dpi=150); plt.close(fig)

    # 5. Recall by distance and by magnitude
    eq = s[s["label"] == 1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for a, col, bins, lab in [(axes[0], "source_distance_km", [0, 10, 25, 50, 100, 150, 200, 350], "Epicentral distance (km)"),
                              (axes[1], "source_magnitude", [-1, 0.5, 1, 1.5, 2, 3, 4, 8], "Magnitude")]:
        groups = pd.cut(eq[col], bins)
        for k in MODELS:
            pred = pd.Series(probs[k][y == 1] >= config.THRESHOLD, index=eq.index)
            rec = pred.groupby(groups, observed=True).mean()
            a.plot(range(len(rec)), rec.values, "o-", color=COLORS[k], label=MODELS[k])
        a.set_xticks(range(len(rec)), [str(i) for i in rec.index], rotation=30, fontsize=8)
        a.set(xlabel=lab, ylabel="Recall (share of earthquakes detected)", ylim=(0.95, 1.002))
        a.legend(fontsize=8)
    fig.suptitle("Where do the models miss earthquakes? (test set)")
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "comparison_recall_by_group.png", dpi=150); plt.close(fig)
    print("figures saved")


if __name__ == "__main__":
    main()
