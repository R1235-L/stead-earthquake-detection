"""Evaluation shared by the three models: metrics tables and figures.

Every model is evaluated by the same code, so their results can be compared directly.
Each function saves its output under results/metrics/ or results/figures/ with the
model name as prefix.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             log_loss, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

from . import config


def compute_metrics(y_true, y_prob, threshold=config.THRESHOLD):
    y_true = np.asarray(y_true)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1 - 1e-7)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "n": int(len(y_true)),
    }


def metrics_table(results):
    """results: {set_name: metrics dict}. Returns a readable table (sets as columns)."""
    return pd.DataFrame(results)


def save_metrics(model_name, results, extra=None):
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    table = metrics_table(results)
    table.to_csv(config.METRICS_DIR / f"{model_name}_metrics.csv")
    payload = {"model": model_name, "results": results, **(extra or {})}
    with open(config.METRICS_DIR / f"{model_name}_metrics.json", "w") as f:
        json.dump(payload, f, indent=2, default=float)
    return table


def _save(fig, model_name, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{model_name}_{name}.png", dpi=150, bbox_inches="tight")


def plot_confusion_matrix(model_name, m, title_suffix="test set"):
    cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    ax.imshow(cm, cmap="Blues")
    labels = [["True negative\n(noise kept as noise)", "False positive\n(false alarm)"],
              ["False negative\n(missed earthquake)", "True positive\n(earthquake detected)"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{cm[i, j] / cm[i].sum():.1%}\n{labels[i][j]}", ha="center",
                    va="center", fontsize=8.5, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Noise", "Earthquake"])
    ax.set_yticks([0, 1], ["Noise", "Earthquake"])
    ax.set(xlabel="Predicted class", ylabel="True class", title=f"{model_name}: confusion matrix ({title_suffix})")
    ax.grid(False)
    _save(fig, model_name, "confusion_matrix")
    return fig


def plot_roc_pr(model_name, y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(fpr, tpr, lw=2, label=f"ROC-AUC = {roc_auc_score(y_true, y_prob):.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
    axes[0].set(xlabel="False positive rate (false alarms)", ylabel="True positive rate (recall)", title="ROC curve")
    axes[1].plot(rec, prec, lw=2, label=f"PR-AUC = {average_precision_score(y_true, y_prob):.4f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve", ylim=(0.5, 1.01))
    for ax in axes:
        ax.legend(loc="lower right")
    fig.suptitle(f"{model_name} (test set)")
    fig.tight_layout()
    _save(fig, model_name, "roc_pr")
    return fig


def plot_threshold(model_name, y_true, y_prob, chosen=config.THRESHOLD):
    """Precision, recall and F1 for every threshold: used on the validation set to justify the threshold."""
    ths = np.linspace(0.01, 0.99, 99)
    rows = [compute_metrics(y_true, y_prob, t) for t in ths]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key in ["precision", "recall", "f1", "accuracy"]:
        ax.plot(ths, [r[key] for r in rows], lw=2, label=key)
    best = ths[int(np.argmax([r["f1"] for r in rows]))]
    ax.axvline(chosen, color="k", ls="--", lw=1, label=f"threshold used = {chosen}")
    ax.axvline(best, color="tab:red", ls=":", lw=1.5, label=f"best F1 at {best:.2f}")
    ax.set(xlabel="Decision threshold", ylabel="Score", title=f"{model_name}: metrics vs threshold (validation set)", ylim=(0.8, 1.005))
    ax.legend(loc="lower center", ncol=3, fontsize=8)
    _save(fig, model_name, "threshold")
    return fig, float(best)


def plot_probability_hist(model_name, y_true, y_prob, threshold=config.THRESHOLD):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, 1, 51)
    ax.hist(y_prob[y_true == 0], bins=bins, alpha=0.6, label="True noise", color="tab:gray")
    ax.hist(y_prob[y_true == 1], bins=bins, alpha=0.6, label="True earthquake", color="tab:red")
    ax.axvline(threshold, color="k", ls="--", lw=1, label=f"threshold {threshold}")
    ax.set_yscale("log")
    ax.set(xlabel="Predicted probability of earthquake", ylabel="Number of traces (log scale)",
           title=f"{model_name}: predicted probabilities (test set)")
    ax.legend()
    _save(fig, model_name, "probabilities")
    return fig


def error_analysis(model_name, test_df, y_prob, threshold=config.THRESHOLD):
    """Recall of earthquakes by magnitude and by distance: where does the model miss events?"""
    df = test_df.assign(prob=y_prob, pred=(y_prob >= threshold).astype(int))
    eq = df[df["label"] == 1]
    mag = eq.groupby(pd.cut(eq["source_magnitude"], [-1, 0.5, 1, 1.5, 2, 3, 4, 8]), observed=True)["pred"].agg(["mean", "size"])
    dist = eq.groupby(pd.cut(eq["source_distance_km"], [0, 10, 25, 50, 100, 150, 200, 350]), observed=True)["pred"].agg(["mean", "size"])
    mag.columns = dist.columns = ["recall", "n_earthquakes"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, t, name in [(axes[0], mag, "Magnitude"), (axes[1], dist, "Epicentral distance (km)")]:
        ax.bar(range(len(t)), t["recall"], color="tab:blue")
        ax.set_xticks(range(len(t)), [str(i) for i in t.index], rotation=30, fontsize=8)
        for i, (r, n) in enumerate(zip(t["recall"], t["n_earthquakes"])):
            ax.text(i, r, f"{r:.3f}\nn={n}", ha="center", va="bottom", fontsize=7.5)
        ax.set(xlabel=name, ylabel="Recall (share of earthquakes detected)", ylim=(min(0.8, t["recall"].min() - 0.05), 1.06))
    fig.suptitle(f"{model_name}: detection rate by magnitude and distance (test set)")
    fig.tight_layout()
    _save(fig, model_name, "error_analysis")
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat({"magnitude": mag, "distance_km": dist}).to_csv(config.METRICS_DIR / f"{model_name}_recall_by_group.csv")
    return fig, mag, dist
