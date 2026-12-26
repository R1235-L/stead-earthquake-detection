"""Picking improvement, step 2: which pick threshold for P and for S?

A phase is picked at the highest peak of its probability curve when that peak exceeds a threshold (0.3, the
PhaseNet default, used for both P and S so far). Far away the S curve often stays below 0.3 (no S in 12-15% of
distant or Mediterranean earthquakes, src/picking_diagnosis.py). A lower threshold recovers some of them, at
the risk of more wrong picks.

Runs Model 3 v3 once on the same 72,701 never-seen earthquakes as src/unseen_eval.py and keeps, for P and S,
the height and the position of the highest peak; any threshold can then be scored without running the model
again. A pick counts as correct within 0.5 s of the analyst pick; a pick farther away is a wrong pick.

Output:
- results/metrics/pick_peaks_v3.csv (one row per trace: peak height and sample of P and S)
- results/metrics/pick_threshold_sweep.csv (precision, recall, F1 per phase, threshold and case)
- results/figures/pick_threshold_sweep.png

Usage (from the project folder):
    python -m src.pick_threshold_eval            (runs the model, about 25 min on CPU)
    python -m src.pick_threshold_eval --score    (scores the saved peaks only)
"""
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, monitor, phase
from .data import FastReader, preprocess

PEAKS = config.METRICS_DIR / "pick_peaks_v3.csv"
THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
TOL_S = 0.5
BATCH = 256


def run():
    pred = pd.read_csv(config.METRICS_DIR / "unseen_v3_predictions.csv")
    reader, det = FastReader(), monitor.Detector()
    names = pred.trace_name.tolist()
    out = {k: [] for k in ["p_peak", "p_sample", "s_peak", "s_sample"]}
    t0 = time.time()
    for b in range(0, len(names), BATCH):
        x = np.stack([preprocess(reader.read(n), taper=True) for n in names[b:b + BATCH]])
        _, c = phase.predict(det.net, x)
        for k, ph in [(0, "p"), (1, "s")]:
            out[f"{ph}_peak"].append(c[:, k].max(axis=1))
            out[f"{ph}_sample"].append(c[:, k].argmax(axis=1))
        done = min(b + BATCH, len(names))
        if (b // BATCH) % 20 == 0 or done == len(names):
            el = time.time() - t0
            print(f"  {done:,}/{len(names):,}  {el / 60:.1f} min, about {el / done * (len(names) - done) / 60:.1f} min left", flush=True)
    keep = pred[["trace_name", "source_magnitude", "source_distance_km", "region", "true_p", "true_s"]].copy()
    for k, v in out.items():
        keep[k] = np.concatenate(v)
    keep.to_csv(PEAKS, index=False)


def _score(x, ph, thr):
    true = x[f"true_{ph}"].fillna(-1).values
    has_t = true >= 0
    has_p = x[f"{ph}_peak"].values >= thr
    ok = has_t & has_p & (np.abs(x[f"{ph}_sample"].values - true) / config.SAMPLING_RATE <= TOL_S)
    tp, fp, fn = ok.sum(), (has_p & ~ok).sum(), (has_t & ~ok).sum()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "no_pick": float((has_t & ~has_p).mean()), "wrong_pick": float((has_p & ~ok).sum() / max(has_p.sum(), 1))}


def score():
    d = pd.read_csv(PEAKS)
    cases = [("all", d), ("distance >= 150 km", d[d.source_distance_km >= 150]),
             ("Mediterranean", d[d.region.str.startswith("Mediterranean")]), ("M >= 5", d[d.source_magnitude >= 5])]
    rows = [{"phase": ph.upper(), "case": name, "threshold": t, "traces": len(x), **_score(x, ph, t)}
            for ph in ["p", "s"] for name, x in cases for t in THRESHOLDS]
    sw = pd.DataFrame(rows).round(4)
    sw.to_csv(config.METRICS_DIR / "pick_threshold_sweep.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, ph in zip(axes, ["P", "S"]):
        for (name, _), c in zip(cases, ["k", "tab:orange", "tab:blue", "tab:red"]):
            s = sw[(sw.phase == ph) & (sw.case == name)]
            ax.plot(s.threshold, s.f1, "o-", color=c, label=name)
        ax.axvline(phase.PICK_THRESHOLD, color="grey", ls=":", lw=1)
        ax.set_title(f"{ph} picking F1 (within {TOL_S} s) vs pick threshold (dotted: current 0.3)")
        ax.set_xlabel("pick threshold (peak height of the probability curve)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("F1")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "pick_threshold_sweep.png", dpi=130)
    plt.close(fig)
    pd.set_option("display.width", 200)
    print(sw.to_string(index=False))


if __name__ == "__main__":
    if "--score" not in sys.argv:
        run()
    score()
