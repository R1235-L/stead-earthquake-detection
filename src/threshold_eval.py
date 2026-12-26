"""Is 0.5 the right decision threshold for Model 3 v3 on real stations?

Uses the saved v3 predictions on the real KOERI windows (results/metrics/real/real_predictions_v3.csv,
from src/real_eval_phase.py): 937 earthquakes in a standard window (P early) and in a shifted window
(P late), and 970 noise windows. No new inference.

Output:
- results/metrics/real/real_threshold_sweep_v3.csv: recall and false alarms for each threshold
- results/metrics/real/real_missed_v3.csv: missed earthquakes (standard window, threshold 0.5) by SNR,
  magnitude and distance
- results/figures/real/real_threshold_sweep_v3.png

Usage (from the project folder):
    python -m src.threshold_eval
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

OUT = config.METRICS_DIR / "real"
FIG = config.FIGURES_DIR / "real"
COL = "p_cnn_bilstm_phase"
THRESHOLDS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def main():
    d = pd.read_csv(OUT / "real_predictions_v3.csv")
    noise = d[d.label == 0][COL]
    rows = []
    for t in THRESHOLDS:
        row = {"threshold": t, "false_alarms": int((noise >= t).sum()), "noise_windows": len(noise)}
        for w in ["standard", "shifted"]:
            e = d[(d.label == 1) & (d.window == w)][COL]
            row[f"recall_{w}"] = round(float((e >= t).mean()), 4)
            row[f"found_{w}"] = int((e >= t).sum())
        rows.append(row)
    sweep = pd.DataFrame(rows)
    sweep.to_csv(OUT / "real_threshold_sweep_v3.csv", index=False)

    e = d[(d.label == 1) & (d.window == "standard")].copy()
    e["missed"] = e[COL] < config.THRESHOLD
    parts = []
    for col, edges in [("snr_db", [-50, 0, 5, 10, 20, 100]), ("magnitude", [0, 2.5, 3, 4, 9]),
                       ("distance_km", [0, 50, 100, 200, 1000])]:
        g = e.groupby(pd.cut(e[col], edges), observed=True).missed.agg(["size", "sum"]).reset_index()
        g.columns = ["group", "earthquakes", "missed"]
        g.insert(0, "by", col)
        g["group"] = g.group.astype(str)
        g["recall"] = (1 - g.missed / g.earthquakes).round(4)
        parts.append(g)
    missed = pd.concat(parts)
    missed.to_csv(OUT / "real_missed_v3.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for w, c in [("standard", "tab:blue"), ("shifted", "tab:orange")]:
        ax.plot(sweep.false_alarms, sweep[f"recall_{w}"], "o-", color=c, label=f"{w} windows")
        for _, r in sweep.iterrows():
            if r.threshold in (0.05, 0.1, 0.3, 0.5, 0.9):
                ax.annotate(f"{r.threshold:g}", (r.false_alarms, r[f"recall_{w}"]), textcoords="offset points",
                            xytext=(4, -10 if w == "shifted" else 5), fontsize=8, color=c)
    ax.set_xlabel(f"false alarms out of {len(noise)} real noise windows")
    ax.set_ylabel("recall (real earthquakes found)")
    ax.set_title("Model 3 v3 on real KOERI windows: effect of the threshold (labels = threshold)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "real_threshold_sweep_v3.png", dpi=130)
    print(sweep.to_string(index=False))
    print(missed.to_string(index=False))


if __name__ == "__main__":
    main()
