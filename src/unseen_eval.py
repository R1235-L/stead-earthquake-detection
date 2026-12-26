"""Model 3 v3 on STEAD earthquakes it has never seen, to measure its weak points instead of guessing them.

Pool: UNSEEN traces (data/classification/unseen.csv) whose earthquake has no recording in TRAIN or
VALIDATION (event_seen_in_training = False): the model has seen neither the trace nor the event.
Evaluated:
- every hard case of that pool: magnitude >= 4, distance > 150 km, mean SNR < 10 dB;
- a random sample of 20,000 traces of the same pool (the "typical" recall, unbiased by the hard-case selection);
- the 21,472 noise traces of TEST, for false alarms per instrument type (UNSEEN holds no noise). STEAD has
  no accelerometer (HN) earthquake, so HN noise could be a shortcut: false alarms per instrument check it.

Same path as the app: preprocess with the 3 s taper, threshold 0.5, P and S picked at the curve peak above
0.3, correct within 0.5 s of the analyst pick (src/phase.py).

Output:
- results/metrics/unseen_v3_predictions.csv (one row per trace)
- results/metrics/unseen_v3_by_group.csv (recall and picking per magnitude, distance, SNR, region, instrument)
- results/metrics/unseen_v3_noise_by_instrument.csv
- results/figures/unseen_v3_recall.png

Usage (from the project folder):
    python -m src.unseen_eval
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, monitor, phase
from .data import FastReader, preprocess

CLS = config.PROJECT_DIR / "data" / "classification"
N_RANDOM = 20000
BATCH = 256
BINS = {
    "magnitude": ([-10, 1, 2, 3, 4, 5, 10], ["< 1", "1-2", "2-3", "3-4", "4-5", ">= 5"]),
    "distance_km": ([-1, 50, 100, 150, 250, 1000], ["< 50", "50-100", "100-150", "150-250", ">= 250"]),
    "snr_db": ([-100, 5, 10, 20, 40, 1000], ["< 5", "5-10", "10-20", "20-40", ">= 40"]),
}


def region(lat, lon):
    """Coarse region of the earthquake from its epicentre."""
    if -170 <= lon <= -50 and lat >= 10:
        return "North America"
    if -10 <= lon <= 50 and 28 <= lat <= 50:
        return "Mediterranean / Middle East"
    if -10 <= lon <= 45 and lat > 50:
        return "Northern Europe"
    return "Other"


def run(names, reader, det):
    probs, pp, ps = [], [], []
    t0 = time.time()
    for b in range(0, len(names), BATCH):
        x = np.stack([preprocess(reader.read(n), taper=True) for n in names[b:b + BATCH]])
        d, c = phase.predict(det.net, x)
        probs.append(d)
        pp.append(phase.picks(c[:, 0]))
        ps.append(phase.picks(c[:, 1]))
        done = min(b + BATCH, len(names))
        if (b // BATCH) % 20 == 0 or done == len(names):
            el = time.time() - t0
            print(f"  {done:,}/{len(names):,}  {el / 60:.1f} min, about {el / done * (len(names) - done) / 60:.1f} min left", flush=True)
    return np.concatenate(probs), np.concatenate(pp), np.concatenate(ps)


def summarize(df, col):
    rows = []
    for g, sub in df.groupby(col, observed=True):
        tp = np.where(sub.true_p.isna(), -1, sub.true_p)
        ts = np.where(sub.true_s.isna(), -1, sub.true_s)
        mp, ms = phase.pick_metrics(sub.pick_p, tp), phase.pick_metrics(sub.pick_s, ts)
        rows.append({"by": col, "group": str(g), "traces": len(sub), "recall": round(sub.detected.mean(), 4),
                     "missed": int((~sub.detected).sum()), "mean_probability": round(sub.probability.mean(), 4),
                     "P_f1": round(mp["f1"], 4), "P_mae_s": round(mp["mae_s"], 3),
                     "S_f1": round(ms["f1"], 4), "S_mae_s": round(ms["mae_s"], 3)})
    return rows


def plot(by=None):
    """Top row: detection recall; bottom row: P and S picking F1 (correct within 0.5 s of the analyst)."""
    by = pd.read_csv(config.METRICS_DIR / "unseen_v3_by_group.csv") if by is None else by
    cols = [("magnitude", "Magnitude"), ("distance_km", "Distance (km)"), ("snr_db", "Mean SNR (dB)"), ("region", "Region")]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.5), sharey="row")
    base = by[by.by == "all"].iloc[0]
    for k, (col, title) in enumerate(cols):
        s = by[by.by == col]
        x = np.arange(len(s))
        ax = axes[0, k]
        bars = ax.bar(x, s.recall, color="tab:blue")
        ax.bar_label(bars, labels=[f"{r:.3f}\n(n={n:,})" for r, n in zip(s.recall, s.traces)], fontsize=7)
        ax.axhline(base.recall, color="tab:green", ls="--", lw=1, label=f"typical {base.recall:.3f}")
        ax.set_title(f"Detection: {title}")
        ax = axes[1, k]
        for off, key, c in [(-0.2, "P_f1", "tab:red"), (0.2, "S_f1", "tab:purple")]:
            b = ax.bar(x + off, s[key], 0.4, color=c, label=key.replace("_f1", " picking F1"))
            ax.bar_label(b, labels=[f"{v:.2f}" for v in s[key]], fontsize=7)
        ax.set_title(f"P and S picking: {title}")
        for ax in axes[:, k]:
            ax.set_xticks(x, s.group, rotation=30, fontsize=8)
            ax.grid(axis="y", alpha=0.3)
    axes[0, 0].set_ylabel("recall (earthquakes found)")
    axes[0, 0].set_ylim(0, 1.15)
    axes[1, 0].set_ylabel("F1 (pick within 0.5 s)")
    axes[1, 0].set_ylim(0, 1.1)
    axes[0, 0].legend(loc="lower left", fontsize=8)
    axes[1, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Model 3 v3 on 72,701 STEAD earthquakes never seen in training (neither the trace nor the event): "
                 "detection stays near 1, picking drops for large, distant and Mediterranean earthquakes", fontsize=11)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "unseen_v3_recall.png", dpi=130)
    plt.close(fig)


def main():
    meta = pd.read_csv(config.CSV_PATH, low_memory=False, usecols=["trace_name", "source_latitude", "source_longitude"])
    u = pd.read_csv(CLS / "unseen.csv", low_memory=False)
    u = u[~u.event_seen_in_training.astype(bool)].merge(meta, on="trace_name", how="left")
    hard = (u.source_magnitude >= 4) | (u.source_distance_km > 150) | (u.snr_db_mean < 10)
    rnd = u.sample(N_RANDOM, random_state=config.SEED).index
    u["in_random_sample"] = u.index.isin(rnd)
    u["hard_case"] = hard
    eq = u[hard | u.in_random_sample].reset_index(drop=True)
    noise = pd.read_csv(CLS / "test.csv", low_memory=False)
    noise = noise[noise.label == 0].reset_index(drop=True)
    print(f"earthquakes never seen: {len(eq):,} ({int(eq.hard_case.sum()):,} hard cases, {N_RANDOM:,} random); "
          f"TEST noise: {len(noise):,}")

    reader, det = FastReader(), monitor.Detector()
    print("earthquakes")
    p, pp, ps = run(eq.trace_name.tolist(), reader, det)
    eq["probability"], eq["pick_p"], eq["pick_s"] = p, pp, ps
    eq["detected"] = eq.probability >= det.threshold
    eq["true_p"], eq["true_s"] = eq.p_arrival_sample, eq.s_arrival_sample
    eq["region"] = [region(a, b) for a, b in zip(eq.source_latitude, eq.source_longitude)]
    for col, src in [("magnitude", "source_magnitude"), ("distance_km", "source_distance_km"), ("snr_db", "snr_db_mean")]:
        edges, labels = BINS[col]
        eq[col] = pd.cut(eq[src], edges, labels=labels)
    print("noise")
    pn, _, _ = run(noise.trace_name.tolist(), reader, det)
    noise["probability"] = pn
    noise["false_alarm"] = noise.probability >= det.threshold

    keep = ["trace_name", "hard_case", "in_random_sample", "source_magnitude", "source_distance_km", "snr_db_mean", "region",
            "receiver_type", "network_code", "probability", "detected", "true_p", "pick_p", "true_s", "pick_s"]
    eq[keep].to_csv(config.METRICS_DIR / "unseen_v3_predictions.csv", index=False)

    rows = summarize(eq[eq.in_random_sample].assign(all="random sample (typical)"), "all")
    for col in ["magnitude", "distance_km", "snr_db", "region", "receiver_type"]:
        rows += summarize(eq, col)
    by = pd.DataFrame(rows)
    by.to_csv(config.METRICS_DIR / "unseen_v3_by_group.csv", index=False)

    nz = noise.groupby("receiver_type").agg(traces=("false_alarm", "size"), false_alarms=("false_alarm", "sum"),
                                            mean_probability=("probability", "mean")).reset_index()
    nz["false_alarm_rate"] = (nz.false_alarms / nz.traces).round(5)
    nz["mean_probability"] = nz.mean_probability.round(5)
    nz.to_csv(config.METRICS_DIR / "unseen_v3_noise_by_instrument.csv", index=False)

    plot(by)

    pd.set_option("display.width", 200)
    print(by.to_string(index=False))
    print(nz.to_string(index=False))


if __name__ == "__main__":
    main()
