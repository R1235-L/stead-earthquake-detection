"""Continuous-monitoring test on real KOERI data: the way a detector is really used.

A 60 s window slides every 5 s over hours of continuous recordings; each model gives a probability
for every window. Two kinds of hour-long segments:
- event hours: 30 min before to 30 min after one catalogued earthquake (M >= 3, <= 150 km), at the
  nearest station with data
- random hours: at random times and stations, to count false alarms

A "trigger" is a run of consecutive windows with probability >= 0.5. A trigger is explained if a
catalogued event (EMSC, any magnitude, wide box) or a large earthquake worldwide (USGS M >= 5.5)
can account for it; unexplained triggers are false alarms.

Usage (from the project folder):
    python -m src.continuous download
    python -m src.continuous run
"""
import sys
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from obspy import UTCDateTime, read
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth

from . import config, deep
from .data import preprocess
from .features import extract_features
from .realdata import END, REAL_DIR, START, STATIONS, log

CONT_DIR = REAL_DIR / "continuous"
STEP_S = 5
N_EVENTS, N_RANDOM = 20, 10
SEED = 7
MODELS = {"random_forest": "Model 1: Random Forest", "cnn1d": "Model 2: CNN 1D", "cnn_bilstm": "Model 3: CNN + BiLSTM", "cnn_bilstm_v2": "Model 3 v2: CNN + BiLSTM, realistic shifts"}
COLORS = {"random_forest": "tab:green", "cnn1d": "tab:blue", "cnn_bilstm": "tab:red", "cnn_bilstm_v2": "tab:purple"}


def _segments():
    plan = pd.read_csv(REAL_DIR / "plan.csv")
    status = pd.read_csv(REAL_DIR / "download_status.csv").set_index("request_id")["status"]
    ev = plan[(plan.kind == "earthquake") & (plan.magnitude >= 3.0) & (plan.distance_km <= 150)].copy()
    ev = ev[ev.request_id.map(status).eq("ok")]
    ev = ev.sort_values("distance_km").drop_duplicates("event_id")      # nearest station with data
    rng = np.random.default_rng(SEED)
    ev["mag_bin"] = pd.cut(ev.magnitude, [3, 3.5, 4, 10])
    picked = ev.groupby("mag_bin", observed=True, group_keys=False).apply(
        lambda g: g.sample(min(len(g), int(np.ceil(N_EVENTS / 3))), random_state=SEED)).head(N_EVENTS)
    segs = [{"segment": f"event_{i:02d}", "kind": "event", "station": r.station, "event_id": r.event_id,
             "magnitude": r.magnitude, "distance_km": r.distance_km, "p_time": r.p_time,
             "start": str(UTCDateTime(r.origin_time) - 1800), "end": str(UTCDateTime(r.origin_time) + 1800)}
            for i, r in enumerate(picked.itertuples())]
    for i in range(N_RANDOM):
        t = START + rng.random() * (END - START - 7200)
        sta = rng.choice(list(STATIONS))
        segs.append({"segment": f"random_{i:02d}", "kind": "random", "station": sta,
                     "start": str(UTCDateTime(t)), "end": str(UTCDateTime(t) + 3600)})
    return pd.DataFrame(segs)


def download():
    CONT_DIR.mkdir(parents=True, exist_ok=True)
    segs = _segments()
    segs.to_csv(CONT_DIR / "segments.csv", index=False)
    ko = Client("KOERI", timeout=300)
    for r in segs.itertuples():
        f = CONT_DIR / f"{r.segment}.mseed"
        if f.exists():
            continue
        for attempt in range(3):
            try:
                ko.get_waveforms("KO", r.station, "*", "HH?", UTCDateTime(r.start), UTCDateTime(r.end)).write(str(f), format="MSEED")
                break
            except Exception as e:
                log(f"{r.segment}: {type(e).__name__} {str(e)[:80]}")
                time.sleep(10 * (attempt + 1))
        log(f"{r.segment} ({r.station}) {'ok' if f.exists() else 'missing'}")


def _arrays(st, t0, t1):
    """Continuous E, N, Z arrays at 100 Hz from t0 to t1 (gaps as NaN)."""
    st = st.copy().merge(method=1, fill_value=None)
    out = []
    n = int((t1 - t0) * config.SAMPLING_RATE)
    for comp in ("E", "N", "Z"):
        tr = st.select(component=comp)[0]
        if tr.stats.sampling_rate != config.SAMPLING_RATE:
            tr = tr.split().resample(config.SAMPLING_RATE).merge(method=1, fill_value=None)[0]
        data = np.ma.filled(tr.data.astype(np.float64), np.nan) if np.ma.isMaskedArray(tr.data) else tr.data.astype(np.float64)
        a = np.full(n, np.nan)
        i0 = int(round((tr.stats.starttime - t0) * config.SAMPLING_RATE))
        lo, hi = max(i0, 0), min(i0 + len(data), n)
        if hi > lo:
            a[lo:hi] = data[lo - i0:hi - i0]
        out.append(a)
    return np.stack(out, axis=1)


def run():
    warnings.filterwarnings("ignore")
    torch.set_num_threads(4)
    segs = pd.read_csv(CONT_DIR / "segments.csv")
    # joblib (pickle) only on our own Random Forest file, trained in this project
    rf = joblib.load(config.MODELS_DIR / "random_forest.joblib")["model"]
    nets = {}
    for name, cls in [("cnn1d", deep.CNN1D), ("cnn_bilstm", deep.CNNBiLSTM), ("cnn_bilstm_v2", deep.CNNBiLSTM)]:
        ck = torch.load(config.MODELS_DIR / f"{name}.pt", map_location="cpu", weights_only=True)
        m = cls(); m.load_state_dict(ck["state_dict"]); m.eval()
        nets[name] = (m, bool(ck.get("taper_seconds", 0)))

    rows = []
    for s in segs.itertuples():
        f = CONT_DIR / f"{s.segment}.mseed"
        if not f.exists():
            continue
        t0, t1 = UTCDateTime(s.start), UTCDateTime(s.end)
        A = _arrays(read(str(f)), t0, t1)
        starts = np.arange(0, len(A) - config.N_SAMPLES + 1, STEP_S * config.SAMPLING_RATE)
        ok = [i for i in starts if not np.isnan(A[i:i + config.N_SAMPLES]).any()]
        W = np.stack([A[i:i + config.N_SAMPLES].astype(np.float32) for i in ok])
        plain = np.stack([preprocess(w) for w in W])
        tapered = np.stack([preprocess(w, taper=True) for w in W])
        p = {"random_forest": rf.predict_proba(extract_features(plain))[:, 1]}
        for name, (m, taper) in nets.items():
            x = tapered if taper else plain
            p[name] = np.concatenate([deep.predict_proba(m, x[j:j + 512]) for j in range(0, len(x), 512)])
        for j, i in enumerate(ok):
            rows.append({"segment": s.segment, "window_start": str(t0 + i / config.SAMPLING_RATE),
                         "offset_s": i / config.SAMPLING_RATE, **{f"p_{k}": p[k][j] for k in MODELS}})
        log(f"{s.segment}: {len(ok)} windows scored ({len(starts) - len(ok)} skipped for gaps)")
    win = pd.DataFrame(rows)
    win.to_csv(CONT_DIR / "continuous_windows.csv", index=False)
    analyze(segs, win)


def _triggers(w, k):
    on = (w[f"p_{k}"].values >= config.THRESHOLD).astype(int)
    edges = np.flatnonzero(np.diff(np.r_[0, on, 0]))
    return [(w.offset_s.values[a], w.offset_s.values[b - 1] + config.N_SAMPLES / config.SAMPLING_RATE, w[f"p_{k}"].values[a:b].max())
            for a, b in zip(edges[::2], edges[1::2])]


def analyze(segs=None, win=None, models=None, tag=""):
    """models: {key: label} to compare (default: all); tag: suffix for the output files."""
    models = models or MODELS
    segs = pd.read_csv(CONT_DIR / "segments.csv") if segs is None else segs
    win = pd.read_csv(CONT_DIR / "continuous_windows.csv") if win is None else win
    local = pd.read_csv(REAL_DIR / "catalog_exclusion_local.csv")
    local_t = local.time.map(lambda x: UTCDateTime(x).timestamp).values
    world_t = pd.read_csv(REAL_DIR / "catalog_exclusion_world.csv").time.map(lambda x: UTCDateTime(x).timestamp).values
    ev_rows, fa_rows, trig_rows = [], [], []
    for s in segs.itertuples():
        w = win[win.segment == s.segment].sort_values("offset_s")
        if w.empty:
            continue
        t0 = UTCDateTime(s.start).timestamp
        hours = len(w) * STEP_S / 3600
        for k in models:
            trig = _triggers(w, k)
            unexplained = 0
            for a, b, pmax in trig:
                ta, tb = t0 + a, t0 + b
                # explained: a catalogued origin from 3 min before the window to its end, or a big quake in the 30 min before
                expl = np.any((local_t >= ta - 180) & (local_t <= tb)) or np.any((world_t >= ta - 1800) & (world_t <= tb))
                unexplained += not expl
                trig_rows.append({"segment": s.segment, "model": models[k], "start_s": a, "end_s": b, "p_max": pmax, "explained": expl})
            fa_rows.append({"segment": s.segment, "kind": s.kind, "model": models[k], "hours": hours,
                            "triggers": len(trig), "unexplained": unexplained})
            if s.kind == "event":
                p = UTCDateTime(s.p_time).timestamp - t0
                cover = w[(w.offset_s <= p) & (w.offset_s + 60 >= p)]
                hit = cover[cover[f"p_{k}"] >= config.THRESHOLD]
                # latency: end of the first detecting window minus the P arrival (the window must be complete)
                latency = float(hit.offset_s.min() + 60 - p) if len(hit) else np.nan
                ev_rows.append({"segment": s.segment, "station": s.station, "magnitude": s.magnitude, "distance_km": s.distance_km,
                                "model": models[k], "detected": len(hit) > 0, "max_p": float(cover[f"p_{k}"].max()) if len(cover) else np.nan,
                                "windows_covering_p": len(cover), "windows_detecting": len(hit), "latency_s": latency})
    ev, fa, tr = pd.DataFrame(ev_rows), pd.DataFrame(fa_rows), pd.DataFrame(trig_rows)
    out = config.METRICS_DIR / "real"
    out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out / f"continuous_events{tag}.csv", index=False)
    fa.to_csv(out / f"continuous_false_alarms{tag}.csv", index=False)
    tr.to_csv(out / f"continuous_triggers{tag}.csv", index=False)
    summary = pd.DataFrame({
        "events detected": ev.groupby("model").detected.sum(),
        "events": ev.groupby("model").size(),
        "median latency after P (s)": ev.groupby("model").latency_s.median(),
        "unexplained triggers": fa.groupby("model").unexplained.sum(),
        "hours monitored": fa.groupby("model").hours.sum(),
    })
    summary["false alarms per hour"] = summary["unexplained triggers"] / summary["hours monitored"]
    summary.to_csv(out / f"continuous_summary{tag}.csv")
    print(summary.round(3).to_string())
    print(ev.pivot_table(index=["segment", "magnitude", "distance_km"], columns="model", values="max_p").round(2).to_string())
    _figure(segs, win, models=models, tag=tag)
    return summary, ev


def _figure(segs, win, n=4, models=None, tag=""):
    models = models or MODELS
    ev = segs[segs.kind == "event"].sort_values("magnitude").iloc[np.linspace(0, (segs.kind == "event").sum() - 1, n).astype(int)]
    fig, axes = plt.subplots(n, 1, figsize=(15, 3.2 * n))
    for ax, s in zip(axes, ev.itertuples()):
        w = win[win.segment == s.segment]
        t0 = UTCDateTime(s.start)
        p = UTCDateTime(s.p_time) - t0
        for k in models:
            ax.plot((w.offset_s + 60) / 60, w[f"p_{k}"], color=COLORS.get(k, "tab:orange"), lw=1.2, label=models[k])
        ax.axvline(p / 60, color="k", ls="--", lw=1, label="P arrival")
        ax.axhline(config.THRESHOLD, color="gray", ls=":", lw=1)
        ax.set(ylim=(-0.03, 1.03), ylabel="Probability", title=f"{s.station}: M{s.magnitude} at {s.distance_km:.0f} km (window end time on the x axis)")
        ax.legend(fontsize=7, loc="upper left")
    axes[-1].set_xlabel("Minutes since segment start")
    fig.tight_layout()
    (config.FIGURES_DIR / "real").mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "real" / f"continuous_examples{tag}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    {"download": download, "run": run, "analyze": analyze}[sys.argv[1]]()
