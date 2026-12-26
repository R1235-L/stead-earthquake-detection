"""Model 3 v3 (detection + P and S picking) against Model 3 v2 on the real KOERI data.

1. Windows (src/realdata.py): detection metrics of v2 and v3 on the same standard, shifted and noise
   windows; P and S picks of v3 compared with the theoretical arrival times (TauP, iasp91). There is no
   analyst pick on these windows, so the reference itself carries an error of a few tenths of a second
   to about a second (1-D Earth model, catalogue location and depth); picks are scored at 0.5 s and 1 s.
2. Continuous monitoring (src/continuous.py): same 29 one-hour segments, 60 s window every 5 s;
   detection of v2 and v3, plus the consistency of the P pick of v3 across the sliding windows.

Usage (from the project folder):
    python -m src.real_eval_phase
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from obspy import UTCDateTime, read
from obspy.taup import TauPyModel

from . import config, continuous, deep, phase
from . import evaluate as ev
from .data import preprocess
from .predict import remark_for
from .realdata import REAL_DIR, log

V2, V3 = "cnn_bilstm_v2", "cnn_bilstm_phase"
MODELS = {V2: "Model 3 v2: CNN + BiLSTM, realistic shifts", V3: "Model 3 v3: CNN + BiLSTM + P/S picking"}
continuous.COLORS[V3] = "tab:orange"
OUT = config.METRICS_DIR / "real"
FIG = config.FIGURES_DIR / "real"
TOLS = (0.5, 1.0)


def load_models():
    nets = {}
    for name, cls in [(V2, deep.CNNBiLSTM), (V3, phase.CNNBiLSTMPhase)]:
        ck = torch.load(config.MODELS_DIR / f"{name}.pt", map_location="cpu", weights_only=True)
        m = cls()
        m.load_state_dict(ck["state_dict"])
        m.eval()
        nets[name] = m
    return nets


def score(nets, X, batch=256):
    """X: raw windows (n, 6000, 3). Returns v2 probabilities, v3 probabilities, v3 P / S curves (n, 2, 6000)."""
    x = np.stack([preprocess(w, taper=True) for w in X])        # both models use the 3 s taper
    p2 = np.concatenate([deep.predict_proba(nets[V2], x[i:i + batch]) for i in range(0, len(x), batch)])
    p3, curves = [], []
    for i in range(0, len(x), batch):
        d, c = phase.predict(nets[V3], x[i:i + batch])
        p3.append(d)
        curves.append(c.astype(np.float16))
    return p2, np.concatenate(p3), np.concatenate(curves)


def theoretical_s_offsets(meta):
    """S offset in each earthquake window = P offset + (S - P) travel-time difference from TauP iasp91."""
    model = TauPyModel("iasp91")
    cache = {}

    def first(dist_deg, depth, phases):
        arr = model.get_travel_times(source_depth_in_km=depth, distance_in_degree=dist_deg, phase_list=phases)
        return min(a.time for a in arr) if arr else np.nan

    out = np.full(len(meta), np.nan)
    for i, r in enumerate(meta.itertuples()):
        if r.label != 1:
            continue
        key = (round(r.distance_km, 2), round(max(r.depth_km, 0.0), 2))
        if key not in cache:
            deg = key[0] / 111.195
            cache[key] = first(deg, key[1], ["s", "S", "Sn"]) - first(deg, key[1], ["p", "P", "Pn"])
        out[i] = r.p_offset_s + cache[key]
    return out


def windows(nets):
    X = np.load(REAL_DIR / "windows_X.npy")
    meta = pd.read_csv(REAL_DIR / "windows_meta.csv")
    log(f"windows: {len(meta)} to score")
    p2, p3, curves = score(nets, X)
    meta[f"p_{V2}"], meta[f"p_{V3}"] = p2, p3
    meta[f"remark_{V3}"] = [remark_for(p) for p in p3]
    pick_p, pick_s = phase.picks(curves[:, 0].astype(np.float32)), phase.picks(curves[:, 1].astype(np.float32))
    meta["pick_p_s"] = np.where(pick_p >= 0, pick_p / config.SAMPLING_RATE, np.nan)
    meta["pick_s_s"] = np.where(pick_s >= 0, pick_s / config.SAMPLING_RATE, np.nan)
    meta["peak_p"], meta["peak_s"] = curves[:, 0].max(-1).astype(float), curves[:, 1].max(-1).astype(float)
    meta["theo_p_s"] = np.where(meta.label == 1, meta.p_offset_s, np.nan)
    meta["theo_s_s"] = theoretical_s_offsets(meta)
    meta.to_csv(OUT / "real_predictions_v3.csv", index=False)

    det_rows, pick_rows = [], []
    for scen in ["standard", "shifted"]:
        sub = meta[meta.window.isin([scen, "noise"])]
        for k, label in MODELS.items():
            m = ev.compute_metrics(sub.label.values, sub[f"p_{k}"].values)
            det_rows.append({"scenario": scen, "model": label, **{x: m[x] for x in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "TP", "TN", "FP", "FN", "n"]}})
        e = meta[meta.window == scen]
        for ph in ["p", "s"]:
            pred = np.where(e[f"pick_{ph}_s"].notna(), e[f"pick_{ph}_s"] * config.SAMPLING_RATE, -1)
            true = np.where(e[f"theo_{ph}_s"].between(0, 60, inclusive="left"), e[f"theo_{ph}_s"] * config.SAMPLING_RATE, -1)
            for tol in TOLS:
                r = phase.pick_metrics(pred, true, tol=tol)
                res = (e[f"pick_{ph}_s"] - e[f"theo_{ph}_s"]).dropna()
                pick_rows.append({"scenario": scen, "phase": ph.upper(), "tolerance_s": tol, "windows": len(e),
                                  "picked": int((pred >= 0).sum()), **r,
                                  "median_residual_all_s": float(res.median()), "mad_all_s": float((res - res.median()).abs().median())})
    noise = meta[meta.window == "noise"]
    det = pd.DataFrame(det_rows)
    picks = pd.DataFrame(pick_rows)
    spurious = pd.DataFrame([{"noise windows": len(noise), "P picked": int(noise.pick_p_s.notna().sum()),
                              "S picked": int(noise.pick_s_s.notna().sum()),
                              "P picked and detection >= 0.5": int((noise.pick_p_s.notna() & (noise[f"p_{V3}"] >= 0.5)).sum())}])
    det.to_csv(OUT / "real_metrics_v2_vs_v3.csv", index=False)
    picks.to_csv(OUT / "real_picking_v3.csv", index=False)
    spurious.to_csv(OUT / "real_picking_v3_noise.csv", index=False)
    print(det.round(4).to_string(index=False))
    print(picks.drop(columns=["TP", "FP", "FN"]).round(3).to_string(index=False))
    print(spurious.to_string(index=False))
    _window_figures(meta, X)
    return meta


def _window_figures(meta, X):
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, ph, color in zip(axes, ["p", "s"], ["tab:red", "tab:blue"]):
        for scen, ls in [("standard", "-"), ("shifted", "--")]:
            e = meta[meta.window == scen]
            res = (e[f"pick_{ph}_s"] - e[f"theo_{ph}_s"]).dropna().clip(-3, 3)
            ax.hist(res, bins=np.arange(-3, 3.05, 0.1), histtype="step", lw=1.8, ls=ls, color=color,
                    label=f"{scen} windows (n={len(res)}, median {res.median():+.2f} s)")
        for t in TOLS:
            ax.axvline(-t, color="k", ls=":", lw=0.8); ax.axvline(t, color="k", ls=":", lw=0.8)
        ax.set(xlabel=f"{ph.upper()} pick minus theoretical {ph.upper()} (s), clipped to +/- 3 s", ylabel="windows",
               title=f"Real KOERI data: {ph.upper()} picks of Model 3 v3 vs TauP iasp91")
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "real_v3_pick_residuals.png", dpi=150); plt.close(fig)

    e = meta[(meta.label == 1)].sort_values("magnitude")
    rows = e.iloc[np.linspace(0, len(e) - 1, 4).astype(int)].index
    nets = load_models()
    fig, axes = plt.subplots(4, 1, figsize=(15, 13), sharex=True)
    t = np.arange(config.N_SAMPLES) / config.SAMPLING_RATE
    for ax, i in zip(axes, rows):
        r = meta.loc[i]
        x = preprocess(X[i], taper=True)
        d, c = phase.predict(nets[V3], x[None])
        ax.plot(t, x[:, 2], color="0.6", lw=0.5, label="signal (Z)")
        ax.plot(t, c[0, 0], color="tab:red", lw=1.6, label="P probability")
        ax.plot(t, c[0, 1], color="tab:blue", lw=1.6, label="S probability")
        ax.axvline(r.theo_p_s, color="tab:red", ls=":", lw=1.2)
        if np.isfinite(r.theo_s_s):
            ax.axvline(r.theo_s_s, color="tab:blue", ls=":", lw=1.2)
        ax.set(ylim=(-1.05, 1.05), title=f"{r.station} {r.window} window: M{r.magnitude} at {r.distance_km:.0f} km | "
                                          f"detection probability {d[0]:.3f} (dotted = theoretical P and S)")
        ax.legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(); fig.savefig(FIG / "real_v3_examples.png", dpi=130); plt.close(fig)


def continuous_test(nets):
    cdir = continuous.CONT_DIR
    segs = pd.read_csv(cdir / "segments.csv")
    old = pd.read_csv(cdir / "continuous_windows.csv")
    rows = []
    for s in segs.itertuples():
        f = cdir / f"{s.segment}.mseed"
        if not f.exists():
            continue
        t0 = UTCDateTime(s.start)
        A = continuous._arrays(read(str(f)), t0, UTCDateTime(s.end))
        starts = np.arange(0, len(A) - config.N_SAMPLES + 1, continuous.STEP_S * config.SAMPLING_RATE)
        ok = [i for i in starts if not np.isnan(A[i:i + config.N_SAMPLES]).any()]
        W = np.stack([A[i:i + config.N_SAMPLES].astype(np.float32) for i in ok])
        p3, curves = _v3_only(nets[V3], W)          # v2 probabilities already in continuous_windows.csv
        pk = phase.picks(curves[:, 0].astype(np.float32))
        for j, i in enumerate(ok):
            off = i / config.SAMPLING_RATE
            rows.append({"segment": s.segment, "offset_s": off, f"p_{V3}": float(p3[j]),
                         "p_pick_abs_s": off + pk[j] / config.SAMPLING_RATE if pk[j] >= 0 else np.nan,
                         "p_peak": float(curves[j, 0].max())})
        log(f"{s.segment}: {len(ok)} windows scored with v3")
    new = pd.DataFrame(rows)
    win = old[["segment", "window_start", "offset_s", f"p_{V2}"]].merge(new, on=["segment", "offset_s"], how="inner")
    win.to_csv(cdir / "continuous_windows_v3.csv", index=False)
    summary, evs = continuous.analyze(segs, win, models=MODELS, tag="_v2_vs_v3")

    # P pick consistency across the sliding windows of each event hour
    cons = []
    for s in segs[segs.kind == "event"].itertuples():
        w = win[win.segment == s.segment]
        p = UTCDateTime(s.p_time) - UTCDateTime(s.start)
        cover = w[(w.offset_s <= p) & (w.offset_s + 60 >= p)]
        hit = cover[(cover[f"p_{V3}"] >= config.THRESHOLD) & cover.p_pick_abs_s.notna()]
        res = hit.p_pick_abs_s - p
        cons.append({"segment": s.segment, "station": s.station, "magnitude": s.magnitude, "distance_km": s.distance_km,
                     "windows_covering_p": len(cover), "windows_detecting_with_p_pick": len(hit),
                     "median_pick_minus_theoretical_s": float(res.median()) if len(hit) else np.nan,
                     "spread_iqr_s": float(res.quantile(0.75) - res.quantile(0.25)) if len(hit) else np.nan})
    cons = pd.DataFrame(cons)
    cons.to_csv(OUT / "continuous_v3_p_consistency.csv", index=False)
    print(cons.round(2).to_string(index=False))
    return summary, cons


@torch.no_grad()
def _v3_only(model, W, batch=256):
    x = np.stack([preprocess(w, taper=True) for w in W])
    p3, curves = [], []
    for i in range(0, len(x), batch):
        d, c = phase.predict(model, x[i:i + batch])
        p3.append(d)
        curves.append(c.astype(np.float16))
    return np.concatenate(p3), np.concatenate(curves)


def main():
    warnings.filterwarnings("ignore")
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    nets = load_models()
    windows(nets)
    continuous_test(nets)
    print("saved", OUT, FIG)


if __name__ == "__main__":
    main()
