"""Model 3 v3 vs its regional fine-tuning (notebook 09) on the real KOERI data, before any change in the app.

1. Real 60 s windows (data/real: 937 earthquakes in a standard and a shifted window, 970 noise windows):
   detection metrics, and P / S picks against the theoretical arrival times (TauP iasp91; no analyst picks
   exist for these windows, so the reference itself is off by a few tenths of a second to about a second).
2. The 29 recorded hours (src/monitor_eval.py) with the app's laboratory setting (window every 1 s, pick
   threshold 0.15, long S - P guard): detections, catalogued events found, S timed, distance from S - P.

Output: results/metrics/real/regional/ (window metrics, picks, monitor events of both models).

Usage (from the project folder):
    python -m src.regional_real_eval
"""
import functools
import warnings

import numpy as np
import pandas as pd
import torch
from obspy import UTCDateTime

from . import config, monitor, monitor_eval, phase
from . import evaluate as ev
from .data import preprocess
from .real_eval_phase import TOLS, theoretical_s_offsets
from .realdata import REAL_DIR, log

MODELS = {"cnn_bilstm_phase": "Model 3 v3", "cnn_bilstm_phase_regional": "Model 3 v3 regional (fine-tuned)"}
OUT = config.METRICS_DIR / "real" / "regional"
LAB_STEP_S, LAB_PICK_THRESHOLD = 1, 0.15


def load(name):
    ck = torch.load(config.MODELS_DIR / f"{name}.pt", map_location="cpu", weights_only=True)
    net = phase.CNNBiLSTMPhase()
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net


def windows():
    X = np.load(REAL_DIR / "windows_X.npy")
    meta = pd.read_csv(REAL_DIR / "windows_meta.csv")
    x = np.stack([preprocess(w, taper=True) for w in X])
    meta["theo_p_s"] = np.where(meta.label == 1, meta.p_offset_s, np.nan)
    meta["theo_s_s"] = theoretical_s_offsets(meta)
    det_rows, pick_rows = [], []
    for name, label in MODELS.items():
        net = load(name)
        d, c = [], []
        for i in range(0, len(x), 256):
            p_, c_ = phase.predict(net, x[i:i + 256])
            d.append(p_)
            c.append(np.stack([phase.picks(c_[:, 0]), phase.picks(c_[:, 1])], axis=1))
        meta[f"prob_{name}"] = np.concatenate(d)
        pk = np.concatenate(c)
        meta[f"pick_p_{name}"] = np.where(pk[:, 0] >= 0, pk[:, 0] / config.SAMPLING_RATE, np.nan)
        meta[f"pick_s_{name}"] = np.where(pk[:, 1] >= 0, pk[:, 1] / config.SAMPLING_RATE, np.nan)
        log(f"{label}: windows scored")
        for scen in ["standard", "shifted"]:
            sub = meta[meta.window.isin([scen, "noise"])]
            m = ev.compute_metrics(sub.label.values, sub[f"prob_{name}"].values)
            det_rows.append({"model": label, "scenario": scen, **{k: m[k] for k in ["recall", "precision", "f1", "roc_auc", "TP", "FP", "FN"]}})
            e = meta[meta.window == scen]
            for ph in ["p", "s"]:
                pred = np.where(e[f"pick_{ph}_{name}"].notna(), e[f"pick_{ph}_{name}"] * config.SAMPLING_RATE, -1)
                true = np.where(e[f"theo_{ph}_s"].between(0, 60, inclusive="left"), e[f"theo_{ph}_s"] * config.SAMPLING_RATE, -1)
                res = (e[f"pick_{ph}_{name}"] - e[f"theo_{ph}_s"]).dropna()
                for tol in TOLS:
                    r = phase.pick_metrics(pred, true, tol=tol)
                    pick_rows.append({"model": label, "scenario": scen, "phase": ph.upper(), "tolerance_s": tol,
                                      "picked": int((pred >= 0).sum()), "precision": r["precision"], "recall": r["recall"],
                                      "f1": r["f1"], "median_residual_s": float(res.median()),
                                      "median_abs_residual_s": float(res.abs().median())})
    det, picks = pd.DataFrame(det_rows), pd.DataFrame(pick_rows)
    det.to_csv(OUT / "real_windows_detection.csv", index=False)
    picks.to_csv(OUT / "real_windows_picking.csv", index=False)
    meta.drop(columns=[c for c in meta.columns if c.startswith("sha")], errors="ignore").to_csv(OUT / "real_windows_predictions.csv", index=False)
    pd.set_option("display.width", 220)
    print(det.round(4).to_string(index=False))
    print(picks.round(3).to_string(index=False))


def continuous():
    """The 29 hours through the engine, laboratory setting, once per model."""
    orig_init, orig_run = monitor.Detector.__init__, monitor.Detector.run
    monitor.Detector.run = functools.partialmethod(orig_run, step_s=LAB_STEP_S)
    monitor.STEP_S = LAB_STEP_S
    summary = []
    try:
        for name, label in MODELS.items():
            def init(self, *a, _name=name, **k):
                orig_init(self, f"{_name}.pt", *a, **k)
                self.pick_threshold = LAB_PICK_THRESHOLD
            monitor.Detector.__init__ = init
            monitor_eval.OUT = monitor_eval.FIG = OUT / name
            monitor_eval.OUT.mkdir(parents=True, exist_ok=True)
            log(f"{label}: 29 recorded hours")
            monitor_eval.main()
            ev_ = pd.read_csv(monitor_eval.OUT / "monitor_events.csv")
            # overlapping hours repeat some arrivals: count each station arrival once (same rule as monitor_eval)
            ev_["t"] = ev_.p_time.map(lambda x: UTCDateTime(x).timestamp)
            ev_ = ev_.sort_values(["station", "t"]).reset_index(drop=True)
            d = ev_[~((ev_.station == ev_.station.shift()) & (ev_.t - ev_.t.shift() <= 2.0))]
            main = ev_[ev_.is_main_event == True]
            m = d[d.cat_distance_km.notna() & d.s_minus_p_s.notna() & (d.cat_distance_km < 350)]
            summary.append({"model": label, "detections (distinct)": len(d), "main events found": int(main.segment.nunique()),
                            "main events with S": int(main.s_time.notna().sum()), "events with S": round(d.s_time.notna().mean(), 3),
                            "detections in random hours": int((d.kind == "random").sum()),
                            "catalogued (EMSC)": int((d.source == "EMSC").sum()), "not catalogued": int(d.source.isna().sum()),
                            "distance error, median abs (km)": round((m.s_minus_p_s * monitor.KM_PER_S_MINUS_P - m.cat_distance_km).abs().median(), 1),
                            "matched for distance": len(m)})
    finally:
        monitor.Detector.__init__, monitor.Detector.run, monitor.STEP_S = orig_init, orig_run, 5
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "real_continuous_summary.csv", index=False)
    print(s.T.to_string())


def main():
    warnings.filterwarnings("ignore")
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    windows()
    continuous()


if __name__ == "__main__":
    main()
