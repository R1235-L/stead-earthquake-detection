"""Decisive test of the Cyprus fine-tuning (notebook 10): the app's engine on whole recordings, regional model vs
fine-tuned model, against the analysts' P and S.

Sets, none used to train the fine-tuned model nor to choose its epoch:
1. raw test, October 2026 (data/raw_test, src/raw_test.py): whole 4 min recordings of 17 earthquakes after the
   training period, and its 60 quiet recordings (false alarms);
2. Geological Survey package (data/gsd_package, Ram's download): velocity recordings with an analyst P and S,
   cropped 45 s before to 55 s after the analyst P, as in src/s_refine.py;
3. Cyprus test earthquakes (data/cyprus/test_meta.csv, src/build_cyprus_dataset.py): whole 4 min recordings.
The earthquakes of set 2 are test earthquakes of set 3 (other copies of the same arrivals): the sets are reported
apart, never added.

Engine = the app's laboratory setting (window every 1 s, pick threshold 0.15). An arrival is found when the model
gives a P within MATCH_S of the analyst P; its S is then compared with the analyst S.

Output: results/metrics/real/cyprus/cyprus_eval_arrivals.csv, cyprus_eval_summary.csv, cyprus_eval_by_distance.csv
(first run); for another model file, the same files in results/metrics/real/cyprus/<model name>/

Usage (from the project folder):
    python -m src.cyprus_eval                       (models/cnn_bilstm_phase_cyprus.pt, first run, not adopted)
    python -m src.cyprus_eval cnn_bilstm_phase_cyprus_b.pt   (run on the dataset with ISC 2018-2023)
    python -m src.cyprus_eval other_model_file.pt
"""
import sys
import warnings

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read

from . import analyst_eval as ae
from . import config, monitor
from .build_cyprus_dataset import waveform_file
from .continuous import _arrays

RES = config.METRICS_DIR / "real" / "cyprus"
BASE = ("regional model (app now)", "cnn_bilstm_phase_regional.pt")
STEP_S, PICK_THRESHOLD = 1, 0.15            # app/inference.py
MATCH_S = 3.0
CROP_BEFORE_S, CROP_AFTER_S = 45, 55
DATA = config.PROJECT_DIR / "data"


def _first(picks, kind):
    p = picks[picks.kind == kind].copy()
    p["t"] = pd.to_datetime(p.time, utc=True, format="ISO8601")
    return p.sort_values("t").groupby(["event_id", "station"]).time.first()


def recordings():
    """(set, file, analyst P, analyst S or None, distance km or NaN, crop)."""
    out = []
    rt = DATA / "raw_test"
    picks = pd.read_csv(rt / "picks.csv")
    P, S = _first(picks, "P"), _first(picks, "S")
    for f in sorted((rt / "waveforms").glob("*.mseed")):
        parts = f.stem.split("_")
        key = ("_".join(parts[:2]), parts[2].split(".")[1])
        if key in P.index:
            out.append(("1 raw test Oct 2026", f, P[key], S.get(key), np.nan, False))
    g = pd.read_csv(DATA / "gsd_package" / "recordings_list.csv")
    for r in g[(g.instrument == "velocity") & g.analyst_p.notna()].itertuples():
        out.append(("2 Geological Survey package", DATA / "gsd_package" / "recordings" / r.file, r.analyst_p,
                    r.analyst_s if isinstance(r.analyst_s, str) else None, r.distance_km, True))
    c = pd.read_csv(DATA / "cyprus" / "test_meta.csv")
    for r in c.itertuples():
        out.append(("3 Cyprus test earthquakes", waveform_file(r.recording), r.p_time, r.s_time, r.distance_km, False))
    return out


def _read(path, crop_at=None):
    st = read(str(path)).merge(method=1, fill_value=None)
    for tr in st:
        tr.stats.channel = tr.stats.channel[:-1] + {"1": "N", "2": "E"}.get(tr.stats.channel[-1], tr.stats.channel[-1])
    t0, t1 = max(tr.stats.starttime for tr in st), min(tr.stats.endtime + tr.stats.delta for tr in st)
    if crop_at is not None:
        t0, t1 = max(t0, crop_at - CROP_BEFORE_S), min(t1, crop_at + CROP_AFTER_S)
    return _arrays(st, t0, t1), t0


def _detector(model_file):
    det = monitor.Detector(model_file)
    det.pick_threshold = PICK_THRESHOLD
    return det


def run(model_file):
    models = [BASE, ("Cyprus fine-tuned", model_file)]
    dets = {name: _detector(f) for name, f in models}
    rows = []
    recs = recordings()
    for k, (name, f, ap, as_, km, crop) in enumerate(recs, 1):
        tp = UTCDateTime(ap)
        try:
            A, t0 = _read(f, tp if crop else None)
        except Exception as exc:
            print(f"skipped {f.name}: {exc}")
            continue
        if len(A) < config.N_SAMPLES + 10 * config.SAMPLING_RATE:
            continue
        for model, det in dets.items():
            _, evs = det.run(A, t0, step_s=STEP_S)
            best = min(evs, key=lambda e: abs(UTCDateTime(e.p_time) - tp)) if evs else None
            found = best is not None and abs(UTCDateTime(best.p_time) - tp) <= MATCH_S
            r = {"set": name, "file": f.name, "model": model, "distance_km": km, "found": found, "events": len(evs),
                 "p_err": (UTCDateTime(best.p_time) - tp) if found else np.nan, "analyst_s": as_ is not None,
                 "s_given": bool(found and best.s_time), "s_err": np.nan}
            if found and best.s_time and as_ is not None:
                r["s_err"] = UTCDateTime(best.s_time) - UTCDateTime(as_)
            rows.append(r)
        if k % 50 == 0:
            print(f"{k}/{len(recs)} recordings", flush=True)
    noise = pd.read_csv(DATA / "raw_test" / "noise.csv")
    for f in noise.file:
        path = DATA / "raw_test" / "noise" / f
        if not path.exists():
            continue
        A, t0 = _read(path)
        for model, det in dets.items():
            _, evs = det.run(A, t0, step_s=STEP_S)
            rows.append({"set": "1 raw test Oct 2026, quiet recordings", "file": f, "model": model, "events": len(evs)})
    return pd.DataFrame(rows)


def _s_scores(d):
    s = d[d.analyst_s & d.found]
    e = s.s_err.dropna()
    n = max(len(s), 1)
    return {"S analyst": len(s), "S within 0.5 s": round((e.abs() <= 0.5).sum() / n, 3), "S within 1 s": round((e.abs() <= 1).sum() / n, 3),
            "S off by 2 s or more": round((e.abs() >= 2).sum() / n, 3), "S missing": round(1 - len(e) / n, 3),
            "S median abs error (s)": round(e.abs().median(), 3), "S median signed error (s)": round(e.median(), 3)}


def summarise(d):
    rows = []
    for (name, model), g in d.groupby(["set", "model"], sort=True):
        if name.endswith("quiet recordings"):
            rows.append({"set": name, "model": model, "recordings": len(g), "false alarms": int((g.events > 0).sum())})
            continue
        p = g.p_err.dropna()
        rows.append({"set": name, "model": model, "recordings": len(g), "found": round(g.found.mean(), 3),
                     "P median abs error (s)": round(p.abs().median(), 3), "P within 0.5 s": round((p.abs() <= 0.5).sum() / max(g.found.sum(), 1), 3),
                     **_s_scores(g)})
    by = []
    c = d[d.set.str.startswith(("2", "3"))].copy()
    c["distance"] = pd.cut(c.distance_km, [-1, 50, 100, 150, 1000], labels=["< 50 km", "50-100 km", "100-150 km", ">= 150 km"])
    for (name, dist, model), g in c.groupby(["set", "distance", "model"], observed=True):
        by.append({"set": name, "distance": dist, "model": model, **_s_scores(g)})
    return pd.DataFrame(rows), pd.DataFrame(by)


def main(model_file="cnn_bilstm_phase_cyprus.pt"):
    warnings.filterwarnings("ignore")
    # the first run's results stay in RES; any other model gets its own folder (nothing is overwritten)
    out = RES if model_file == "cnn_bilstm_phase_cyprus.pt" else RES / model_file.removesuffix(".pt")
    out.mkdir(parents=True, exist_ok=True)
    d = run(model_file)
    d.to_csv(out / "cyprus_eval_arrivals.csv", index=False)
    summary, by = summarise(d)
    summary.to_csv(out / "cyprus_eval_summary.csv", index=False)
    by.to_csv(out / "cyprus_eval_by_distance.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.to_string(index=False))
        print(by.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:2])
