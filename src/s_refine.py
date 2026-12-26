"""Refine the model's S time to the S onset with the AIC picker, and measure whether it helps (Ram, 2026-10-28).

The problem: the model times the S where its energy is strongest; analysts mark where it starts. On real Cyprus
stations the model's S is late by a median growing with S - P, and sometimes off by 2-5 s (another phase).

The method (no retraining): the model gives WHERE the S is; the AIC picker (Akaike information criterion, Maeda 1985)
gives WHEN it starts. On the two horizontal components (where S is strongest), band-passed, inside a search window
around the model's S (and after the P), AIC(k) = k log(var(x[:k])) + (n - k - 1) log(var(x[k:])) is lowest where the
signal changes character: the onset. The AIC of E and N are added.

Honest measurement: the settings are chosen on the 811 S of the analyst evaluation (data/analyst/, 2024-2026), then
tested unchanged on data it never saw: the October 2026 raw test (data/raw_test/) and the Cyprus Geological Survey
package (data/gsd_package/). Reference: the analysts' S.

Usage (from the project folder):
    python -m src.s_refine --tune     (settings on data/analyst)
    python -m src.s_refine --test     (held-out sets, with the chosen settings)
"""
import sys
import warnings

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read

from . import config

RES = config.METRICS_DIR / "real" / "s_refine"
BEFORE_S, AFTER_S, BAND = 2.5, 0.5, (1.0, 10.0)      # chosen with --tune (see results/metrics/real/s_refine/)
MIN_AFTER_P_S = 0.5


def aic_onset(x):
    """Index of the AIC minimum of x (the sample where its variance changes most), and the AIC curve."""
    n = len(x)
    k = np.arange(2, n - 2)
    c1, c2 = np.cumsum(x), np.cumsum(x * x)
    v1 = (c2[k - 1] - c1[k - 1] ** 2 / k) / k
    v2 = ((c2[-1] - c2[k - 1]) - (c1[-1] - c1[k - 1]) ** 2 / (n - k)) / (n - k)
    eps = 1e-12 * max(float(np.var(x)), 1e-30)
    return k, k * np.log(v1 + eps) + (n - k - 1) * np.log(v2 + eps)


def refine_s(st, p_time, s_time, before=BEFORE_S, after=AFTER_S, band=BAND):
    """S onset (UTCDateTime) near the model's S, from the horizontal components of st; None if not possible."""
    t0 = max(UTCDateTime(s_time) - before, UTCDateTime(p_time) + MIN_AFTER_P_S)
    t1 = UTCDateTime(s_time) + after
    if t1 - t0 < 1.0:
        return None
    total, k_ref = None, None
    for comp in ("E", "N"):
        sel = [tr for tr in st if tr.stats.channel[-1] == comp]
        if not sel:
            return None
        tr = sel[0].copy()
        tr.trim(t0 - 5, t1 + 5)                    # margins for the filter
        if tr.stats.npts < 50:
            return None
        tr.detrend("demean")
        tr.filter("bandpass", freqmin=band[0], freqmax=min(band[1], 0.45 * tr.stats.sampling_rate), zerophase=True)
        tr.trim(t0, t1)
        x = tr.data.astype(np.float64)
        if len(x) < 20 or not np.isfinite(x).all():
            return None
        k, a = aic_onset(x)
        if total is None:
            total, k_ref, start, dt = a, k, tr.stats.starttime, tr.stats.delta
        else:
            m = min(len(total), len(a))
            total = total[:m] + a[:m]
            k_ref = k_ref[:m]
    i = int(np.argmin(total))
    return start + k_ref[i] * dt


def _horizontals(path):
    st = read(str(path)).merge(method=1, fill_value=0)
    for tr in st:
        tr.stats.channel = tr.stats.channel[:-1] + {"1": "N", "2": "E"}.get(tr.stats.channel[-1], tr.stats.channel[-1])
    return st


def _dev_set():
    """Analyst evaluation (2024-2026): model P and S of the regional model, analyst S, waveform file."""
    d = pd.read_csv(config.METRICS_DIR / "real" / "analyst" / "analyst_picks_vs_model.csv")
    d = d[(d.model == "Model 3 v3 regional") & d.detected & d.model_s.notna() & d.analyst_s.notna() & d.p_err.notna()]
    d = d.assign(model_p=[str(UTCDateTime(a) + e) for a, e in zip(d.analyst_p, d.p_err)],
                 file=[str(config.PROJECT_DIR / "data" / "analyst" / "waveforms" / f"{e}_{s}.mseed")
                       for e, s in zip(d.event_id, d.station)])
    return d[["event_id", "station", "distance_km", "file", "model_p", "model_s", "analyst_s"]]


def _score(d, col):
    err = d[col] - d.analyst_s_t
    a = err.abs()
    return {"S": len(d), "within_0.5_s": round(float((a <= 0.5).mean()), 3), "within_1_s": round(float((a <= 1).mean()), 3),
            "median_abs_s": round(float(a.median()), 3), "median_signed_s": round(float(err.median()), 3),
            "off_by_2_s_or_more": round(float((a >= 2).mean()), 3)}


def evaluate(d, settings):
    """Before / after for each setting; d has file, model_p, model_s, analyst_s."""
    d = d.copy()
    d["analyst_s_t"] = [UTCDateTime(t).timestamp for t in d.analyst_s]
    d["model_s_t"] = [UTCDateTime(t).timestamp for t in d.model_s]
    rows = [{"setting": "model S (no refinement)", **_score(d, "model_s_t")}]
    cache = {}
    for name, kw in settings.items():
        out = []
        for r in d.itertuples():
            if r.file not in cache:
                cache[r.file] = _horizontals(r.file)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = refine_s(cache[r.file], r.model_p, r.model_s, **kw)
            out.append(s.timestamp if s is not None else r.model_s_t)
        d[name] = out
        rows.append({"setting": name, **_score(d, name)})
    return pd.DataFrame(rows), d


def tune():
    d = _dev_set()
    settings = {f"AIC {b:g} s before, {a:g} s after, {lo:g}-{hi:g} Hz": dict(before=b, after=a, band=(lo, hi))
                for b in (1.5, 2.5, 3.5) for a in (0.5, 1.5) for lo, hi in ((1, 10), (2, 15))}
    res, _ = evaluate(d, settings)
    RES.mkdir(parents=True, exist_ok=True)
    res.to_csv(RES / "s_refine_tuning.csv", index=False)
    print(res.to_string(index=False))


def edge_times(d, fractions=(0.3, 0.5, 0.7)):
    """Second idea: the rising edge of the model's own S curve instead of its peak.

    One 60 s window per recording, starting 15 s before the model's P (as in STEAD); around the model's S, the S
    curve's local peak; the refined S is where the curve, going back from the peak, falls below fraction x peak."""
    from . import monitor, phase
    from .continuous import _arrays
    from .data import preprocess
    det = monitor.Detector("cnn_bilstm_phase_regional.pt")
    out = {f: [] for f in fractions}
    for r in d.itertuples():
        st = _horizontals(r.file)
        w0 = UTCDateTime(r.model_p) - 15
        s_t = UTCDateTime(r.model_s)
        if s_t - w0 > 59 or len({tr.stats.channel[-1] for tr in st} & {"E", "N", "Z"}) < 3:
            for f in fractions:
                out[f].append(s_t.timestamp)
            continue
        A = _arrays(st, w0, w0 + config.N_SAMPLES / config.SAMPLING_RATE)
        x = preprocess(np.nan_to_num(A).astype(np.float32), taper=det.taper)
        c = phase.predict(det.net, x[None], det.device)[1][0, 1]
        i_s = int(round((s_t - w0) * config.SAMPLING_RATE))
        lo, hi = max(i_s - 100, 0), min(i_s + 100, len(c) - 1)
        i_pk = lo + int(np.argmax(c[lo:hi + 1]))
        for f in fractions:
            i = i_pk
            while i > 0 and c[i - 1] >= f * c[i_pk]:
                i -= 1
            out[f].append((w0 + i / config.SAMPLING_RATE).timestamp)
    return out


def tune_edge():
    d = _dev_set()
    d["analyst_s_t"] = [UTCDateTime(t).timestamp for t in d.analyst_s]
    d["model_s_t"] = [UTCDateTime(t).timestamp for t in d.model_s]
    rows = [{"setting": "model S (no refinement)", **_score(d, "model_s_t")}]
    for f, times in edge_times(d).items():
        d[f"edge {f}"] = times
        rows.append({"setting": f"rising edge of the S curve at {f:g} x peak", **_score(d, f"edge {f}")})
    res = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    res.to_csv(RES / "s_refine_edge_tuning.csv", index=False)
    print(res.to_string(index=False))


def _engine_both(det, A, t0, edge):
    """The engine on one record, S timed at the peak and at the rising edge, from ONE pass of the model."""
    from . import phase
    from .data import preprocess
    N, FS = config.N_SAMPLES, config.SAMPLING_RATE
    starts = [i for i in range(0, len(A) - N + 1, FS) if not np.isnan(A[i:i + N]).any()]
    rows = {None: [], edge: []}
    for b in range(0, len(starts), 128):
        idx = starts[b:b + 128]
        x = np.stack([preprocess(A[i:i + N].astype(np.float32), taper=det.taper) for i in idx])
        p, curves = phase.predict(det.net, x, det.device)
        for j, i in enumerate(idx):
            off = i / FS
            for e in rows:
                rows[e].append({"offset_s": off, "probability": float(p[j]), "p_peaks": det._peaks(curves[j, 0], off),
                                "s_peaks": det._peaks(curves[j, 1], off, edge=e)})
    return {e: det.events(pd.DataFrame(r), t0) for e, r in rows.items()}


def _held_out():
    """(name, file, analyst P, analyst S, crop) for the two sets never used to choose the setting."""
    out = []
    rt = config.PROJECT_DIR / "data" / "raw_test"
    p = pd.read_csv(rt / "picks.csv")
    P = p[p.kind == "P"].set_index(["event_id", "station"]).time
    S = p[p.kind == "S"].set_index(["event_id", "station"]).time
    for f in sorted((rt / "waveforms").glob("*.mseed")):
        parts = f.stem.split("_")
        key = ("_".join(parts[:2]), parts[2].split(".")[1])
        if key in P.index and key in S.index:
            out.append(("raw test, October 2026 (whole 4 min)", str(f), P[key], S[key], False))
    g = pd.read_csv(config.PROJECT_DIR / "data" / "gsd_package" / "recordings_list.csv")
    g = g[(g.instrument == "velocity") & g.analyst_p.notna() & g.analyst_s.notna()]
    for r in g.itertuples():
        out.append(("Geological Survey package, 2023-2025", str(config.PROJECT_DIR / "data" / "gsd_package" / "recordings" / r.file),
                    r.analyst_p, r.analyst_s, True))
    return out


def test(edge=0.5):
    """Held-out comparison: S at the peak (before) and at the rising edge (after), against the analysts."""
    from . import monitor
    from .continuous import _arrays
    det = monitor.Detector("cnn_bilstm_phase_regional.pt")
    det.pick_threshold = 0.15                                   # the interface's setting
    rows = []
    for k, (name, f, ap, as_, crop) in enumerate(_held_out(), 1):
        st = read(f).merge(method=1, fill_value=None)
        for tr in st:
            tr.stats.channel = tr.stats.channel[:-1] + {"1": "N", "2": "E"}.get(tr.stats.channel[-1], tr.stats.channel[-1])
        t0, t1 = max(tr.stats.starttime for tr in st), min(tr.stats.endtime + tr.stats.delta for tr in st)
        if crop:                                                 # 13 min recordings: 45 s before to 55 s after the P
            t0, t1 = max(t0, UTCDateTime(ap) - 45), min(t1, UTCDateTime(ap) + 55)
        if t1 - t0 < 70:
            continue
        evs = _engine_both(det, _arrays(st, t0, t1), t0, edge)
        tp, ts = UTCDateTime(ap), UTCDateTime(as_)
        r = {"set": name, "file": f.split("\\")[-1].split("/")[-1], "analyst_p": str(tp)[:22], "analyst_s": str(ts)[:22]}
        for e, label in ((None, "peak"), (edge, "edge")):
            best = min(evs[e], key=lambda x: abs(UTCDateTime(x.p_time) - tp)) if evs[e] else None
            ok = best is not None and abs(UTCDateTime(best.p_time) - tp) <= 3
            r[f"s_{label}"] = str(UTCDateTime(best.s_time))[:22] if ok and best.s_time else None
            r[f"s_err_{label}"] = (UTCDateTime(best.s_time) - ts) if ok and best.s_time else np.nan
            r[f"p_err_{label}"] = (UTCDateTime(best.p_time) - tp) if ok else np.nan
        rows.append(r)
        if k % 25 == 0:
            print(f"{k} recordings", flush=True)
    d = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    d.to_csv(RES / "s_refine_held_out.csv", index=False)
    summ = []
    for name, g in list(d.groupby("set")) + [("both sets", d)]:
        both = g.dropna(subset=["s_err_peak", "s_err_edge"])          # same arrivals for a fair comparison
        for label in ("peak", "edge"):
            a = both[f"s_err_{label}"].abs()
            summ.append({"set": name, "S timed at": "peak (before)" if label == "peak" else f"rising edge {edge:g} (after)",
                         "S compared": len(both), "S given": int(g[f"s_err_{label}"].notna().sum()),
                         "within_0.5_s": round(float((a <= 0.5).mean()), 3), "within_1_s": round(float((a <= 1).mean()), 3),
                         "median_abs_s": round(float(a.median()), 3),
                         "median_signed_s": round(float(both[f"s_err_{label}"].median()), 3),
                         "off_by_2_s_or_more": round(float((a >= 2).mean()), 3),
                         "P unchanged": bool((g.p_err_peak.fillna(99) == g.p_err_edge.fillna(99)).all())})
    summ = pd.DataFrame(summ)
    summ.to_csv(RES / "s_refine_held_out_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    if "--tune" in sys.argv:
        tune()
    if "--tune-edge" in sys.argv:
        tune_edge()
    if "--test" in sys.argv:
        test()
