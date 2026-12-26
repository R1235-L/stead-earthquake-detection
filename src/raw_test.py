"""Test of the model on raw station recordings never used by the project, compared with the analysts.

Ram's request (2026-10-27): take raw recordings straight from the stations (not a prepared dataset, not the live
stream), give them to the model, see what it answers, and compare. Everything here is new to the project: the
earthquakes are after the period of src/analyst_eval.py (which ended on 2026-10-01).

1. earthquakes: EMSC catalogue, Cyprus region, magnitude >= 2.0, from 2026-10-01 -> data/raw_test/events.csv;
2. truth: the manual P and S picks of the GSD and KOERI analysts published with each event (EMSC) -> picks.csv;
3. recordings: 1 min before to 3 min after the origin, at every station with an analyst P (KOERI, EarthScope, EIDA),
   raw MiniSEED as the data centre sends it -> data/raw_test/waveforms/;
4. noise: 4 min recordings of the same stations at random quiet times (no catalogued earthquake in the eastern
   Mediterranean within 10 min, no M >= 5 anywhere within 30 min before) -> data/raw_test/noise/;
5. the model, exactly as in the interface: the WHOLE 4 min recording, a 60 s window every second, Model 3 v3
   regional, pick threshold 0.15. No analyst time is used to place anything;
6. comparison: an earthquake recording is found when the model gives a P within 3 s of the analyst P; a noise
   recording is a false alarm when the model detects any earthquake in it. Confusion matrix, metrics, P and S errors
   -> results/metrics/real/raw_test/ and docs/raw_test_results.xlsx (opens in Excel).

Caveat: "noise" means no catalogued earthquake; the catalogue misses the smallest ones, so a false alarm can be a
real micro-earthquake.

Usage (from the project folder):
    python -m src.raw_test            (all stages; downloads only what is missing)
    python -m src.raw_test --eval     (comparison only, from the files already downloaded)
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd
import requests
from obspy import UTCDateTime
from obspy.clients.fdsn import Client, RoutingClient
from obspy.geodetics import gps2dist_azimuth

from . import analyst_eval as ae
from . import config, monitor

OUT = config.PROJECT_DIR / "data" / "raw_test"
RES = config.METRICS_DIR / "real" / "raw_test"
XLSX = config.PROJECT_DIR / "docs" / "raw_test_results.xlsx"
START = "2026-10-01"
MIN_MAG = 2.0
N_NOISE = 60
SEED = 42
MODEL_FILE, PICK_THRESHOLD, STEP_S = "cnn_bilstm_phase_regional.pt", 0.15, 1     # the interface's model and setting
log = ae.log


def _emsc(**params):
    r = requests.get(ae.EMSC, params={"format": "text", "limit": 5000, **params}, headers=ae.HEADERS, timeout=120)
    if r.status_code == 204:
        return pd.DataFrame(columns=["event_id", "time", "latitude", "longitude", "depth_km", "magnitude"])
    r.raise_for_status()
    rows = [l.split("|") for l in r.text.strip().splitlines() if not l.startswith("#")]
    return pd.DataFrame([{"event_id": x[0], "time": x[1], "latitude": float(x[2]), "longitude": float(x[3]),
                          "depth_km": float(x[4]) if x[4] else np.nan, "magnitude": float(x[10]) if x[10] else np.nan}
                         for x in rows])


def catalogue(end):
    ev = _emsc(**ae.REGION, starttime=START, endtime=end, minmagnitude=MIN_MAG, orderby="time")
    ev.to_csv(OUT / "events.csv", index=False)
    return ev


def picks(ev):
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in ev.itertuples():
        f = raw / f"{e.event_id}.xml"
        if not f.exists():
            r = requests.get(ae.EMSC, params={"eventid": e.event_id, "includearrivals": "true", "format": "xml"},
                             headers=ae.HEADERS, timeout=120)
            if r.status_code == 200:
                f.write_text(r.text, encoding="utf-8")
            time.sleep(0.5)
        if f.exists():
            rows += ae._parse(f.read_text(encoding="utf-8"), e.event_id)
    p = pd.DataFrame(rows, columns=["event_id", "agency", "agency_origin", "station", "phase", "kind", "time"])
    p["rank"] = p.agency.map({a: i for i, a in enumerate(ae.AGENCIES)})
    p = p.sort_values(["event_id", "station", "kind", "rank"]).drop_duplicates(["event_id", "station", "kind"])
    p = p.drop(columns="rank")
    p.to_csv(OUT / "picks.csv", index=False)
    return p


def stations(codes):
    known = pd.read_csv(config.PROJECT_DIR / "data" / "analyst" / "stations.csv")
    todo = sorted(set(codes) - set(known.station))
    box = dict(minlatitude=33.0, maxlatitude=37.5, minlongitude=31.0, maxlongitude=36.5)
    new = []
    for code in todo:
        for name in ae.SOURCES:
            try:
                cl = Client(name, timeout=60) if name == "KOERI" else RoutingClient(name, timeout=60)
                inv = cl.get_stations(station=code, channel="?H?", level="station", **box)
            except Exception:
                continue
            if len(inv) and len(inv[0]):
                new.append({"station": code, "network": inv[0].code, "latitude": inv[0][0].latitude,
                            "longitude": inv[0][0].longitude, "source": name})
                break
    st = pd.concat([known, pd.DataFrame(new)], ignore_index=True)
    st = st[st.station.isin(codes)]
    st.to_csv(OUT / "stations.csv", index=False)
    return st


def _download(clients, net, sta, source, t0, t1, path):
    if path.exists() or path.with_suffix(".missing").exists():
        return path.exists()
    for name in [source] + [s for s in ae.SOURCES if s != source]:
        try:
            cl = clients.setdefault(name, Client(name, timeout=90) if name == "KOERI" else RoutingClient(name, timeout=90))
            s = cl.get_waveforms(network=net, station=sta, location="*", channel="?H?", starttime=t0, endtime=t1)
            got = ae._one_instrument(s) if len(s) else None
        except Exception:
            got = None
        if got is not None:
            got.write(str(path), format="MSEED")
            return True
    path.with_suffix(".missing").touch()
    return False


def waveforms(ev, p, st):
    wdir = OUT / "waveforms"
    wdir.mkdir(parents=True, exist_ok=True)
    pairs = (p[p.kind == "P"][["event_id", "station"]].drop_duplicates().merge(st, on="station")
             .merge(ev[["event_id", "time"]], on="event_id"))
    clients, ok = {}, 0
    for k, r in enumerate(pairs.itertuples(), 1):
        t0 = UTCDateTime(r.time)
        ok += _download(clients, r.network, r.station, r.source, t0 - ae.BEFORE_S, t0 + ae.AFTER_S,
                        wdir / f"{r.event_id}_{r.network}.{r.station}.mseed")
        if k % 25 == 0:
            log(f"earthquake recordings: {k}/{len(pairs)}")
    log(f"earthquake recordings: {ok} of {len(pairs)} available")


def noise(end):
    """Random quiet 4 min recordings of the stations that gave earthquake recordings."""
    ndir = OUT / "noise"
    ndir.mkdir(parents=True, exist_ok=True)
    have = sorted({f.stem.split("_", 2)[2] for f in (OUT / "waveforms").glob("*.mseed")})
    st = pd.read_csv(OUT / "stations.csv")
    st["code"] = st.network + "." + st.station
    st = st[st.code.isin(have)]
    regional = _emsc(minlatitude=30, maxlatitude=40, minlongitude=24, maxlongitude=40, starttime=START, endtime=end)
    world = _emsc(starttime=START, endtime=end, minmagnitude=5.0)
    quakes_r = np.array([UTCDateTime(t).timestamp for t in regional.time])
    quakes_w = np.array([UTCDateTime(t).timestamp for t in world.time])
    rng = np.random.default_rng(SEED)
    t_lo, t_hi = UTCDateTime(START).timestamp, UTCDateTime(end).timestamp - 3600
    clients, rows, tries = {}, [], 0
    while len(rows) < N_NOISE and tries < 6 * N_NOISE:
        tries += 1
        t = float(rng.uniform(t_lo, t_hi))
        if (np.abs(quakes_r - t) < 600).any() or ((t - quakes_w > -60) & (t - quakes_w < 1800)).any():
            continue                                    # a catalogued earthquake could be in the recording
        s = st.iloc[int(rng.integers(len(st)))]
        t0 = UTCDateTime(round(t))
        f = ndir / f"noise_{t0.strftime('%Y%m%dT%H%M%S')}_{s.code}.mseed"
        if _download(clients, s.network, s.station, s.source, t0, t0 + ae.BEFORE_S + ae.AFTER_S, f):
            rows.append({"file": f.name, "station": s.code, "start": str(t0)})
    pd.DataFrame(rows).to_csv(OUT / "noise.csv", index=False)
    log(f"noise recordings: {len(rows)}")


def _model():
    det = monitor.Detector(MODEL_FILE)
    det.pick_threshold = PICK_THRESHOLD
    return det


def _run(det, path):
    A, t0 = ae._record(path)
    if A is None or len(A) < config.N_SAMPLES:
        return None, None
    win, events = det.run(A, t0, step_s=STEP_S)
    return events, (float(win.probability.max()) if len(win) else np.nan)


def evaluate():
    ev, p, st = (pd.read_csv(OUT / f) for f in ("events.csv", "picks.csv", "stations.csv"))
    det = _model()
    P = p[p.kind == "P"].set_index(["event_id", "station"]).time
    S = p[p.kind == "S"].set_index(["event_id", "station"]).time
    evx = ev.set_index("event_id")
    rows = []
    files = sorted((OUT / "waveforms").glob("*.mseed"))
    for k, f in enumerate(files, 1):
        parts = f.stem.split("_")
        event_id, netsta = "_".join(parts[:2]), parts[2]
        sta = netsta.split(".")[1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            events, pmax = _run(det, f)
        if events is None:
            continue
        e, s = evx.loc[event_id], st[st.station == sta].iloc[0]
        tp = UTCDateTime(P[(event_id, sta)])
        ts = UTCDateTime(S[(event_id, sta)]) if (event_id, sta) in S.index else None
        best = min(events, key=lambda x: abs(UTCDateTime(x.p_time) - tp)) if events else None
        found = best is not None and abs(UTCDateTime(best.p_time) - tp) <= ae.MATCH_S
        row = {"truth": "earthquake", "recording": f.name, "event_id": event_id, "origin_time": e.time,
               "magnitude": e.magnitude, "station": netsta,
               "distance_km": round(gps2dist_azimuth(e.latitude, e.longitude, s.latitude, s.longitude)[0] / 1000, 1),
               "max_probability": round(pmax, 4), "model_events": len(events),
               "model_says": "earthquake" if events else "noise", "found": found,
               "analyst_p": str(tp)[:22], "model_p": str(UTCDateTime(best.p_time))[:22] if found else None,
               "p_error_s": round(UTCDateTime(best.p_time) - tp, 2) if found else np.nan,
               "analyst_s": str(ts)[:22] if ts else None,
               "model_s": str(UTCDateTime(best.s_time))[:22] if found and best.s_time else None,
               "s_error_s": round(UTCDateTime(best.s_time) - ts, 2) if found and best.s_time and ts else np.nan}
        rows.append(row)
        if k % 25 == 0:
            log(f"model on earthquake recordings: {k}/{len(files)}")
    nz = pd.read_csv(OUT / "noise.csv") if (OUT / "noise.csv").exists() else pd.DataFrame(columns=["file"])
    for r in nz.itertuples():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            events, pmax = _run(det, OUT / "noise" / r.file)
        if events is None:
            continue
        rows.append({"truth": "noise", "recording": r.file, "station": r.station, "origin_time": r.start,
                     "max_probability": round(pmax, 4), "model_events": len(events),
                     "model_says": "earthquake" if events else "noise", "found": None,
                     "model_p": "; ".join(str(UTCDateTime(x.p_time))[:22] for x in events) or None})
    d = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    d.to_csv(RES / "raw_test_recordings.csv", index=False)
    report(d, ev, p)
    return d


def report(d, ev, p):
    eq, nz = d[d.truth == "earthquake"], d[d.truth == "noise"]
    tp, fn = int(eq.found.sum()), int((~eq.found.astype(bool)).sum())
    fp, tn = int((nz.model_says == "earthquake").sum()), int((nz.model_says == "noise").sum())
    cm = pd.DataFrame({"model: earthquake": [tp, fp], "model: noise": [fn, tn]},
                      index=["truth: earthquake (analyst P)", "truth: noise (no catalogued earthquake)"])
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f = eq[eq.found.astype(bool)]
    pe, se = f.p_error_s.abs(), f.s_error_s.dropna().abs()
    summary = pd.DataFrame([
        ("Period (new to the project)", f"{START} to {str(UTCDateTime())[:10]}"),
        ("Earthquakes (EMSC, Cyprus region, M >= 2.0)", f"{ev.event_id.nunique()} in the catalogue, "
                                                       f"{eq.event_id.nunique()} with analyst picks and recordings"),
        ("Earthquake recordings (whole 4 min, raw)", len(eq)),
        ("Noise recordings (whole 4 min, raw)", len(nz)),
        ("Recall: earthquakes found (P within 3 s of the analyst)", f"{rec:.3f} ({tp} of {tp + fn})"),
        ("Precision", f"{prec:.3f}"),
        ("F1", f"{2 * prec * rec / (prec + rec):.3f}" if prec + rec else "-"),
        ("False alarms on noise recordings", f"{fp} of {len(nz)}"),
        ("Accuracy (earthquake and noise recordings)", f"{(tp + tn) / max(len(d), 1):.3f}"),
        ("P error: median |model - analyst|", f"{pe.median():.2f} s"),
        ("P within 0.5 s of the analyst (found earthquakes)", f"{(pe <= 0.5).mean():.3f}"),
        ("S given by the model and the analyst", len(se)),
        ("S error: median |model - analyst|", f"{se.median():.2f} s" if len(se) else "-"),
        ("S within 1 s of the analyst", f"{(se <= 1).mean():.3f}" if len(se) else "-"),
    ], columns=["Measure", "Value"])
    eq = eq.assign(mag_bin=pd.cut(eq.magnitude, [0, 2.5, 3, 10], labels=["M < 2.5", "M 2.5-3", "M >= 3"]),
                   dist_bin=pd.cut(eq.distance_km, [0, 50, 100, 150, 1000], labels=["< 50 km", "50-100 km", "100-150 km", ">= 150 km"]))
    by = pd.concat([eq.groupby(c, observed=True).agg(recordings=("found", "size"), found=("found", "mean"),
                                                     p_err_median=("p_error_s", lambda x: x.abs().median()))
                    .reset_index().rename(columns={c: "group"}) for c in ("mag_bin", "dist_bin")]).round(3)
    RES.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RES / "raw_test_summary.csv", index=False)
    cm.to_csv(RES / "raw_test_confusion_matrix.csv")
    by.to_csv(RES / "raw_test_by_group.csv", index=False)
    with pd.ExcelWriter(XLSX) as xl:
        summary.to_excel(xl, sheet_name="Summary", index=False)
        cm.to_excel(xl, sheet_name="Confusion matrix")
        by.to_excel(xl, sheet_name="By magnitude and distance", index=False)
        d[d.truth == "earthquake"].drop(columns=["truth"]).to_excel(xl, sheet_name="Earthquake recordings", index=False)
        d[d.truth == "noise"][["recording", "station", "origin_time", "max_probability", "model_events", "model_says",
                               "model_p"]].rename(columns={"origin_time": "start"}).to_excel(xl, sheet_name="Noise recordings", index=False)
    print(summary.to_string(index=False))
    print(cm.to_string())
    print(by.to_string(index=False))
    log(f"-> {XLSX}")


def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    end = str(UTCDateTime() - 3 * 86400)[:19]       # analysts publish their picks after a few days
    if "--eval" not in sys.argv:
        ev = catalogue(end)
        log(f"catalogue: {len(ev)} earthquakes M >= {MIN_MAG} from {START} to {end[:10]}")
        p = picks(ev)
        log(f"analyst picks: {len(p)} ({p[p.kind == 'P'].event_id.nunique()} earthquakes with a P)")
        st = stations(set(p.station))
        waveforms(ev, p, st)
        noise(end)
    evaluate()


if __name__ == "__main__":
    main()
