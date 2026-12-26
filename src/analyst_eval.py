"""Picking precision on real stations, measured against independent analyst picks (EMSC bulletin, GSD and KOERI).

The EMSC event service returns, for each earthquake, the origins and phase readings sent by the contributing
agencies. For Cyprus the Geological Survey Department (GSD) sends manual P and S picks for the CQ stations, and KOERI
for its own stations. These are independent of our model: the only reference that can measure real-station picking.

Stages (each one is cached, so the script can be resumed):
1. catalogue: EMSC earthquakes in the Cyprus region (REGION, PERIOD, MIN_MAG) -> data/analyst/events.csv
2. picks: one QuakeML per event with its arrivals (data/analyst/raw/<event>.xml); manual picks of the origins
   authored by GSD or KOERI -> data/analyst/picks.csv
3. stations: network and coordinates of each picked station (FDSN station services) -> data/analyst/stations.csv
4. waveforms: 1 min before to 3 min after the origin, at each station with a P pick (KOERI, EarthScope federator,
   EIDA, as in the app) -> data/analyst/waveforms/<event>_<NET.STA>.mseed
5. evaluation: the app's engine (laboratory setting: window every 1 s, pick threshold 0.15) with Model 3 v3 and the
   regional model, on 45 s before to 55 s after the analyst P of each recording (every window contains the P); the detected arrival closest to the analyst P (within MATCH_S) is compared with the analyst P and S;
   the app's S consistency hint is checked against the analyst S. -> results/metrics/real/analyst/

Usage (from the project folder):
    python -m src.analyst_eval            (all stages; downloads only what is missing)
    python -m src.analyst_eval --eval     (evaluation only)
    python -m src.analyst_eval --download (stages 1-4 only, e.g. more recordings for src/build_cyprus_dataset.py)
    python -c "from src import analyst_eval; analyst_eval.breakdown()"   (tables only, from the saved results)
"""
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
import requests
from obspy import UTCDateTime, read
from obspy.clients.fdsn import Client, RoutingClient
from obspy.geodetics import gps2dist_azimuth

from . import config, monitor
from .continuous import _arrays

OUT = config.PROJECT_DIR / "data" / "analyst"
RES = config.METRICS_DIR / "real" / "analyst"
REGION = dict(minlatitude=34.0, maxlatitude=36.0, minlongitude=32.0, maxlongitude=35.0)   # Cyprus and its coast
PERIOD = ("2024-01-01", "2026-10-01")
MIN_MAG = 2.0
MAX_EVENTS = 250
AGENCIES = ("GSD", "KOERI")
BEFORE_S, AFTER_S = 60, 180
MATCH_S = 3.0
CROP_BEFORE_S, CROP_AFTER_S = 45, 55
BANDS = ("HH", "EH", "BH", "SH")
SOURCES = ("KOERI", "iris-federator", "eida-routing")
EMSC = "https://www.seismicportal.eu/fdsnws/event/1/query"
HEADERS = {"User-Agent": "EarthquakeMonitor/1.0 (Near East University internship)"}
MODELS = {"cnn_bilstm_phase.pt": "Model 3 v3", "cnn_bilstm_phase_regional.pt": "Model 3 v3 regional"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def catalogue():
    path = OUT / "events.csv"
    if path.exists():
        return pd.read_csv(path)
    r = requests.get(EMSC, params={**REGION, "starttime": PERIOD[0], "endtime": PERIOD[1], "minmagnitude": MIN_MAG,
                                   "format": "text", "limit": 5000, "orderby": "time"}, headers=HEADERS, timeout=120)
    r.raise_for_status()
    rows = [l.split("|") for l in r.text.strip().splitlines() if not l.startswith("#")]
    ev = pd.DataFrame([{"event_id": x[0], "time": x[1], "latitude": float(x[2]), "longitude": float(x[3]),
                        "depth_km": float(x[4]) if x[4] else np.nan, "magnitude": float(x[10]) if x[10] else np.nan}
                       for x in rows])
    ev = ev.sort_values("magnitude", ascending=False).head(MAX_EVENTS).sort_values("time").reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ev.to_csv(path, index=False)
    return ev


def _parse(xml, event_id):
    """Manual picks of the origins authored by AGENCIES: one row per (agency, station, phase)."""
    picks = {m.group(1): m.group(2) for m in re.finditer(r'<pick publicID="([^"]+)">(.*?)</pick>', xml, re.S)}
    rows = []
    for m in re.finditer(r'<origin publicID="[^"]+">(.*?)</origin>', xml, re.S):
        body = m.group(1)
        au = re.search(r"<authorURI>smi:smi-registry/organization/([^<]+)</authorURI>", body)
        if not au or au.group(1) not in AGENCIES:
            continue
        otime = re.search(r"<time>\s*<value>([^<]+)</value>", body).group(1)
        for a in re.finditer(r"<arrival[^>]*>(.*?)</arrival>", body, re.S):
            pid = re.search(r"<pickID>([^<]+)</pickID>", a.group(1))
            ph = re.search(r"<phase>([^<]+)</phase>", a.group(1))
            pk = picks.get(pid.group(1), "") if pid else ""
            sta = re.search(r'stationCode="([^"]*)"', pk)
            mode = re.search(r"<evaluationMode>([^<]+)</evaluationMode>", pk)
            tm = re.search(r"<time>\s*<value>([^<]+)</value>", pk)
            if not (sta and ph and tm) or (mode and mode.group(1) != "manual"):
                continue
            kind = ph.group(1)[0].upper()
            if kind not in "PS":
                continue
            rows.append({"event_id": event_id, "agency": au.group(1), "agency_origin": otime, "station": sta.group(1),
                         "phase": ph.group(1), "kind": kind, "time": tm.group(1)})
    return rows


def picks(ev):
    path = OUT / "picks.csv"
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, e in enumerate(ev.itertuples(), 1):
        f = raw / f"{e.event_id}.xml"
        if not f.exists():
            for attempt in range(3):
                try:
                    r = requests.get(EMSC, params={"eventid": e.event_id, "includearrivals": "true", "format": "xml"},
                                     headers=HEADERS, timeout=120)
                    if r.status_code == 200:
                        f.write_text(r.text, encoding="utf-8")
                        break
                except requests.RequestException:
                    pass
                time.sleep(5 * (attempt + 1))
            time.sleep(0.5)                                  # polite: one request at a time
        if f.exists():
            rows += _parse(f.read_text(encoding="utf-8"), e.event_id)
        if k % 25 == 0:
            log(f"picks: {k}/{len(ev)} events")
    p = pd.DataFrame(rows).drop_duplicates(["event_id", "station", "kind", "time"])
    # one P and one S per station and event; GSD preferred for the CQ stations it runs, else KOERI
    p["rank"] = p.agency.map({a: i for i, a in enumerate(AGENCIES)})
    p = p.sort_values(["event_id", "station", "kind", "rank"]).drop_duplicates(["event_id", "station", "kind"]).drop(columns="rank")
    p.to_csv(path, index=False)
    return p


def stations(codes, out=OUT):
    path = out / "stations.csv"
    known = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["station", "network", "latitude", "longitude", "source"])
    todo = sorted(set(codes) - set(known.station))
    box = dict(minlatitude=33.0, maxlatitude=37.5, minlongitude=31.0, maxlongitude=36.5)
    new = []
    for code in todo:
        for name in SOURCES:
            try:
                cl = Client(name, timeout=60) if name == "KOERI" else RoutingClient(name, timeout=60)
                inv = cl.get_stations(station=code, channel="?H?", level="station", **box)
            except Exception:
                continue
            if not len(inv) or not len(inv[0]):                  # no station of that code in the region
                continue
            net, sta = inv[0], inv[0][0]
            new.append({"station": code, "network": net.code, "latitude": sta.latitude, "longitude": sta.longitude, "source": name})
            break
    st = pd.concat([known, pd.DataFrame(new)], ignore_index=True)
    st.to_csv(path, index=False)
    log(f"stations: {len(st)} known, {len(set(codes) - set(st.station))} not found")
    return st


def _one_instrument(st):
    keys = sorted({(tr.stats.network, tr.stats.location, tr.stats.channel[:2]) for tr in st})
    for band in BANDS:
        for net, loc, b in keys:
            if b != band:
                continue
            sub = st.select(network=net, location=loc, channel=b + "?")
            if len({tr.stats.channel[-1] for tr in sub}) >= 3:
                return sub
    return None


def waveforms(ev, p, st, out=OUT, pairs=None):
    """pairs: event_id, station, network, source, time (default: every station with a P pick)."""
    wdir = out / "waveforms"
    wdir.mkdir(parents=True, exist_ok=True)
    if pairs is None:
        pairs = p[p.kind == "P"][["event_id", "station"]].drop_duplicates().merge(st, on="station").merge(ev[["event_id", "time"]], on="event_id")
    clients = {}
    done = 0
    for k, r in enumerate(pairs.itertuples(), 1):
        f = wdir / f"{r.event_id}_{r.network}.{r.station}.mseed"
        if f.exists() or (wdir / (f.name + ".missing")).exists():
            continue
        t0 = UTCDateTime(r.time)
        got = None
        for name in ([r.source] + [s for s in SOURCES if s != r.source]):
            try:
                cl = clients.setdefault(name, Client(name, timeout=90) if name == "KOERI" else RoutingClient(name, timeout=90))
                s = cl.get_waveforms(network=r.network, station=r.station, location="*", channel="?H?",
                                     starttime=t0 - BEFORE_S, endtime=t0 + AFTER_S)
                got = _one_instrument(s) if len(s) else None
            except Exception:
                got = None
            if got is not None:
                break
        if got is None:
            (wdir / (f.name + ".missing")).touch()
        else:
            got.write(str(f), format="MSEED")
            done += 1
        if k % 25 == 0:
            log(f"waveforms: {k}/{len(pairs)} pairs, {done} downloaded this run")
    return pairs


def _record(path):
    s = read(str(path)).merge(method=1, fill_value=None)
    for tr in s:
        tr.stats.channel = tr.stats.channel[:-1] + {"1": "N", "2": "E"}.get(tr.stats.channel[-1], tr.stats.channel[-1])
    if not {"E", "N", "Z"} <= {tr.stats.channel[-1] for tr in s}:
        return None, None
    t0 = max(tr.stats.starttime for tr in s)
    t1 = min(tr.stats.endtime + tr.stats.delta for tr in s)
    return _arrays(s, t0, t1), t0


def evaluate(ev, p, st):
    sys.path.insert(0, str(config.PROJECT_DIR / "app"))
    RES.mkdir(parents=True, exist_ok=True)
    dets = {}
    for f, name in MODELS.items():
        d = monitor.Detector(f)
        d.pick_threshold = 0.15
        dets[name] = d
    P = p[p.kind == "P"].set_index(["event_id", "station"]).time
    S = p[p.kind == "S"].set_index(["event_id", "station"]).time
    evx = ev.set_index("event_id")
    rows = []
    files = sorted((OUT / "waveforms").glob("*.mseed"))
    for k, f in enumerate(files, 1):
        event_id, netsta = f.stem.split("_", 1)[0] + "_" + f.stem.split("_")[1], f.stem.split("_", 2)[2]
        net, sta = netsta.split(".")
        A, t0 = _record(f)
        if A is None:
            continue
        # analyse CROP_BEFORE_S before to CROP_AFTER_S after the analyst P: every 1 s window of this span contains the P
        # (41 votes possible), as many as in the app, about 4 times faster than the whole 4 min recording. Only the
        # span is placed with the analyst P; the timing is the model's own.
        i0 = int(round((UTCDateTime(P[(event_id, sta)]) - t0 - CROP_BEFORE_S) * config.SAMPLING_RATE))
        if i0 < 0 or i0 + int((CROP_BEFORE_S + CROP_AFTER_S) * config.SAMPLING_RATE) > len(A):
            continue
        t0 = t0 + i0 / config.SAMPLING_RATE
        A = A[i0:i0 + int((CROP_BEFORE_S + CROP_AFTER_S) * config.SAMPLING_RATE)]
        e = evx.loc[event_id]
        origin = UTCDateTime(e.time)
        srow = st[st.station == sta].iloc[0]
        dist = gps2dist_azimuth(e.latitude, e.longitude, srow.latitude, srow.longitude)[0] / 1000
        tp_a = UTCDateTime(P[(event_id, sta)])
        ts_a = UTCDateTime(S[(event_id, sta)]) if (event_id, sta) in S.index else None
        base = {"event_id": event_id, "station": netsta, "magnitude": e.magnitude, "distance_km": round(dist, 1),
                "analyst_p": str(tp_a), "analyst_s": str(ts_a) if ts_a else None}
        for name, det in dets.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, events = det.run(A, t0, net, sta, step_s=1)
            best = min(events, key=lambda x: abs(UTCDateTime(x.p_time) - tp_a)) if events else None
            if best is not None and abs(UTCDateTime(best.p_time) - tp_a) > MATCH_S:
                best = None
            row = {**base, "model": name, "detected": best is not None}
            if best is not None:
                row.update({"p_err": UTCDateTime(best.p_time) - tp_a, "p_votes": best.p_votes,
                            "model_s": best.s_time, "s_err": (UTCDateTime(best.s_time) - ts_a) if (best.s_time and ts_a) else np.nan})
                if best.s_time:
                    # the app's S consistency hint, with the EMSC origin and epicentre
                    tp_o, ts_o = UTCDateTime(best.p_time) - origin, UTCDateTime(best.s_time) - origin
                    p_min, p_max = dist / 7.0 - 1.0, (dist ** 2 + 40.0 ** 2) ** 0.5 / 5.0 + 2.0
                    if 0.5 <= tp_o and p_min <= tp_o <= p_max:
                        delta = ts_o - 1.73 * tp_o
                        row["s_hint"] = "ok" if abs(delta) <= 1.0 + 0.10 * tp_o else ("late" if delta > 0 else "early")
            rows.append(row)
        if k % 25 == 0:
            log(f"evaluation: {k}/{len(files)} recordings")
    d = pd.DataFrame(rows)
    d.to_csv(RES / "analyst_picks_vs_model.csv", index=False)
    summary(d)
    return d


def summary(d):
    out = []
    for name, x in d.groupby("model"):
        pe, se = x.p_err.abs(), x.s_err.abs()
        has_s = x.analyst_s.notna()
        out.append({"model": name, "station-events with analyst P": len(x), "with analyst S": int(has_s.sum()),
                    "P found (within 3 s)": round(x.detected.mean(), 3),
                    "P within 0.5 s": round((pe <= 0.5).sum() / len(x), 3), "P within 1 s": round((pe <= 1.0).sum() / len(x), 3),
                    "P median abs error (s)": round(pe.median(), 3), "P median error (bias, s)": round(x.p_err.median(), 3),
                    "S within 0.5 s": round((se <= 0.5).sum() / max(has_s.sum(), 1), 3),
                    "S within 1 s": round((se <= 1.0).sum() / max(has_s.sum(), 1), 3),
                    "S missing (analyst S, no model S)": round((has_s & x.model_s.isna()).sum() / max(has_s.sum(), 1), 3),
                    "S median abs error (s)": round(se.median(), 3), "S median error (bias, s)": round(x.s_err.median(), 3),
                    "events": x.event_id.nunique(), "stations": x.station.nunique()})
    s = pd.DataFrame(out)
    s.to_csv(RES / "analyst_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.T.to_string())
    # the app's S hint against the analyst S
    h = d[d.s_hint.notna() & d.s_err.notna()] if "s_hint" in d else pd.DataFrame()
    if len(h):
        h = h.assign(s_ok=h.s_err.abs() <= 0.5)
        t = pd.crosstab(h.s_hint, h.s_ok.map({True: "analyst S within 0.5 s", False: "analyst S further"}), margins=True)
        t.to_csv(RES / "analyst_s_hint_check.csv")
        print("\nApp S hint vs analyst S:\n" + t.to_string())


def breakdown():
    """Results by contributing agency, distance and magnitude, and the cross-validated S bias correction test."""
    d = pd.read_csv(RES / "analyst_picks_vs_model.csv")
    p = pd.read_csv(OUT / "picks.csv")
    ag = p[p.kind == "P"].set_index(["event_id", "station"]).agency
    d["agency"] = [ag.get((e, s.split(".")[1])) for e, s in zip(d.event_id, d.station)]
    d["distance"] = pd.cut(d.distance_km, [0, 50, 100, 150, 250, 1000], labels=["< 50", "50-100", "100-150", "150-250", ">= 250"])
    d["magnitude_bin"] = pd.cut(d.magnitude, [0, 2.5, 3.0, 3.5, 9], labels=["< 2.5", "2.5-3", "3-3.5", ">= 3.5"])

    def stats(x):
        f = x[x.detected]
        hs = x.analyst_s.notna()
        return pd.Series({"station-events": len(x), "P found": x.detected.mean(), "P within 0.5 s (found)": (f.p_err.abs() <= 0.5).mean(),
                          "P within 1 s (found)": (f.p_err.abs() <= 1).mean(), "P median abs error (s)": f.p_err.abs().median(),
                          "with analyst S": int(hs.sum()), "S within 0.5 s": (x.s_err.abs() <= 0.5).sum() / max(hs.sum(), 1),
                          "S within 1 s": (x.s_err.abs() <= 1).sum() / max(hs.sum(), 1), "S median abs error (s)": x.s_err.abs().median(),
                          "S median error (bias, s)": x.s_err.median()})
    parts = [d.groupby(["model", c], observed=True).apply(stats).reset_index().rename(columns={c: "group"}).assign(by=c)
             for c in ["agency", "distance", "magnitude_bin"]]
    pd.concat(parts).round(3).to_csv(RES / "analyst_breakdown.csv", index=False)

    # S bias by model S - P, learnt on half of the earthquakes, tested on the other half (50 random splits)
    x = d[(d.model == "Model 3 v3 regional") & d.s_err.notna() & d.model_s.notna()].copy()
    x["sp"] = [float(UTCDateTime(s) - (UTCDateTime(a) + e)) for s, a, e in zip(x.model_s, x.analyst_p, x.p_err)]
    bins = [3, 6, 9, 12, 40]
    events, rng, res = np.array(sorted(x.event_id.unique())), np.random.default_rng(0), []
    for _ in range(50):
        rng.shuffle(events)
        half = set(events[: len(events) // 2])
        tr, te = x[x.event_id.isin(half)], x[~x.event_id.isin(half)]
        off = tr.groupby(pd.cut(tr.sp, bins), observed=True).s_err.median()
        corr = te.s_err - pd.cut(te.sp, bins).map(off).astype(float).fillna(0.0)
        res.append({"S within 0.5 s before": (te.s_err.abs() <= .5).mean(), "after": (corr.abs() <= .5).mean(),
                    "S within 1 s before": (te.s_err.abs() <= 1).mean(), "after ": (corr.abs() <= 1).mean(),
                    "S median abs error before": te.s_err.abs().median(), "after  ": corr.abs().median()})
    r = pd.DataFrame(res)
    r.to_csv(RES / "analyst_s_bias_correction_cv.csv", index=False)
    off = x.groupby(pd.cut(x.sp, bins), observed=True).s_err.median()
    off.rename("median S error (s)").to_csv(RES / "analyst_s_bias_by_s_minus_p.csv")
    print(r.mean().round(3).to_string())
    print("offsets by model S - P:", off.round(2).to_dict())


def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    ev = catalogue()
    log(f"catalogue: {len(ev)} events (M >= {MIN_MAG}, {PERIOD[0]} to {PERIOD[1]})")
    if "--eval" in sys.argv:
        p, st = pd.read_csv(OUT / "picks.csv"), pd.read_csv(OUT / "stations.csv")
    else:
        p = picks(ev)
        log(f"picks: {len(p)} manual picks ({(p.kind == 'P').sum()} P, {(p.kind == 'S').sum()} S), "
            f"{p.event_id.nunique()} events, {p.station.nunique()} stations, agencies {p.agency.value_counts().to_dict()}")
        st = stations(p.station.unique())
        waveforms(ev, p, st)
    if "--download" in sys.argv:          # downloads only: the saved evaluation (114 earthquakes) is left as it is
        return
    evaluate(ev, p, st)
    breakdown()


if __name__ == "__main__":
    main()
