"""Real-data test set: earthquakes and noise recorded by KOERI broadband stations in northern Cyprus.

Sources (all public):
- Waveforms: Kandilli Observatory and Earthquake Research Institute (KOERI), network KO, FDSN dataselect
  https://eida.koeri.boun.edu.tr
- Earthquake list: EMSC catalogue (https://www.seismicportal.eu), cross-checked with the USGS catalogue
- Theoretical P arrival times: TauP with the iasp91 Earth model (ObsPy)

Windows are prepared like STEAD: 60 s, 100 Hz, three components in E, N, Z order, raw counts.
Each earthquake recording gives two windows: "standard" (P arrival 5-9 s into the window, as in STEAD)
and "shifted" (P arrival 15-40 s in, as on a continuous station). Noise windows are taken at random
times with no catalogued earthquake nearby and no large earthquake anywhere in the world shortly before.

Every downloaded file is kept in data/real/raw/ with its SHA-256 fingerprint, so the test set can be
re-checked independently.

Usage (from the project folder):
    python -m src.realdata catalogs
    python -m src.realdata download
    python -m src.realdata windows
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
from obspy.taup import TauPyModel
from scipy.signal import butter, sosfiltfilt

from . import config

REAL_DIR = config.PROJECT_DIR / "data" / "real"
RAW_DIR = REAL_DIR / "raw"
START, END = UTCDateTime("2024-10-15"), UTCDateTime("2026-10-14")
BOX = dict(minlatitude=32.5, maxlatitude=37.5, minlongitude=30.5, maxlongitude=37.0)
STATIONS = {  # KO broadband (HH) stations in northern Cyprus
    "LFK": (35.283, 33.533), "EREN": (35.529, 34.174), "LEF": (35.112, 32.843),
    "MAGT": (35.170, 33.871), "HSY": (35.292, 33.097),
}
MAX_DIST_KM = 200
SEED = 2026


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _events_to_df(cat, source):
    rows = []
    for e in cat:
        o = e.preferred_origin() or e.origins[0]
        m = e.preferred_magnitude() or (e.magnitudes[0] if e.magnitudes else None)
        rows.append({"source": source, "event_id": str(e.resource_id).split("/")[-1].split("=")[-1],
                     "time": str(o.time), "latitude": o.latitude, "longitude": o.longitude,
                     "depth_km": (o.depth or 0) / 1000, "magnitude": m.mag if m else np.nan,
                     "magnitude_type": m.magnitude_type if m else ""})
    return pd.DataFrame(rows)


def catalogs():
    """Targets (EMSC M>=2.5 near Cyprus), USGS cross-check, and the exclusion lists for noise windows."""
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    emsc, usgs = Client("EMSC", timeout=300), Client("USGS", timeout=300)
    targets = _events_to_df(emsc.get_events(starttime=START, endtime=END, minmagnitude=2.5, **BOX), "EMSC")
    log(f"EMSC targets M>=2.5: {len(targets)}")

    us = _events_to_df(usgs.get_events(starttime=START, endtime=END, minmagnitude=2.5, **BOX), "USGS")
    matched = []
    for _, r in targets.iterrows():
        t = UTCDateTime(r.time)
        cand = us[(us.time.map(UTCDateTime) - t).abs() <= 20] if len(us) else us
        ok = any(gps2dist_azimuth(r.latitude, r.longitude, c.latitude, c.longitude)[0] / 1000 <= 50 for _, c in cand.iterrows())
        matched.append(ok)
    targets["in_usgs"] = matched
    log(f"USGS events in the same box: {len(us)}; EMSC targets also in USGS (20 s, 50 km): {sum(matched)}")
    targets.to_csv(REAL_DIR / "catalog_targets_emsc.csv", index=False)
    us.to_csv(REAL_DIR / "catalog_usgs_crosscheck.csv", index=False)

    # Exclusion lists for noise: every local event (any magnitude) and large events worldwide
    local = []
    t = START
    while t < END:  # month by month to keep each request small
        t2 = min(t + 31 * 86400, END)
        local.append(_events_to_df(emsc.get_events(starttime=t, endtime=t2, minlatitude=30, maxlatitude=40,
                                                   minlongitude=26, maxlongitude=42), "EMSC"))
        t = t2
    local = pd.concat(local, ignore_index=True)
    world = _events_to_df(usgs.get_events(starttime=START - 86400, endtime=END, minmagnitude=5.5), "USGS")
    local.to_csv(REAL_DIR / "catalog_exclusion_local.csv", index=False)
    world.to_csv(REAL_DIR / "catalog_exclusion_world.csv", index=False)
    log(f"Exclusion lists: {len(local)} local events (any magnitude), {len(world)} M>=5.5 worldwide")


def _plan():
    """Event-station pairs with theoretical P arrival, plus noise requests, in one table."""
    targets = pd.read_csv(REAL_DIR / "catalog_targets_emsc.csv")
    taup = TauPyModel("iasp91")
    rows = []
    for _, e in targets.iterrows():
        for sta, (la, lo) in STATIONS.items():
            dist = gps2dist_azimuth(e.latitude, e.longitude, la, lo)[0] / 1000
            if dist > MAX_DIST_KM:
                continue
            arr = taup.get_travel_times(source_depth_in_km=max(e.depth_km, 0.0), distance_in_degree=kilometers2degrees(dist),
                                        phase_list=["p", "P", "Pn", "Pg"])
            p = UTCDateTime(e.time) + min(a.time for a in arr)
            rows.append({"kind": "earthquake", "station": sta, "event_id": e.event_id, "origin_time": e.time,
                         "p_time": str(p), "magnitude": e.magnitude, "distance_km": round(dist, 1),
                         "depth_km": e.depth_km, "req_start": str(p - 45), "req_end": str(p + 75)})
    ev = pd.DataFrame(rows)

    local = pd.read_csv(REAL_DIR / "catalog_exclusion_local.csv").time.map(lambda s: UTCDateTime(s).timestamp).values
    world = pd.read_csv(REAL_DIR / "catalog_exclusion_world.csv").time.map(lambda s: UTCDateTime(s).timestamp).values
    rng = np.random.default_rng(SEED)
    noise = []
    for sta, n in ev.station.value_counts().items():
        added = 0
        while added < n:
            t = START.timestamp + rng.random() * (END - START - 3600)
            # no local event in the 15 min before or 5 min after, no M>=5.5 anywhere in the 2 h before
            if np.any((local > t - 900) & (local < t + 300)) or np.any((world > t - 7200) & (world < t + 300)):
                continue
            noise.append({"kind": "noise", "station": sta, "req_start": str(UTCDateTime(t)), "req_end": str(UTCDateTime(t + 70))})
            added += 1
    plan = pd.concat([ev, pd.DataFrame(noise)], ignore_index=True)
    plan["request_id"] = [f"{r.kind[:2]}_{r.station}_{UTCDateTime(r.req_start).strftime('%Y%m%dT%H%M%S')}" for r in plan.itertuples()]
    return plan


def download(max_tries=3):
    """Download every request once into data/real/raw (resumable: existing files are skipped)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    plan_path = REAL_DIR / "plan.csv"
    plan = pd.read_csv(plan_path) if plan_path.exists() else _plan()
    plan.to_csv(plan_path, index=False)
    ko = Client("KOERI", timeout=120)
    status_path = REAL_DIR / "download_status.csv"
    status = pd.read_csv(status_path).set_index("request_id")["status"].to_dict() if status_path.exists() else {}
    todo = [r for r in plan.itertuples() if not (RAW_DIR / f"{r.request_id}.mseed").exists() and status.get(r.request_id) != "no_data"]
    log(f"Plan: {len(plan)} requests ({(plan.kind == 'earthquake').sum()} earthquake, {(plan.kind == 'noise').sum()} noise); to download: {len(todo)}")
    start = time.time()
    for k, r in enumerate(todo, 1):
        for attempt in range(1, max_tries + 1):
            try:
                st = ko.get_waveforms("KO", r.station, "*", "HH?", UTCDateTime(r.req_start), UTCDateTime(r.req_end))
                st.write(str(RAW_DIR / f"{r.request_id}.mseed"), format="MSEED")
                status[r.request_id] = "ok"
                break
            except Exception as e:
                if "No data" in str(e) or "204" in str(e):
                    status[r.request_id] = "no_data"
                    break
                status[r.request_id] = f"error: {type(e).__name__}"
                time.sleep(5 * attempt)
        if k % 25 == 0 or k == len(todo):
            pd.Series(status, name="status").rename_axis("request_id").to_csv(status_path)
            ok = sum(v == "ok" for v in status.values())
            log(f"{k}/{len(todo)} requests | ok {ok} | no data {sum(v == 'no_data' for v in status.values())} "
                f"| errors {sum(str(v).startswith('error') for v in status.values())} | {(time.time() - start) / 60:.1f} min")


def _to_array(st, t0):
    """60 s window from t0 as a float32 (6000, 3) array in E, N, Z order, or None if incomplete."""
    st = st.copy().merge(method=0)
    if any(np.ma.isMaskedArray(tr.data) for tr in st):
        return None
    out = []
    for comp in ("E", "N", "Z"):
        tr = st.select(component=comp)
        if len(tr) != 1:
            return None
        tr = tr[0]
        if tr.stats.sampling_rate != config.SAMPLING_RATE:
            tr.resample(config.SAMPLING_RATE)
        tr.trim(t0, t0 + config.N_SAMPLES / config.SAMPLING_RATE - 1 / config.SAMPLING_RATE, nearest_sample=True)
        if tr.stats.npts != config.N_SAMPLES:
            return None
        out.append(tr.data.astype(np.float32))
    return np.stack(out, axis=1)


def windows():
    """Cut the 60 s windows, compute SNR for earthquakes, and save the test set with its provenance."""
    plan = pd.read_csv(REAL_DIR / "plan.csv")
    rng = np.random.default_rng(SEED)
    sos = butter(4, config.BANDPASS_HZ, btype="bandpass", fs=config.SAMPLING_RATE, output="sos")
    X, rows = [], []
    for r in plan.itertuples():
        f = RAW_DIR / f"{r.request_id}.mseed"
        if not f.exists():
            continue
        st = read(str(f))
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        base = {"request_id": r.request_id, "station": r.station, "sha256": sha, "kind": r.kind}
        if r.kind == "noise":
            t0 = UTCDateTime(r.req_start) + 5
            w = _to_array(st, t0)
            if w is not None:
                X.append(w)
                rows.append({**base, "window": "noise", "label": 0, "start": str(t0)})
            continue
        p = UTCDateTime(r.p_time)
        for wname, lo, hi in [("standard", 5, 9), ("shifted", 15, 40)]:
            off = float(rng.uniform(lo, hi))
            w = _to_array(st, p - off)
            if w is None:
                continue
            z = sosfiltfilt(sos, w[:, 2] - w[:, 2].mean())
            i = int(round(off * config.SAMPLING_RATE))
            sig = np.sqrt(np.mean(z[i:i + 400] ** 2))
            pre = np.sqrt(np.mean(z[max(0, i - 1000):i - 200] ** 2)) if i > 300 else np.nan
            X.append(w)
            rows.append({**base, "window": wname, "label": 1, "start": str(p - off), "p_offset_s": round(off, 2),
                         "magnitude": r.magnitude, "distance_km": r.distance_km, "depth_km": r.depth_km,
                         "event_id": r.event_id, "origin_time": r.origin_time,
                         "snr_db": round(20 * np.log10(sig / pre), 1) if pre and pre > 0 else np.nan})
    meta = pd.DataFrame(rows)
    np.save(REAL_DIR / "windows_X.npy", np.stack(X).astype(np.float32))
    meta.to_csv(REAL_DIR / "windows_meta.csv", index=False)
    summary = meta.groupby("window").agg(windows=("label", "size"), stations=("station", "nunique"))
    log(f"Saved {len(meta)} windows\n{summary}")
    info = {"created": str(UTCDateTime()), "period": [str(START), str(END)], "stations": STATIONS,
            "max_distance_km": MAX_DIST_KM, "windows": meta.window.value_counts().to_dict(),
            "sources": {"waveforms": "KOERI network KO (DOI 10.7914/SN/KO)", "catalog": "EMSC, cross-checked with USGS",
                        "travel_times": "TauP iasp91"}}
    json.dump(info, open(REAL_DIR / "info.json", "w"), indent=2)


if __name__ == "__main__":
    {"catalogs": catalogs, "download": download, "windows": windows}[sys.argv[1]]()
