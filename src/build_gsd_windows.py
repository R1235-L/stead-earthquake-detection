"""Cut the Cyprus data packages into labelled 60 s windows, earthquake or noise, like STEAD (Ram, 2026-10-30).

Why: to test the binary output of the model (probability + remark) on real Cyprus recordings it never saw, with the
true answer known for every window, as in STEAD.

Sources: the packages split by src/split_package.py, one file per earthquake, station and instrument:
data/gsd_package/ (12 earthquakes M4.0-5.3, 2023-2025) and data/gsd_package2/ (M3.2 of 2026-10-10).

Rules:
- earthquake window: 60 s holding the analyst P (GSD, KOERI or ISC), placed at a random time 5 to 25 s after the
  window start (STEAD: median 7 s); only files with an analyst P;
- noise window: 60 s at a random place BEFORE the earthquake, ending at least NOISE_MARGIN_S before its origin
  (the P arrives after the origin); the part after the earthquake is never used (coda, aftershocks); no earthquake
  of the EMSC catalogue in REGION_BOX within 2 min before or inside the window, and no M >= 5 anywhere in the
  30 min before its end (as src/raw_test.py);
- every window: three components, no gap, no flat component; one earthquake and one noise window per file at most;
- random places drawn with a seed per file: running the script again gives the same windows.

Output, data/gsd_windows/:
- earthquake/ and noise/: one CSV per window (columns sample, time_s, E, N, Z, raw counts) with "# key: value" lines
  that the interface reads (true label, P and S sample, start time, station), so it shows the true answer next to
  the model's; seismometers in the folder itself, accelerometers in its accelerometers/ subfolder (the model never
  saw an earthquake on an accelerometer in STEAD);
- windows_list.csv: one row per window (opens in Excel); README.md.

Usage (from the project folder):
    python -m src.build_gsd_windows
"""
import hashlib
import warnings

import numpy as np
import pandas as pd
import requests
from obspy import UTCDateTime, read

from . import analyst_eval as ae
from . import config

DATA = config.PROJECT_DIR / "data"
PACKAGES = {"GSD package 1 (2023-2025)": DATA / "gsd_package", "GSD package 2 (2026-10-10)": DATA / "gsd_package2"}
OUT = DATA / "gsd_windows"
WINDOW_S = 60
P_OFFSET_S = (5, 25)
NOISE_MARGIN_S = 10
REGION_BOX = dict(minlatitude=30, maxlatitude=40, minlongitude=24, maxlongitude=40)   # as src/raw_test.py
GLOBAL_MIN_MAG, GLOBAL_BEFORE_S = 5.0, 1800
REGIONAL_BEFORE_S = 120
ROLE = "FROM ELSEWHERE: Cyprus Geological Survey data package, never used to train this model, a fair test"
ACCEL_NOTE = ("; ACCELEROMETER: in STEAD the model saw accelerometers record noise only, never an earthquake, so a "
              "missed earthquake here can come from that")


def catalogue(t0, t1, **params):
    """EMSC origins (UTCDateTime, magnitude) between t0 and t1."""
    r = requests.get(ae.EMSC, params={"format": "text", "starttime": str(t0)[:19], "endtime": str(t1)[:19], **params},
                     headers=ae.HEADERS, timeout=120)
    if r.status_code == 204 or not r.text.strip():
        return []
    r.raise_for_status()
    rows = [l.split("|") for l in r.text.strip().splitlines() if not l.startswith("#")]
    return [(UTCDateTime(x[1]), float(x[10]) if x[10] else None) for x in rows]


def quiet(t0, t1, regional, world):
    """No regional earthquake from 2 min before t0 to t1, no M >= 5 anywhere in the 30 min before t1."""
    return (not any(t0 - REGIONAL_BEFORE_S <= t <= t1 for t, _ in regional)
            and not any(t1 - GLOBAL_BEFORE_S <= t <= t1 for t, _ in world))


def window(st, t0):
    """Three components E, N, Z from t0 to t0 + WINDOW_S without gap or flat component, else None."""
    w = st.slice(t0, t0 + WINDOW_S).copy().merge(method=1, fill_value=None)
    comps = {}
    for tr in w:
        c = {"1": "N", "2": "E"}.get(tr.stats.channel[-1], tr.stats.channel[-1])
        comps[c] = tr
    if not {"E", "N", "Z"} <= set(comps):
        return None
    trs = [comps[c] for c in "ENZ"]
    fs = trs[0].stats.sampling_rate
    n = int(round(WINDOW_S * fs))
    if any(tr.stats.sampling_rate != fs or len(tr.data) < n or np.ma.is_masked(tr.data[:n]) or np.ptp(tr.data[:n]) == 0
           or abs(tr.stats.starttime - t0) > 1 / fs for tr in trs):
        return None
    return np.column_stack([np.asarray(tr.data[:n], dtype=float) for tr in trs]), fs, trs[0].stats.starttime


def write_csv(path, x, fs, start, meta):
    head = "".join(f"# {k}: {v}\n" for k, v in meta.items() if v is not None)
    df = pd.DataFrame({"sample": np.arange(len(x)), "time_s": np.round(np.arange(len(x)) / fs, 4),
                       "E": x[:, 0], "N": x[:, 1], "Z": x[:, 2]})
    with open(path, "w", newline="") as f:
        f.write(head)
        df.to_csv(f, index=False, float_format="%.6g")


def folder_of(label, accel):
    return f"{label}/accelerometers" if accel else label


def main():
    warnings.filterwarnings("ignore")
    for d in ("earthquake", "noise"):
        (OUT / d / "accelerometers").mkdir(parents=True, exist_ok=True)
    rows = []
    for package, folder in PACKAGES.items():
        lst = pd.read_csv(folder / "recordings_list.csv")
        for origin, g in lst.groupby("earthquake_origin_utc"):
            o = UTCDateTime(origin)
            starts = [UTCDateTime(t) for t in g.recording_start]
            t_lo, t_hi = min(starts) - GLOBAL_BEFORE_S, o
            regional = catalogue(t_lo, t_hi, **REGION_BOX)
            world = catalogue(t_lo, t_hi, minmagnitude=GLOBAL_MIN_MAG)
            for r in g.itertuples():
                st = read(str(folder / "recordings" / r.file))
                rng = np.random.default_rng(int(hashlib.md5(r.file.encode()).hexdigest()[:8], 16))
                band = r.channels[:2]
                accel = r.instrument == "acceleration"
                base = {"package": package, "earthquake_origin_utc": origin, "magnitude": r.magnitude,
                        "station": r.station, "instrument": r.instrument, "band": band, "distance_km": r.distance_km,
                        "source_file": r.file}
                net, sta = r.station.split(".")
                meta = {"source": "GSD", "network_code": net, "receiver_code": sta,
                        "role": ROLE + (ACCEL_NOTE if accel else "")}
                # earthquake window
                if isinstance(r.analyst_p, str):
                    p = UTCDateTime(r.analyst_p)
                    t0 = p - rng.uniform(*P_OFFSET_S)
                    got = window(st, t0)
                    if got:
                        x, fs, start = got
                        s = UTCDateTime(r.analyst_s) if isinstance(r.analyst_s, str) else None
                        p_smp = round((p - start) * fs)
                        s_smp = round((s - start) * fs) if s is not None and 0 <= (s - start) < WINDOW_S else None
                        name = f"{r.file.removesuffix('.mseed')}_earthquake.csv"
                        where = folder_of("earthquake", accel)
                        write_csv(OUT / where / name, x, fs, start,
                                  {"trace_name": name.removesuffix(".csv"), "trace_category": "earthquake_local", **meta,
                                   "trace_start_time": str(start)[:23], "sampling_rate": fs, "p_arrival_sample": p_smp,
                                   "s_arrival_sample": s_smp, "source_magnitude": r.magnitude,
                                   "source_distance_km": r.distance_km})
                        rows.append({"file": f"{where}/{name}", "label": "earthquake", "true_value": 1, **base,
                                     "sampling_rate_hz": fs, "window_start_utc": str(start)[:23],
                                     "p_in_window_s": round(p_smp / fs, 2),
                                     "s_in_window_s": round(s_smp / fs, 2) if s_smp is not None else None,
                                     "analyst_p": r.analyst_p, "analyst_s": r.analyst_s})
                # noise window, before the earthquake
                rec_start = UTCDateTime(r.recording_start) + 1
                latest = o - NOISE_MARGIN_S - WINDOW_S
                for _ in range(20):
                    if latest <= rec_start:
                        break
                    t0 = rec_start + rng.uniform(0, latest - rec_start)
                    if not quiet(t0, t0 + WINDOW_S, regional, world):
                        continue
                    got = window(st, t0)
                    if got:
                        x, fs, start = got
                        name = f"{r.file.removesuffix('.mseed')}_noise.csv"
                        where = folder_of("noise", accel)
                        write_csv(OUT / where / name, x, fs, start,
                                  {"trace_name": name.removesuffix(".csv"), "trace_category": "noise", **meta,
                                   "trace_start_time": str(start)[:23], "sampling_rate": fs})
                        rows.append({"file": f"{where}/{name}", "label": "noise", "true_value": 0, **base,
                                     "sampling_rate_hz": fs, "window_start_utc": str(start)[:23],
                                     "seconds_before_origin": round(o - (start + WINDOW_S), 1)})
                        break
            print(f"{package} {origin}: {len(g)} files, regional events {len(regional)}, M>=5 worldwide {len(world)}",
                  flush=True)
    lst = pd.DataFrame(rows)
    lst.to_csv(OUT / "windows_list.csv", index=False)
    print(lst.groupby(["label", "instrument"]).size().to_string())
    print(f"{len(lst)} windows -> {OUT}")


if __name__ == "__main__":
    main()
