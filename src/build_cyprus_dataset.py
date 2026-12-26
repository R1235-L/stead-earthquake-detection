"""Cyprus fine-tuning dataset: real recordings of the region with the analysts' P and S picks.

Why: on real Cyprus stations the model's S is often wrong by 2 s or more, and more often with distance (3% under
50 km, 23% at 50-150 km, src/s_refine.py). It learnt S on STEAD (mostly local earthquakes, North America); at
regional distance the S wave train is more complex and the model takes a later, stronger S energy, where the
analyst marks the first S onset. A rule on the output (rising edge, AIC) did not fix it: the model must see
examples of the region with the right answer. This dataset gives them, for the fine-tuning notebook 10.

Sources, read together:
- data/analyst (src/analyst_eval.py): EMSC catalogue of the Cyprus region (2024-01 to 2026-10, M >= 2), the manual
  picks of the Geological Survey Department (GSD) and KOERI analysts published with each earthquake, and 4 min
  recordings at the KO, CQ and GE stations (1 min before to 3 min after the origin);
- data/analyst_isc (src/isc_download.py, option B, Ram 2026-10-29): the same for 2018-2023 from the ISC Reviewed
  Bulletin (event ids <date>_ISC<evid>; the reporting agency is not given, agency = "ISC").

Labels, per station and earthquake: the earliest P-type pick (P, Pg, Pn) and the earliest S-type pick (S, Sg, Sn),
i.e. the first arrival of each wave, what an analyst marks. Recordings without an analyst S are not used: an absent
S label would teach the model that there is no S.

Quality checks (gross errors only; the analysts' times are the truth otherwise):
- S - P between S_P_RATIO times the S - P predicted for the distance by the regional travel times (src/locate.py);
  1% of the pairs are outside on each side (another phase or a wrong association);
- P within P_MAX_RES_S of the time predicted from the agency's own origin (e.g. a time shifted by hours);
- several readings of one kind for the station (ISC: several agencies) at most MAX_READING_SPREAD_S apart;
- S within WADATI_MAX_S of the Wadati line of its earthquake (S - P against the P time over the stations, a robust
  line per earthquake with at least WADATI_MIN_PAIRS stations): independent of the catalogue location, which is
  poorer for the small ISC earthquakes (2026-10-29: S - P more than 3 s from the predicted one for 17.7% of the ISC
  pairs against 4.1% of EMSC, but more than 3 s from the Wadati line for only 2.4% against 1.2%).

Other earthquakes: the EMSC catalogue (every magnitude, wide box) gives the predicted P and S of every other
earthquake at the station; their intervals are stored in `other_arrivals` and no window ever contains them
(an earthquake without a label would teach the model to ignore it). Aftershock sequences make this necessary.

Split, fixed before any training, by earthquake (one earthquake never sits in two sets):
- test: the earthquakes of Ram's Geological Survey package (data/gsd_package, 11 found in the catalogue), plus
  about TEST_PCT % of the others; the raw test of October 2026 (data/raw_test) is after the period, also never used;
- validation: about VAL_PCT %; train: the rest.
The set of an earthquake depends only on its id (CRC32 hash), so it does not change when more recordings are
downloaded later.

Storage: whole recordings, not windows: {set}_X.npy (n, 24000, 3) float16, each recording minus its mean and divided by
its largest absolute value (column scale_counts), NaN in gaps. Every window is scaled again by the preprocessing, so the
division changes nothing for the model; float16 keeps 3 significant digits of every sample (as the compact dataset)
and halves the upload. The windows are cut and preprocessed when used (src/cyprus.py). Plus {set}_meta.csv, info.json, the base model
(cnn_bilstm_phase_regional.pt, so the Kaggle notebook finds it) and dataset-metadata.json for Kaggle.

Usage (from the project folder):
    python -m src.build_cyprus_dataset
"""
import json
import os
import shutil
import warnings
import zlib

import numpy as np
import pandas as pd
import requests
from obspy import UTCDateTime, read
from obspy.geodetics import gps2dist_azimuth

from . import analyst_eval as ae
from . import config, cyprus, locate
from .continuous import _arrays

SOURCES = (config.PROJECT_DIR / "data" / "analyst", config.PROJECT_DIR / "data" / "analyst_isc")
OUT = config.PROJECT_DIR / "data" / "cyprus"
CATALOGUE_START = "2017-12-01"
ISC_SAME_EVENT = (6.0, 50.0)                   # an EMSC entry within 6 s and 50 km of an ISC earthquake is the same one
MAX_READING_SPREAD_S = 1.0                      # several readings of one kind further apart: ambiguous label
WADATI_MIN_PAIRS, WADATI_MAX_S = 5, 3.0
BASE_MODEL = "cnn_bilstm_phase_regional.pt"
KAGGLE_SLUG = "stead-cyprus-analyst"


def kaggle_username():
    """Kaggle account that owns the dataset: KAGGLE_USERNAME, else the username in ~/.kaggle/kaggle.json."""
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    settings = os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")
    if os.path.exists(settings):
        with open(settings, encoding="utf-8") as f:
            return json.load(f)["username"]
    return "your-kaggle-username"
S_P_RATIO = (0.6, 1.6)
P_MAX_RES_S = 10.0
TEST_PCT, VAL_PCT = 15, 15
CATALOGUE_BOX = dict(minlatitude=31.0, maxlatitude=39.0, minlongitude=27.0, maxlongitude=38.0)
OTHER_BEFORE_S, OTHER_AFTER_S = 3.0, 30.0      # kept free around another earthquake: predicted P - 3 s to S + 30 s (coda)
# another earthquake counts if its magnitude >= a + b x distance (km): M 2.5 at 100 km, 3.5 at 200 km, 4.5 at 300 km
# (rough visibility on these stations; the raw test missed M 2.0-2.6 beyond 94 km), or if it is at most
# MAG_BELOW_MAIN below the recorded earthquake (seen at the station since the analysts picked it). Unknown magnitude: counted
VISIBLE_MAG = (1.5, 0.01)
MAG_BELOW_MAIN = 1.0
FS = config.SAMPLING_RATE


def waveform_file(recording):
    """Whole MiniSEED of a dataset recording: ISC earthquakes (ids <date>_ISC<evid>) are in data/analyst_isc."""
    return SOURCES["_ISC" in recording] / "waveforms" / recording


def load_sources():
    """events, picks and stations of every source that exists, concatenated."""
    found = [s for s in SOURCES if (s / "picks.csv").exists()]
    events = pd.concat([pd.read_csv(s / "events.csv") for s in found], ignore_index=True).drop_duplicates("event_id")
    picks = pd.concat([pd.read_csv(s / "picks.csv") for s in found], ignore_index=True)
    stations = pd.concat([pd.read_csv(s / "stations.csv") for s in found], ignore_index=True).drop_duplicates("station")
    return events, picks, stations


def _set_of(event_id, test_events):
    if event_id in test_events:
        return "test"
    h = zlib.crc32(event_id.encode()) % 100
    return "test" if h < TEST_PCT else "val" if h < TEST_PCT + VAL_PCT else "train"


def gsd_package_events(events):
    """Event ids of the earthquakes of Ram's GSD package (origin within 30 s)."""
    path = config.PROJECT_DIR / "data" / "gsd_package" / "recordings_list.csv"
    if not path.exists():
        return set()
    t = pd.to_datetime(events.time, utc=True, format="ISO8601")
    out = set()
    for o in pd.to_datetime(pd.read_csv(path).earthquake_origin_utc.unique(), utc=True):
        d = (t - o).dt.total_seconds().abs()
        if d.min() < 30:
            out.add(events.event_id[d.idxmin()])
    return out


def catalogue():
    """EMSC earthquakes of every magnitude around Cyprus over the period (cached): the other earthquakes.
    The cache of the first build starts 2023-12; the months before (back to CATALOGUE_START) are added to it."""
    path = OUT / "emsc_catalogue.csv"
    old = pd.read_csv(path) if path.exists() else None
    end = "2026-11-01"
    if old is not None:
        first = pd.Timestamp(old.time.min())
        end = (first.tz_localize(None) if first.tzinfo else first).to_period("M").start_time.strftime("%Y-%m-%d")
        if end <= CATALOGUE_START:
            return old
    rows = []
    months = pd.date_range(CATALOGUE_START, end, freq="MS")
    for a, b in zip(months[:-1], months[1:]):                  # month by month: one query is capped at 20,000 events
        r = requests.get(ae.EMSC, params={**CATALOGUE_BOX, "starttime": a.strftime("%Y-%m-%d"), "endtime": b.strftime("%Y-%m-%d"),
                                          "format": "text", "limit": 20000}, headers=ae.HEADERS, timeout=180)
        if r.status_code == 204:                                 # no event that month
            continue
        r.raise_for_status()
        rows += [l.split("|") for l in r.text.strip().splitlines() if not l.startswith("#")]
    cat = pd.DataFrame([{"event_id": x[0], "time": x[1], "latitude": float(x[2]), "longitude": float(x[3]),
                         "depth_km": float(x[4]) if x[4] else 10.0, "magnitude": float(x[10]) if x[10] else np.nan}
                        for x in rows])
    if old is not None:
        cat = pd.concat([cat, old], ignore_index=True)
    cat = cat.drop_duplicates("event_id")                       # an event can come back in two monthly answers
    OUT.mkdir(parents=True, exist_ok=True)
    cat.to_csv(path, index=False)
    return cat


def labels(events, picks, stations, tt):
    """One row per station and earthquake with an analyst P and S that pass the checks."""
    p = picks.copy()
    p["t"] = pd.to_datetime(p.time, utc=True, format="ISO8601")
    if "isc_residual_s" not in p:
        p["isc_residual_s"] = np.nan
    # the earliest pick of each kind, as a whole row (groupby.first would mix rows where a column is empty)
    first = p.sort_values("t", kind="stable").drop_duplicates(["event_id", "station", "kind"])
    P = first[first.kind == "P"].set_index(["event_id", "station"])
    S = first[first.kind == "S"].set_index(["event_id", "station"])
    d = P[["t", "phase", "agency", "agency_origin", "isc_residual_s"]].join(
        S[["t", "phase", "agency", "isc_residual_s"]], rsuffix="_s", how="inner").reset_index()
    ev, st = events.set_index("event_id"), stations.drop_duplicates("station").set_index("station")
    d = d[d.event_id.isin(ev.index) & d.station.isin(st.index)].copy()
    d["network"] = st.network.reindex(d.station).values
    for col in ("latitude", "longitude", "depth_km", "magnitude", "time"):
        d[f"event_{col}"] = ev[col].reindex(d.event_id).values
    d["distance_km"] = [gps2dist_azimuth(a, b, st.latitude[s], st.longitude[s])[0] / 1000
                        for a, b, s in zip(d.event_latitude, d.event_longitude, d.station)]
    hyp = np.hypot(d.distance_km, d.event_depth_km.fillna(10))
    d["s_minus_p"] = (d.t_s - d.t).dt.total_seconds()
    d["s_minus_p_predicted"] = tt(hyp, "S") - tt(hyp, "P")
    d["p_residual"] = (d.t - pd.to_datetime(d.agency_origin, utc=True, format="ISO8601")).dt.total_seconds() - tt(hyp, "P")
    ratio = d.s_minus_p / d.s_minus_p_predicted
    spread = p.groupby(["event_id", "station", "kind"]).t.agg(lambda t: (t.max() - t.min()).total_seconds())
    ambiguous = {k[:2] for k, v in spread.items() if v > MAX_READING_SPREAD_S}
    d["check"] = np.where(~ratio.between(*S_P_RATIO), "S - P inconsistent with distance",
                          np.where(d.p_residual.abs() > P_MAX_RES_S, "P far from the agency's origin",
                                   np.where([k in ambiguous for k in zip(d.event_id, d.station)],
                                            "readings of one kind more than 1 s apart", "ok")))
    d["wadati_res"] = wadati_residuals(d[d.check == "ok"]).reindex(d.index)
    d.loc[d.wadati_res.abs() > WADATI_MAX_S, "check"] = "S off the Wadati line of its earthquake"
    return d


def wadati_residuals(d):
    """S - P minus the robust Wadati line of its earthquake (NaN with fewer than WADATI_MIN_PAIRS stations)."""
    from scipy.stats import theilslopes
    out = pd.Series(np.nan, index=d.index)
    for _, g in d.groupby("event_id"):
        if len(g) < WADATI_MIN_PAIRS:
            continue
        x = (g.t - g.t.min()).dt.total_seconds()
        slope, icpt, _, _ = theilslopes(g.s_minus_p, x)
        out[g.index] = g.s_minus_p - (icpt + slope * x)
    return out


def other_arrivals(cat, event_id, origin, magnitude, sta_lat, sta_lon, rec_start, tt, ev_lat=None, ev_lon=None):
    """Intervals 'a-b;...' (samples of the recording) around the predicted arrivals of the other earthquakes."""
    t = pd.to_datetime(cat.time, utc=True, format="ISO8601")
    o = pd.Timestamp(str(origin))
    near = cat[((t - o).dt.total_seconds().between(-400, cyprus.AFTER_S + 10)) & (cat.event_id != event_id)
               & ((t - o).dt.total_seconds().abs() > 2)]                  # the same earthquake under another id
    if "_ISC" in event_id and ev_lat is not None:
        # an ISC earthquake is in the EMSC catalogue under another id, with an origin that can differ by a few seconds
        dt = (pd.to_datetime(near.time, utc=True, format="ISO8601") - o).dt.total_seconds().abs()
        km = np.array([gps2dist_azimuth(ev_lat, ev_lon, a, b)[0] / 1000 for a, b in zip(near.latitude, near.longitude)])
        near = near[~((dt <= ISC_SAME_EVENT[0]).to_numpy() & (km <= ISC_SAME_EVENT[1]))]
    out = []
    for r in near.itertuples():
        km = gps2dist_azimuth(r.latitude, r.longitude, sta_lat, sta_lon)[0] / 1000
        if r.magnitude < min(VISIBLE_MAG[0] + VISIBLE_MAG[1] * km, magnitude - MAG_BELOW_MAIN):   # too small to be seen
            continue
        hyp = float(np.hypot(km, r.depth_km))
        t0 = UTCDateTime(str(r.time)) - rec_start
        a = int((t0 + float(tt(np.array([hyp]), "P")[0]) - OTHER_BEFORE_S) * FS)
        b = int((t0 + float(tt(np.array([hyp]), "S")[0]) + OTHER_AFTER_S) * FS)
        if b > 0 and a < cyprus.REC_SAMPLES:
            out.append(f"{max(a, 0)}-{min(b, cyprus.REC_SAMPLES)}")
    return ";".join(out)


def recording(path, start):
    """(REC_SAMPLES, 3) E N Z at 100 Hz from start, NaN in gaps (as the app reads it), minus the mean and divided by the
    largest absolute value; returns (float16 array, scale in counts, band)."""
    st = read(str(path)).merge(method=1, fill_value=None)
    for tr in st:
        tr.stats.channel = tr.stats.channel[:-1] + {"1": "N", "2": "E"}.get(tr.stats.channel[-1], tr.stats.channel[-1])
    A = _arrays(st, start, start + cyprus.REC_SAMPLES / FS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        A = A - np.nanmean(A, axis=0, keepdims=True)
        scale = float(np.nanmax(np.abs(A)))
    return (A / scale).astype(np.float16), scale, st[0].stats.channel[:2]


def main():
    events, picks, stations = load_sources()
    tt = locate.TravelTimes()
    cat = catalogue()
    test_events = gsd_package_events(events)
    d = labels(events, picks, stations, tt)
    print(f"{len(d)} station-earthquake pairs with an analyst P and S; checks: {d.check.value_counts().to_dict()}")
    rows, arrays, skipped = [], [], {}
    for r in d.itertuples():
        f = waveform_file(f"{r.event_id}_{r.network}.{r.station}.mseed")
        if r.check != "ok":
            skipped[r.check] = skipped.get(r.check, 0) + 1
            continue
        if not f.exists():
            skipped["recording not downloaded or not available"] = skipped.get("recording not downloaded or not available", 0) + 1
            continue
        start = UTCDateTime(str(r.event_time)) - cyprus.BEFORE_S
        try:
            A, scale, band = recording(f, start)
        except Exception as exc:
            skipped[f"unreadable ({type(exc).__name__})"] = skipped.get(f"unreadable ({type(exc).__name__})", 0) + 1
            continue
        p = (UTCDateTime(r.t.timestamp()) - start) * FS
        s = (UTCDateTime(r.t_s.timestamp()) - start) * FS
        st = stations.drop_duplicates("station").set_index("station").loc[r.station]
        other = other_arrivals(cat, r.event_id, r.event_time, r.event_magnitude, st.latitude, st.longitude, start, tt,
                               r.event_latitude, r.event_longitude)
        eq, nz = cyprus.valid_starts(A, p, s, cyprus.parse_intervals(other))
        if len(eq) == 0:
            skipped["no clean window with the P (gap or another earthquake)"] = skipped.get("no clean window with the P (gap or another earthquake)", 0) + 1
            continue
        arrays.append(A)
        rows.append({"recording": f.name, "event_id": r.event_id, "set": _set_of(r.event_id, test_events),
                     "test_reason": "Geological Survey package earthquake" if r.event_id in test_events else "",
                     "network": r.network, "station": r.station, "band": band, "origin": str(r.event_time),
                     "scale_counts": scale, "magnitude": r.event_magnitude, "depth_km": r.event_depth_km, "distance_km": round(r.distance_km, 1),
                     "p_time": r.t.isoformat(), "s_time": r.t_s.isoformat(), "p_phase": r.phase, "s_phase": r.phase_s,
                     "p_agency": r.agency, "s_agency": r.agency_s, "p_sample": round(p, 1), "s_sample": round(s, 1),
                     "s_minus_p": round(r.s_minus_p, 2), "s_minus_p_predicted": round(r.s_minus_p_predicted, 2),
                     "source": "ISC" if "_ISC" in r.event_id else "EMSC", "s_isc_residual": r.isc_residual_s_s,
                     "wadati_res": round(r.wadati_res, 2) if pd.notna(r.wadati_res) else np.nan,
                     "other_arrivals": other, "noise_windows_possible": bool(len(nz))})
    meta = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    X = np.stack(arrays)
    info = {"source": "data/analyst (EMSC 2024-2026, manual GSD and KOERI picks) and data/analyst_isc (ISC Reviewed Bulletin "
                      "2018-2023), KO/CQ/GE recordings, see src/build_cyprus_dataset.py",
            "recording_seconds": cyprus.BEFORE_S + cyprus.AFTER_S, "dtype": "float16, each recording minus its mean / its largest absolute value (scale_counts), NaN in gaps",
            "base_model": BASE_MODEL, "test_events_gsd_package": sorted(test_events), "skipped": skipped, "sets": {}}
    for s in ("train", "val", "test"):
        k = (meta["set"] == s).to_numpy()
        np.save(OUT / f"{s}_X.npy", X[k])
        meta[k].reset_index(drop=True).to_csv(OUT / f"{s}_meta.csv", index=False)
        m = meta[k]
        info["sets"][s] = {"recordings": int(k.sum()), "earthquakes": int(m.event_id.nunique()), "stations": int(m.station.nunique()),
                           "median_distance_km": float(m.distance_km.median()) if len(m) else None,
                           "beyond_50_km": int((m.distance_km > 50).sum())}
        print(f"{s:5s}: {k.sum():5d} recordings, {m.event_id.nunique():3d} earthquakes, {m.station.nunique():2d} stations, "
              f"{(m.distance_km > 50).sum()} beyond 50 km")
    print("skipped:", skipped)
    json.dump(info, open(OUT / "info.json", "w"), indent=2)
    shutil.copy2(config.MODELS_DIR / BASE_MODEL, OUT / BASE_MODEL)
    json.dump({"title": "STEAD internship Cyprus analyst picks", "id": f"{kaggle_username()}/{KAGGLE_SLUG}",
               "licenses": [{"name": "other"}]}, open(OUT / "dataset-metadata.json", "w"), indent=2)
    print(f"saved in {OUT} ({sum(f.stat().st_size for f in OUT.glob('*')) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
