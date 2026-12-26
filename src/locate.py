"""Locate an earthquake from the P and S arrival times picked at several stations, and test it on Cyprus.

How: grid search. For every candidate point (latitude, longitude, depth) the travel time to each station is read
from a table; the origin time is the median of (observed arrival - travel time); the misfit is the mean absolute
residual. The point with the smallest misfit is the location. Picks that disagree by more than a few seconds are
dropped one by one (a wrong pick must not drag the location away).

Travel times: an empirical table measured in Cyprus, the median travel time of the analyst picks (GSD, KOERI) against
the EMSC origins, in 5 km bins of hypocentral distance. The apparent velocity grows with distance (P about 5.8 km/s
within 50 km, 6.8 km/s at 250-400 km, where the fastest P travels in the mantle, Pn), so one constant velocity
does not fit. The table is measured on the events that the model evaluation did NOT use (126 of 240), and the
location is tested on the other 114: the test events never served to build the table.

Test (python -m src.locate --eval): locate the 114 Cyprus earthquakes of data/analyst/ with
- the analyst picks (checks the method itself),
- the regional model's P and S (results/metrics/real/analyst/analyst_picks_vs_model.csv, all stations),
- the model's picks at the stations of the live monitor only (KO stations of northern Cyprus and GE.CSS),
and compare with the EMSC epicentre, depth and origin time -> results/metrics/real/location/.

Usage (from the project folder):
    python -m src.locate --calibrate     (travel-time table -> data/analyst/travel_times.csv)
    python -m src.locate --eval
"""
import sys

import numpy as np
import pandas as pd

from . import config

DATA = config.PROJECT_DIR / "data" / "analyst"
TABLE = DATA / "travel_times.csv"
RES = config.METRICS_DIR / "real" / "location"
MODEL_PICKS = config.METRICS_DIR / "real" / "analyst" / "analyst_picks_vs_model.csv"
BIN_KM = 5
KM_PER_DEG = 111.19
S_WEIGHT = 0.5                    # S picks are less precise (model S often 0.5-2 s late): half the weight of P
MAX_RES_S = {"P": 2.0, "S": 3.0}  # residual beyond which a pick is dropped (worst first)
MIN_STATIONS = 3                  # stations with a P needed to locate
LIVE_STATIONS = {"KO.AKDN", "KO.AKIN", "KO.EREN", "KO.HSY", "KO.LEF", "KO.LFK", "KO.MAGT", "GE.CSS"}


def _km(lat1, lon1, lat2, lon2):
    """Epicentral distance in km (flat-earth approximation, fine below a few hundred km)."""
    return KM_PER_DEG * np.hypot(lat2 - lat1, (lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2)))


def _times(series):
    """ISO times -> seconds since 1970 (independent of the datetime unit pandas picks: ns, us or ms)."""
    return (pd.to_datetime(series, utc=True, format="ISO8601") - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy()


# ---------------------------------------------------------------- travel-time table

def calibrate(exclude_events):
    """Median analyst travel time per 5 km of hypocentral distance, for P and S, without the excluded events."""
    ev, pk, st = (pd.read_csv(DATA / f) for f in ("events.csv", "picks.csv", "stations.csv"))
    d = pk[~pk.event_id.isin(exclude_events)].merge(ev, on="event_id", suffixes=("", "_origin")).merge(st, on="station",
                                                                                                     suffixes=("", "_sta"))
    d["tt"] = _times(d.time) - _times(d.time_origin)
    d["hyp"] = np.hypot(_km(d.latitude, d.longitude, d.latitude_sta, d.longitude_sta), d.depth_km)
    rows = []
    for kind in ("P", "S"):
        x = d[(d.kind == kind) & (d.tt > 0)]
        b = (x.hyp // BIN_KM).astype(int)
        med = x.groupby(b).tt.agg(["median", "size"])
        med = med[med["size"] >= 5]
        for k, r in med.iterrows():
            rows.append({"phase": kind, "hyp_km": (k + 0.5) * BIN_KM, "tt_s": r["median"], "picks": int(r["size"])})
    table = pd.DataFrame(rows)
    table.to_csv(TABLE, index=False)
    used = d.event_id.nunique()
    print(f"travel-time table from {used} events, {len(d):,} picks -> {TABLE}")
    print("fitted lines:", TravelTimes(table).describe())
    return table


class TravelTimes:
    """Travel time (s) of P or S for a hypocentral distance (km): straight lines fitted to the Cyprus table.

    P: the direct wave through the crust (Pg, bins up to 120 km) and the wave refracted along the top of the mantle
    (Pn, bins from 180 km), whichever arrives first. S: one line (bins up to 150 km; few S are picked farther).
    Lines, not the raw bins: a bin with few picks can be wrong (12.5 km: 5.2 s from 16 picks, more than the 3.4 s
    at 17.5 km), and the travel time must grow with distance.
    """

    def __init__(self, table=None):
        table = pd.read_csv(TABLE) if table is None else table

        def line(t, lo, hi):
            x = t[t.hyp_km.between(lo, hi) & (t.picks >= 10)]
            return np.polyfit(x.hyp_km, x.tt_s, 1, w=np.sqrt(x.picks))      # (seconds per km, intercept)
        p, s = table[table.phase == "P"], table[table.phase == "S"]
        self.lines = {"P": [line(p, 0, 120), line(p, 180, 400)], "S": [line(s, 0, 150)]}

    def __call__(self, hyp_km, kind):
        return np.min([icpt + slope * np.asarray(hyp_km) for slope, icpt in self.lines[kind]], axis=0)

    def describe(self):
        return "; ".join(f"{k} {name}: {1 / a:.2f} km/s + {b:.2f} s" for k, names in (("P", ("crust", "mantle")), ("S", ("crust",)))
                         for name, (a, b) in zip(names, self.lines[k]))


# ---------------------------------------------------------------- grid search

def _search(picks, tt, lat_grid, lon_grid, dep_grid):
    """Best point of a grid: (misfit, lat, lon, depth, origin time, residuals)."""
    la, lo, de = np.meshgrid(lat_grid, lon_grid, dep_grid, indexing="ij")
    la, lo, de = la.ravel(), lo.ravel(), de.ravel()
    epi = _km(la[:, None], lo[:, None], picks.lat.to_numpy()[None], picks.lon.to_numpy()[None])
    hyp = np.hypot(epi, de[:, None])
    pred = np.where(picks.kind.to_numpy()[None] == "P", tt(hyp, "P"), tt(hyp, "S"))
    obs = picks.t.to_numpy()[None]
    w = np.where(picks.kind.to_numpy() == "P", 1.0, S_WEIGHT)
    t0 = np.median(obs - pred, axis=1)                    # origin time that fits the picks best at each point
    res = obs - pred - t0[:, None]
    misfit = (np.abs(res) * w).sum(axis=1) / w.sum()
    i = int(np.argmin(misfit))
    return misfit[i], la[i], lo[i], de[i], t0[i], res[i]


def locate(picks, tt):
    """picks: DataFrame with station, kind (P/S), t (epoch s), lat, lon. Returns a dict, or None if < 3 stations.

    Coarse grid (0.05 degree, 4 km in depth) over the stations' area +/- 1.5 degree, then a fine grid (0.01 degree,
    1 km) around the best point. Picks with a residual beyond MAX_RES_S are dropped, worst first, and the search redone.
    """
    picks = picks.dropna(subset=["t", "lat", "lon"]).reset_index(drop=True)     # one missing time spoils the whole grid
    dropped = []
    while picks[picks.kind == "P"].station.nunique() >= MIN_STATIONS:
        lat0, lat1 = picks.lat.min() - 1.5, picks.lat.max() + 1.5
        lon0, lon1 = picks.lon.min() - 1.5, picks.lon.max() + 1.5
        m, la, lo, de, t0, res = _search(picks, tt, np.arange(lat0, lat1, 0.05), np.arange(lon0, lon1, 0.05),
                                         np.arange(0, 41, 4.0))
        m, la, lo, de, t0, res = _search(picks, tt, np.arange(la - 0.06, la + 0.061, 0.01),
                                         np.arange(lo - 0.06, lo + 0.061, 0.01), np.arange(max(0, de - 4), de + 4.1, 1.0))
        limit = picks.kind.map(MAX_RES_S).to_numpy()
        bad = np.abs(res) / limit
        if bad.max() <= 1:
            az = np.degrees(np.arctan2((picks.lon - lo) * np.cos(np.radians(la)), picks.lat - la)) % 360
            az = np.sort(az[picks.kind == "P"].unique())
            gap = float(np.max(np.diff(np.r_[az, az[0] + 360]))) if len(az) else 360.0
            return {"latitude": round(float(la), 3), "longitude": round(float(lo), 3), "depth_km": float(de),
                    "origin": float(t0), "misfit_s": round(float(m), 2),
                    "rms_s": round(float(np.sqrt(np.mean(res ** 2))), 2),
                    "stations": int(picks[picks.kind == "P"].station.nunique()), "picks": len(picks),
                    "gap_deg": round(gap), "dropped": dropped}
        k = int(np.argmax(bad))
        dropped.append(f"{picks.station[k]} {picks.kind[k]}")
        picks = picks.drop(index=k).reset_index(drop=True)
    return None


# ---------------------------------------------------------------- test on the Cyprus earthquakes

def _analyst_picks(events):
    pk, st = pd.read_csv(DATA / "picks.csv"), pd.read_csv(DATA / "stations.csv")
    pk = pk[pk.event_id.isin(events)].merge(st, on="station")
    pk = pk.sort_values("time").drop_duplicates(["event_id", "station", "kind"])     # first P and first S per station
    return pd.DataFrame({"event_id": pk.event_id, "station": pk.network + "." + pk.station, "kind": pk.kind,
                         "t": _times(pk.time), "lat": pk.latitude, "lon": pk.longitude})


def _model_picks():
    m = pd.read_csv(MODEL_PICKS)
    m = m[(m.model == "Model 3 v3 regional") & m.detected & m.p_err.notna()]    # detected without a matched P: no time
    st = pd.read_csv(DATA / "stations.csv")
    st["code"] = st.network + "." + st.station
    m = m.merge(st[["code", "latitude", "longitude"]], left_on="station", right_on="code")
    p = pd.DataFrame({"event_id": m.event_id, "station": m.station, "kind": "P", "t": _times(m.analyst_p) + m.p_err,
                      "lat": m.latitude, "lon": m.longitude})
    s = m[m.model_s.notna()]
    s = pd.DataFrame({"event_id": s.event_id, "station": s.station, "kind": "S", "t": _times(s.model_s),
                      "lat": s.latitude, "lon": s.longitude})
    return pd.concat([p, s], ignore_index=True)


def evaluate():
    model = _model_picks()
    test_events = set(model.event_id)
    tt = TravelTimes(calibrate(exclude_events=test_events))
    ev = pd.read_csv(DATA / "events.csv").set_index("event_id")
    cases = {"analyst picks, all stations": _analyst_picks(test_events),
             "model picks, all stations": model,
             "model picks, live stations": model[model.station.isin(LIVE_STATIONS)]}
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    for case, picks in cases.items():
        for eid, g in picks.groupby("event_id"):
            loc = locate(g[["station", "kind", "t", "lat", "lon"]], tt)
            e = ev.loc[eid]
            r = {"case": case, "event_id": eid, "magnitude": e.magnitude, "stations_given": g[g.kind == "P"].station.nunique()}
            if loc:
                r.update({"located": True, "error_km": round(float(_km(e.latitude, e.longitude, loc["latitude"],
                                                                        loc["longitude"])), 1),
                          "depth_err_km": loc["depth_km"] - e.depth_km,
                          "origin_err_s": round(loc["origin"] - _times(pd.Series([e.time]))[0], 2),
                          **{k: loc[k] for k in ("latitude", "longitude", "depth_km", "rms_s", "stations", "gap_deg")},
                          "dropped": "; ".join(loc["dropped"])})
            else:
                r["located"] = False
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "location_events.csv", index=False)
    summary = []
    for case, g in out.groupby("case", sort=False):
        ok = g[g.located]
        summary.append({"case": case, "events": len(g), "located": len(ok),
                        "median_error_km": ok.error_km.median(), "within_10_km": (ok.error_km <= 10).mean(),
                        "within_20_km": (ok.error_km <= 20).mean(), "p90_error_km": ok.error_km.quantile(0.9),
                        "median_abs_depth_err_km": ok.depth_err_km.abs().median(),
                        "median_abs_origin_err_s": ok.origin_err_s.abs().median(),
                        "median_gap_deg": ok.gap_deg.median()})
    summary = pd.DataFrame(summary).round(3)
    summary.to_csv(RES / "location_summary.csv", index=False)
    print(summary.to_string(index=False))
    return out, summary


if __name__ == "__main__":
    if "--calibrate" in sys.argv:
        calibrate(exclude_events=set(_model_picks().event_id))
    if "--eval" in sys.argv:
        evaluate()
