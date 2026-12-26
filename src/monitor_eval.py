"""Test of the detection engine (src/monitor.py) on the 29 recorded hours of KOERI data.

For every event the engine reports, look for a catalogued earthquake that explains it: an EMSC event
(any magnitude, wide box) whose theoretical P arrival at the station (TauP iasp91) falls within
MATCH_S of the detected P, or a large earthquake worldwide (USGS M >= 5.5) in the 30 minutes before.
Also compares the distance estimated from S - P with the catalogue distance.

Usage (from the project folder):
    python -m src.monitor_eval
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from obspy import UTCDateTime, read
from obspy.geodetics import gps2dist_azimuth
from obspy.taup import TauPyModel

from . import config, continuous, monitor
from .realdata import REAL_DIR, STATIONS, log

MATCH_S = 3.0           # detected P within 3 s of the theoretical P (catalogue location and origin errors)
OUT = config.METRICS_DIR / "real"
FIG = config.FIGURES_DIR / "real"


def _catalogue():
    loc = pd.read_csv(REAL_DIR / "catalog_exclusion_local.csv")
    loc["ts"] = loc.time.map(lambda x: UTCDateTime(x).timestamp)
    world = pd.read_csv(REAL_DIR / "catalog_exclusion_world.csv")
    world["ts"] = world.time.map(lambda x: UTCDateTime(x).timestamp)
    return loc.sort_values("ts").reset_index(drop=True), world


def _explain(ev, loc, world, taup):
    """Best catalogue match for one detected event (dict), or a dict with source None."""
    tp = UTCDateTime(ev.p_time).timestamp
    lat, lon = STATIONS[ev.station]
    cand = loc[(loc.ts >= tp - 300) & (loc.ts <= tp)]
    best = None
    for c in cand.itertuples():
        d_km = gps2dist_azimuth(lat, lon, c.latitude, c.longitude)[0] / 1000
        arr = taup.get_travel_times(source_depth_in_km=max(c.depth_km, 0), distance_in_degree=d_km / 111.195, phase_list=["p", "P", "Pn"])
        if not arr:
            continue
        resid = tp - (c.ts + min(a.time for a in arr))
        if abs(resid) <= MATCH_S and (best is None or abs(resid) < abs(best["residual_s"])):
            best = {"source": "EMSC", "cat_event": c.event_id, "cat_magnitude": c.magnitude, "cat_distance_km": round(d_km, 1),
                    "residual_s": round(resid, 2)}
    if best:
        return best
    w = world[(world.ts >= tp - 1800) & (world.ts <= tp)]
    if len(w):
        return {"source": "USGS teleseism", "cat_event": str(w.iloc[-1].get("event_id", "")), "cat_magnitude": w.iloc[-1].magnitude,
                "cat_distance_km": np.nan, "residual_s": np.nan}
    return {"source": None, "cat_event": None, "cat_magnitude": np.nan, "cat_distance_km": np.nan, "residual_s": np.nan}


def main():
    warnings.filterwarnings("ignore")
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    det = monitor.Detector()
    taup = TauPyModel("iasp91")
    loc, world = _catalogue()
    segs = pd.read_csv(continuous.CONT_DIR / "segments.csv")
    rows, records = [], {}
    for s in segs.itertuples():
        f = continuous.CONT_DIR / f"{s.segment}.mseed"
        if not f.exists():
            continue
        t0, t1 = UTCDateTime(s.start), UTCDateTime(s.end)
        A = continuous._arrays(read(str(f)), t0, t1)
        win, evs = det.run(A, t0, "KO", s.station)
        records[s.segment] = (A, t0)
        hours = len(win) * monitor.STEP_S / 3600
        for e in evs:
            r = {"segment": s.segment, "kind": s.kind, "hours": hours, **monitor.asdict(e), **_explain(e, loc, world, taup)}
            if s.kind == "event":
                r["is_main_event"] = abs(UTCDateTime(e.p_time) - UTCDateTime(s.p_time)) <= 5
            rows.append(r)
        log(f"{s.segment}: {len(evs)} event(s) in {hours:.2f} h")
    ev = pd.DataFrame(rows)
    ev.to_csv(OUT / "monitor_events.csv", index=False)

    # Several event hours overlap (the 2025-11-12 sequence near LEF is covered by 4 segments): count each
    # station arrival once for the statistics
    ev["t"] = ev.p_time.map(lambda x: UTCDateTime(x).timestamp)
    ev = ev.sort_values(["station", "t"]).reset_index(drop=True)
    ev["duplicate"] = (ev.station == ev.station.shift()) & (ev.t - ev.t.shift() <= 2.0)
    print(f"{len(ev)} detections, {int(ev.duplicate.sum())} repeated by overlapping hours, {int((~ev.duplicate).sum())} distinct")

    # Summary
    ev_segs = segs[segs.kind == "event"]
    found = ev[ev.get("is_main_event", False) == True]  # noqa: E712
    covered = [x for x in ev_segs.segment if x in records]
    print(f"\nMain catalogued events found: {found.segment.nunique()} / {len(ev_segs)} segments "
          f"({len(covered)} with data)")
    print(f"Main events, detected P minus theoretical P: median {found.residual_s.median():+.2f} s")
    others = ev[~ev.index.isin(found.index) & ~ev.duplicate]
    print(f"\nOther detections: {len(others)}")
    print(others.groupby(["kind", others.source.fillna("not in catalogue")]).size().to_string())
    print(f"Random hours: {(ev.kind == 'random').sum()} detections")
    m = ev[(ev.source == "EMSC") & ~ev.duplicate].dropna(subset=["distance_km"])
    if len(m):
        err = m.distance_km - m.cat_distance_km
        print(f"\nDistance from S - P vs catalogue, {len(m)} matched events: median error {err.median():+.1f} km, "
              f"median absolute error {err.abs().median():.1f} km")
    cols = ["segment", "station", "p_time", "p_votes", "p_spread_s", "s_minus_p_s", "distance_km", "detection_probability",
            "source", "cat_magnitude", "cat_distance_km", "residual_s"]
    print("\n" + ev[cols].round(2).to_string(index=False))
    _figure(ev[ev.source.isna() & ~ev.duplicate], records)


def _figure(unexp, records, pad=(20, 50)):
    """Vertical component around each detection that no catalogue explains."""
    from scipy.signal import butter, sosfiltfilt
    if unexp.empty:
        return
    sos = butter(config.FILTER_ORDER, config.BANDPASS_HZ, btype="bandpass", fs=config.SAMPLING_RATE, output="sos")
    n = len(unexp)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.0 * n), squeeze=False)
    for ax, e in zip(axes[:, 0], unexp.itertuples()):
        A, t0 = records[e.segment]
        tp = UTCDateTime(e.p_time) - t0
        a, b = int(max(tp - pad[0], 0) * config.SAMPLING_RATE), int(min(tp + pad[1], len(A) / config.SAMPLING_RATE) * config.SAMPLING_RATE)
        z = A[a:b, 2].astype(np.float64)
        z = sosfiltfilt(sos, np.nan_to_num(z - np.nanmean(z)))
        t = np.arange(a, b) / config.SAMPLING_RATE - tp
        ax.plot(t, z / (np.abs(z).max() or 1), color="0.4", lw=0.5)
        ax.axvline(0, color="tab:red", lw=1.2, label="detected P")
        if isinstance(e.s_time, str):
            ax.axvline(UTCDateTime(e.s_time) - t0 - tp, color="tab:blue", lw=1.2, label="detected S")
        ax.set(xlim=(-pad[0], pad[1]), ylim=(-1.05, 1.05), yticks=[])
        ax.set_title(f"{e.segment} {e.station} {e.p_time[:21]} | votes {e.p_votes} | det p {e.detection_probability:.2f}"
                     + (f" | S-P {e.s_minus_p_s:.1f} s (~{e.distance_km:.0f} km)" if isinstance(e.s_time, str) else " | no S"),
                     fontsize=8, loc="left")
        ax.legend(fontsize=7, loc="upper right")
    axes[-1, 0].set_xlabel("Seconds from detected P (vertical component, band-passed 1-45 Hz)")
    fig.tight_layout()
    fig.savefig(FIG / "monitor_unexplained.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
