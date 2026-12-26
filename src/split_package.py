"""Split a multi-station, multi-earthquake MiniSEED export into one file per earthquake, station and instrument.

Why: the interface takes one recording of one station. Exports such as the Cyprus Geological Survey (GSD) data
package downloaded by Ram on 2026-10-28 (Package_1793204928795.mseed, 98 MB) hold 12 earthquakes of about
13 minutes each, recorded by about 25 instruments, plus state-of-health channels (voltage, temperature, GPS).

How:
1. seismic channels only (sampling rate >= 20 Hz); segments more than 10 min apart start a new time window;
2. each window is matched with the largest EMSC earthquake inside it (origin, epicentre, magnitude), and the manual
   P and S picks of the GSD and KOERI analysts published with it are read (truth for the comparison);
3. one MiniSEED file per window, station and instrument with three components (HH velocity, HN acceleration...):
   <origin>_M<magnitude>_<NET.STA>_<band>.mseed, ready for the interface ("Or a file");
4. a list for Excel: earthquake, magnitude, station, instrument, distance, analyst P and S;
5. empty analyst P or S are filled from the ISC bulletin (International Seismological Centre, which collects and
   reviews the analysts' picks of every agency): first P-type and first S-type pick of the station. EMSC picks are
   kept where they exist; the column `analyst` says where each time comes from.

Output: data/gsd_package/recordings/ and data/gsd_package/recordings_list.csv (or the folder given with --out)

Usage (from the project folder):
    python -m src.split_package path/to/Package_1793204928795.mseed
    python -m src.split_package path/to/Package_1793211586552.mseed --out data/gsd_package2
    python -m src.split_package --isc        (step 5 only, on the existing list)
"""
import sys
import warnings
from collections import defaultdict

import pandas as pd
import requests
from obspy import Stream, UTCDateTime, read
from obspy.geodetics import gps2dist_azimuth

from . import analyst_eval as ae
from . import config

OUT = config.PROJECT_DIR / "data" / "gsd_package"
BOX = dict(minlatitude=32, maxlatitude=38, minlongitude=29, maxlongitude=37)
VELOCITY = ("H", "L")   # SEED instrument code (2nd letter): H seismometer, L low-gain seismometer; N = accelerometer
GAP_S = 600
MAX_TRAVEL_S = 200      # S travel time at the far edge of BOX (about 700 km)


def windows(st):
    seis = sorted((tr for tr in st if tr.stats.sampling_rate >= 20), key=lambda tr: tr.stats.starttime)
    out, cur = [], []
    for tr in seis:
        if cur and tr.stats.starttime - max(t.stats.endtime for t in cur) > GAP_S:
            out.append(Stream(cur))
            cur = []
        cur.append(tr)
    return out + [Stream(cur)]


def earthquake(t0, t1):
    """Largest EMSC earthquake in the window, and how many others it holds."""
    r = requests.get(ae.EMSC, params={"format": "text", "starttime": str(t0)[:19], "endtime": str(t1)[:19], **BOX},
                     headers=ae.HEADERS, timeout=120)
    if r.status_code != 200 or not r.text.strip():
        return None, 0
    rows = [l.split("|") for l in r.text.strip().splitlines() if not l.startswith("#")]
    ev = [{"event_id": x[0], "time": x[1], "latitude": float(x[2]), "longitude": float(x[3]),
           "depth_km": float(x[4]) if x[4] else None, "magnitude": float(x[10]) if x[10] else 0.0} for x in rows]
    best = max(ev, key=lambda e: e["magnitude"])
    return best, len(ev) - 1


def analyst_picks(event_id):
    """Manual P and S per station (GSD preferred, else KOERI): {(station, 'P'|'S'): (time, agency)}."""
    r = requests.get(ae.EMSC, params={"eventid": event_id, "includearrivals": "true", "format": "xml"},
                     headers=ae.HEADERS, timeout=120)
    if r.status_code != 200:
        return {}
    rank = {a: i for i, a in enumerate(ae.AGENCIES)}
    out = {}
    for p in sorted(ae._parse(r.text, event_id), key=lambda p: (rank[p["agency"]], p["time"])):
        out.setdefault((p["station"], p["kind"]), (p["time"], p["agency"]))
    return out


def split(path, out=OUT):
    warnings.filterwarnings("ignore")
    rec = out / "recordings"
    rec.mkdir(parents=True, exist_ok=True)
    stations = pd.read_csv(config.PROJECT_DIR / "data" / "analyst" / "stations.csv").set_index("station")
    st = read(str(path))
    rows = []
    for w in windows(st):
        t0, t1 = min(tr.stats.starttime for tr in w), max(tr.stats.endtime for tr in w)
        ev, others = earthquake(t0, t1)
        picks = analyst_picks(ev["event_id"]) if ev else {}
        origin = UTCDateTime(ev["time"]) if ev else t0
        tag = origin.strftime("%Y%m%d_%H%M%S") + (f"_M{ev['magnitude']:.1f}" if ev else "_no_catalogued_event")
        groups = defaultdict(list)
        for tr in w:
            groups[(tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel[:2])].append(tr)
        for (net, sta, loc, band), trs in sorted(groups.items()):
            sub = Stream(trs).merge(method=1, fill_value=None)
            comps = {tr.stats.channel[-1] for tr in sub}
            if not {"E", "N", "Z"} <= {{"1": "N", "2": "E"}.get(c, c) for c in comps}:
                continue
            f = rec / f"{tag}_{net}.{sta}_{band}.mseed"
            sub.split().write(str(f), format="MSEED")
            dist = None
            if ev and sta in stations.index:
                s = stations.loc[sta]
                dist = round(gps2dist_azimuth(ev["latitude"], ev["longitude"], s.latitude, s.longitude)[0] / 1000, 1)
            p, s_ = picks.get((sta, "P")), picks.get((sta, "S"))
            rows.append({"file": f.name, "earthquake_origin_utc": str(origin)[:22] if ev else None,
                         "magnitude": ev["magnitude"] if ev else None,
                         "epicentre": f"{ev['latitude']}, {ev['longitude']}" if ev else None,
                         "depth_km": ev["depth_km"] if ev else None, "other_earthquakes_in_window": others,
                         "station": f"{net}.{sta}", "instrument": "velocity" if band[1:2] in VELOCITY else "acceleration",
                         "channels": ", ".join(sorted(tr.stats.channel for tr in sub)),
                         "distance_km": dist, "recording_start": str(min(tr.stats.starttime for tr in sub))[:19],
                         "minutes": round((max(tr.stats.endtime for tr in sub) - min(tr.stats.starttime for tr in sub)) / 60, 1),
                         "analyst_p": p[0][:22] if p else None, "analyst_s": s_[0][:22] if s_ else None,
                         "analyst": p[1] if p else None})
        print(f"{tag}: {sum(r['file'].startswith(tag) for r in rows)} files, analyst picks for "
              f"{len({k[0] for k in picks})} stations", flush=True)
    lst = pd.DataFrame(rows).sort_values(["earthquake_origin_utc", "instrument", "distance_km"], ascending=[True, False, True])
    lst.to_csv(out / "recordings_list.csv", index=False)
    print(f"{len(lst)} files -> {rec}\nlist -> {out / 'recordings_list.csv'}")
    return fill_from_isc(out)


def isc_picks(origin):
    """First P-type and first S-type pick per station in the ISC bulletin for the earthquake at this origin."""
    from obspy.clients.fdsn import Client
    cat = Client("ISC", timeout=180).get_events(starttime=origin - 60, endtime=origin + 60, minmagnitude=3.5,
                                                 includearrivals=True, **BOX)
    if not len(cat):
        return {}
    ev = min(cat, key=lambda e: abs((e.preferred_origin() or e.origins[0]).time - origin))
    out = {}
    for p in sorted(ev.picks, key=lambda p: p.time):
        kind = (p.phase_hint or "")[:1].upper()
        # a pick outside [origin, origin + MAX_TRAVEL_S] is a bulletin error (found 2026-10-29: KO.LEF S of
        # 2025-06-05 dated 3 h before the earthquake)
        if not 0 < p.time - origin <= MAX_TRAVEL_S:
            continue
        if kind in ("P", "S") and not (p.phase_hint or "").upper().startswith(("PMAX", "SMAX")):
            out.setdefault((p.waveform_id.station_code, kind), str(p.time)[:22])
    return out


def fill_from_isc(out=OUT):
    """Fill the empty analyst P and S of the list from the ISC bulletin; report the agreement where both exist."""
    warnings.filterwarnings("ignore")
    path = out / "recordings_list.csv"
    lst = pd.read_csv(path)
    lst["analyst"] = lst.analyst.fillna("").astype(str).replace("nan", "")
    diffs = []
    for origin, g in lst.groupby("earthquake_origin_utc"):
        try:
            picks = isc_picks(UTCDateTime(origin))
        except Exception as e:
            print(f"{origin}: ISC not available ({type(e).__name__})")
            continue
        filled = 0
        for i, r in g.iterrows():
            sta = r.station.split(".")[1]
            for kind, col in (("P", "analyst_p"), ("S", "analyst_s")):
                t = picks.get((sta, kind))
                if t is None:
                    continue
                if pd.isna(r[col]):
                    lst.at[i, col] = t
                    src = lst.at[i, "analyst"]
                    lst.at[i, "analyst"] = f"{src} + ISC {kind}" if src else f"ISC {kind}"
                    filled += 1
                else:
                    diffs.append({"kind": kind, "diff_s": UTCDateTime(t) - UTCDateTime(r[col])})
        print(f"{origin}: ISC picks for {len({k[0] for k in picks})} stations, {filled} empty times filled", flush=True)
    lst.to_csv(path, index=False)
    d = pd.DataFrame(diffs)
    if len(d):
        for kind, x in d.groupby("kind"):
            print(f"agreement ISC vs EMSC analyst, {kind}: {len(x)} picks, median |difference| {x.diff_s.abs().median():.2f} s, "
                  f"within 0.1 s {(x.diff_s.abs() <= 0.1).mean():.2f}")
    print(f"analyst P now for {lst.analyst_p.notna().sum()} of {len(lst)} files, S for {lst.analyst_s.notna().sum()}")
    return lst


if __name__ == "__main__":
    out = config.PROJECT_DIR / sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else OUT
    if "--isc" in sys.argv:
        fill_from_isc(out)
    else:
        split(sys.argv[1], out)
