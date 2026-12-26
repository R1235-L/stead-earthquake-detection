"""Option B (Ram, 2026-10-29): more Cyprus recordings with analyst P and S, from the ISC bulletin, 2018-2023.

Why: the large S errors come from the model, not from the engine's choice (src/s_choice.py: 63% of them have no S
peak near the analyst S), and the Cyprus fine-tuning had only 170 training recordings at 100-150 km. EMSC publishes the
manual GSD and KOERI picks only from 2024; for older years the ISC Reviewed Bulletin (International Seismological
Centre) holds the readings that every agency sent, with the ISC's own location.

Stages (each one cached, so the script can be resumed). The files have the same columns as data/analyst, so
src/build_cyprus_dataset.py can read both sources:
1. catalogue: ISC earthquakes in analyst_eval.REGION, PERIOD, M >= MIN_MAG, year by year -> data/analyst_isc/events.csv
   (event_id = <YYYYMMDD>_ISC<evid>, the same shape as the EMSC ids);
2. picks: one QuakeML per earthquake with its readings (raw/<evid>.xml). Kept: P- and S-type readings not marked
   automatic, associated with the ISC origin within MAX_DEG, between the origin and origin + MAX_TRAVEL_S
   -> picks.csv. The ISC QuakeML does not name the reporting agency (column agency = "ISC"); it gives the ISC time
   residual and whether the ISC used the reading for its location (isc_residual_s, isc_used), kept for quality checks;
3. stations: station code -> network and coordinates (as analyst_eval.stations), seeded from data/analyst/stations.csv
   (copied, the original is not changed);
4. waveforms: only the station-earthquakes with a P AND an S reading (the dataset uses nothing else), those at
   PRIORITY_KM first (where the S errors are), 1 min before to 3 min after the origin -> waveforms/<event>_<NET.STA>.mseed

Usage (from the project folder):
    python -m src.isc_download            (all stages; downloads only what is missing)
    python -m src.isc_download --count    (stages 1-3 only: how many station-earthquakes would be downloaded)
    python -m src.isc_download --count --reparse   (picks.csv again from the cached QuakeML, no network for stage 2)
"""
import re
import shutil
import sys
import time
import warnings

import numpy as np
import pandas as pd
import requests
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth

from . import analyst_eval as ae
from . import config

OUT = config.PROJECT_DIR / "data" / "analyst_isc"
PERIOD = ("2018-01-01", "2024-01-01")          # EMSC (data/analyst) starts 2024-01-01
MIN_MAG = 2.0
MAX_DEG = 3.0                                    # about 330 km
MAX_TRAVEL_S = 200                               # as src/split_package.py
PRIORITY_KM = (80, 200)
PHASES = r"[PS][gnGN]?"                          # P, Pg, Pn, S, Sg, Sn: the first arrivals at these distances
ISC_EVENT = "http://www.isc.ac.uk/fdsnws/event/1/query"
log = ae.log


def _retry(fn, what, attempts=5):
    """The ISC server is sometimes slow for minutes (a 300 s timeout on 2026-10-29, 2 s a minute later)."""
    for k in range(attempts):
        try:
            return fn()
        except Exception as e:
            if k == attempts - 1:
                raise
            log(f"{what}: {type(e).__name__}, new attempt in {60 * (k + 1)} s")
            time.sleep(60 * (k + 1))


def catalogue():
    path = OUT / "events.csv"
    if path.exists():
        return pd.read_csv(path)
    cl = Client("ISC", timeout=180)
    rows = []
    years = range(int(PERIOD[0][:4]), int(PERIOD[1][:4]))
    for y in years:
        cat = _retry(lambda: cl.get_events(starttime=UTCDateTime(f"{y}-01-01"), endtime=UTCDateTime(f"{y + 1}-01-01"),
                                           minmagnitude=MIN_MAG, **ae.REGION), f"catalogue {y}")
        for e in cat:
            o = e.preferred_origin() or e.origins[0]
            m = e.preferred_magnitude() or (max(e.magnitudes, key=lambda x: x.mag) if e.magnitudes else None)
            evid = str(e.resource_id).split("=")[-1]
            rows.append({"event_id": f"{o.time.strftime('%Y%m%d')}_ISC{evid}", "time": str(o.time),
                         "latitude": o.latitude, "longitude": o.longitude,
                         "depth_km": o.depth / 1000 if o.depth is not None else np.nan, "magnitude": m.mag if m else np.nan})
        log(f"catalogue: {y}: {len(cat)} earthquakes")
    ev = pd.DataFrame(rows).drop_duplicates("event_id").sort_values("time").reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ev.to_csv(path, index=False)
    return ev


def _parse(xml, event_id):
    """P- and S-type readings of the preferred ISC origin, not automatic, within MAX_DEG and MAX_TRAVEL_S."""
    pref = re.search(r"<preferredOriginID>([^<]+)</preferredOriginID>", xml)
    origins = list(re.finditer(r'<origin publicID="([^"]+)">(.*?)</origin>', xml, re.S))
    if not origins:
        return []
    o = next((m for m in origins if pref and m.group(1) == pref.group(1)), origins[0])
    body = o.group(2)
    otime = UTCDateTime(re.search(r"<time>\s*<value>([^<]+)</value>", body).group(1))
    picks = {m.group(1): m.group(2) for m in re.finditer(r'<pick publicID="([^"]+)">(.*?)</pick>', xml, re.S)}
    rows = []
    for a in re.finditer(r"<arrival[^>]*>(.*?)</arrival>", body, re.S):
        a = a.group(1)
        pid, dist = re.search(r"<pickID>([^<]+)</pickID>", a), re.search(r"<distance>([^<]+)</distance>", a)
        if not pid or not dist or float(dist.group(1)) > MAX_DEG:
            continue
        pk = picks.get(pid.group(1), "")
        sta = re.search(r'stationCode="([^"]*)"', pk)
        tm = re.search(r"<time>\s*<value>([^<]+)</value>", pk)
        mode = re.search(r"<evaluationMode>([^<]+)</evaluationMode>", pk)
        hint = re.search(r"<phaseHint>([^<]+)</phaseHint>", pk) or re.search(r"<phase>([^<]+)</phase>", a)
        if not (sta and tm and hint) or (mode and mode.group(1) == "automatic"):
            continue
        phase = hint.group(1).strip()
        kind = phase[:1].upper()
        if not re.fullmatch(PHASES, phase):          # e.g. "SPEC" is not an S (24 readings, 2018-2023)
            continue
        t = UTCDateTime(tm.group(1))
        if not 0 < t - otime <= MAX_TRAVEL_S:         # a bulletin error (e.g. a time shifted by hours)
            continue
        res, used = re.search(r"<timeResidual>([^<]+)</timeResidual>", a), re.search(r"<timeUsed>([^<]+)</timeUsed>", a)
        rows.append({"event_id": event_id, "agency": "ISC", "agency_origin": str(otime), "station": sta.group(1),
                     "phase": phase, "kind": kind, "time": str(t), "distance_deg": float(dist.group(1)),
                     "isc_residual_s": float(res.group(1)) if res else np.nan,
                     "isc_used": int(float(used.group(1))) if used else 0})
    return rows


def picks(ev):
    path = OUT / "picks.csv"
    if path.exists() and "--reparse" not in sys.argv:
        return pd.read_csv(path)
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, e in enumerate(ev.itertuples(), 1):
        evid = e.event_id.split("_ISC")[1]
        f = raw / f"{evid}.xml"
        if not f.exists():
            for attempt in range(5):
                try:
                    r = requests.get(ISC_EVENT, params={"eventid": evid, "includearrivals": "true"},
                                     headers=ae.HEADERS, timeout=180)
                    if r.status_code == 200:
                        f.write_text(r.text, encoding="utf-8")
                        break
                except requests.RequestException:
                    pass
                time.sleep(30 * (attempt + 1))
            if not f.exists():
                log(f"picks: {e.event_id} not available after 5 attempts (skipped)")
            time.sleep(1.0)                                  # polite: one request at a time
        if f.exists():
            rows += _parse(f.read_text(encoding="utf-8"), e.event_id)
        if k % 25 == 0:
            log(f"picks: {k}/{len(ev)} earthquakes")
    p = pd.DataFrame(rows).drop_duplicates(["event_id", "station", "kind", "time"])
    p.to_csv(path, index=False)
    return p


def pairs_to_download(ev, p, st):
    """Station-earthquakes with a P and an S reading and a known station, PRIORITY_KM first."""
    both = p.groupby(["event_id", "station"]).kind.agg(lambda k: {"P", "S"} <= set(k))
    both = both[both].reset_index()[["event_id", "station"]]
    pairs = both.merge(st.drop_duplicates("station"), on="station").merge(ev[["event_id", "time", "latitude", "longitude"]],
                                                                          on="event_id", suffixes=("", "_event"))
    pairs["distance_km"] = [gps2dist_azimuth(a, b, c, d)[0] / 1000 for a, b, c, d in
                            zip(pairs.latitude_event, pairs.longitude_event, pairs.latitude, pairs.longitude)]
    pairs["priority"] = ~pairs.distance_km.between(*PRIORITY_KM)
    return pairs.sort_values(["priority", "time"]).reset_index(drop=True)


def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "stations.csv").exists():
        shutil.copy2(ae.OUT / "stations.csv", OUT / "stations.csv")
    ev = catalogue()
    log(f"catalogue: {len(ev)} earthquakes (M >= {MIN_MAG}, {PERIOD[0]} to {PERIOD[1]})")
    p = picks(ev)
    log(f"picks: {len(p)} readings ({(p.kind == 'P').sum()} P, {(p.kind == 'S').sum()} S), {p.event_id.nunique()} "
        f"earthquakes, {p.station.nunique()} stations, ISC used {p.isc_used.mean():.0%}")
    st = ae.stations(p.station.unique(), out=OUT)
    pairs = pairs_to_download(ev, p, st)
    band = pd.cut(pairs.distance_km, [0, 50, 80, 100, 150, 200, 1000])
    log(f"to download: {len(pairs)} station-earthquakes with P and S, {(~pairs.priority).sum()} at "
        f"{PRIORITY_KM[0]}-{PRIORITY_KM[1]} km (first); by distance {band.value_counts(sort=False).to_dict()}")
    if "--count" in sys.argv:
        return
    ae.waveforms(ev, p, st, out=OUT, pairs=pairs)
    n = len(list((OUT / "waveforms").glob("*.mseed")))
    log(f"waveforms: done, {n} recordings in {OUT / 'waveforms'}")


if __name__ == "__main__":
    main()
