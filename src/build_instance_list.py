"""List of the INSTANCE sample recordings (data from elsewhere) for Excel and for the interface.

INSTANCE (Michelini et al. 2021, INGV, Italy, CC BY 4.0) is another seismic dataset for machine learning: 120 s
recordings at 100 Hz, components E, N, Z, raw counts, like STEAD but recorded in Italy by other people. The
sample in data/INSTANCE/sample_v3/ holds 10,000 recordings of 300 events (2012-2016) and 1,000 noise recordings.
The model never used it, so it tests the model on data from elsewhere.

Two checks before calling it "never seen":
- the same ground motion can also be in STEAD (same station, start within 120 s): if the model learnt that STEAD
  recording (split_v3 TRAIN or VALIDATION, or the regional fine-tuning reg_train or reg_val), it is not a fair test;
- the same earthquake can be in STEAD at other stations (origin within 3 s, epicentre within 20 km): if the model
  learnt one of those, the test is not fully independent either.
And one warning: in STEAD, accelerometers (HN, EN) recorded noise only, never an earthquake, so the model may have
learnt "accelerometer = noise". INSTANCE earthquakes recorded by accelerometers test that.

Output: data/INSTANCE/instance_list.csv, one row per recording (opens in Excel; the interface reads it to find a
recording by its name):
    trace_name, true_label (earthquake / quarry blast / noise), label (1 earthquake, 0 noise, empty for a quarry
    blast), file (events / noise), network, station, channels, instrument (velocity / acceleration),
    trace_start_time, magnitude, magnitude_type, distance_km, depth_km, p_arrival_sample, s_arrival_sample,
    p_arrival_s, s_arrival_s, snr_z_db, in_stead, fair_test

Usage (from the project folder):
    python -m src.build_instance_list
"""
import numpy as np
import pandas as pd

from . import config

EVENTS = config.INSTANCE_DIR / "metadata" / "metadata_Instance_events_10k.csv"
NOISE = config.INSTANCE_DIR / "metadata" / "metadata_Instance_noise_1k.csv"
ACCELEROMETERS = {"HN", "EN"}         # SEED instrument code N = accelerometer; HH, EH, HL are velocity seismometers
LEARNT = {"TRAIN", "VALIDATION", "reg_train", "reg_val"}


def stead_tables():
    """STEAD recordings with the set each one belongs to (v3 split group and regional split)."""
    stead = pd.read_csv(config.CSV_PATH, low_memory=False, usecols=[
        "trace_name", "network_code", "receiver_code", "trace_start_time", "source_id", "source_origin_time",
        "source_latitude", "source_longitude", "trace_category"])
    group = pd.concat([pd.read_csv(config.PROJECT_DIR / "data" / "classification" / f"{g}.csv",
                                   usecols=["trace_name", "group"])
                       for g in ["train", "validation", "test", "unseen", "excluded"]])
    reg = pd.concat([pd.read_csv(config.PROJECT_DIR / "data" / "regional" / f"{s}_meta.csv",
                                 usecols=["trace_name", "split"])
                     for s in ["reg_train", "reg_val", "reg_test"]])
    stead = stead.merge(group, on="trace_name", how="left").merge(reg, on="trace_name", how="left")
    stead["learnt"] = stead.group.isin(LEARNT) | stead.split.isin(LEARNT)
    return stead


def same_recording(inst, stead):
    """INSTANCE trace_name -> text naming the STEAD recording of the same station and time, and if it was learnt."""
    s = stead[stead.network_code.isin(set(inst.network))].copy()
    s["start"] = pd.to_datetime(s.trace_start_time, utc=True, format="mixed", errors="coerce")
    m = inst[["trace_name", "network", "station", "start"]].merge(
        s, left_on=["network", "station"], right_on=["network_code", "receiver_code"], suffixes=("", "_stead"))
    m = m[(m.start - m.start_stead).abs() < pd.Timedelta(seconds=120)]
    out = {}
    for name, g in m.groupby("trace_name"):
        r = g.iloc[0]
        sets = "/".join(v for v in (r.group, r.split) if isinstance(v, str))
        out[name] = (f"same station and time: {r.trace_name_stead} ({sets})", bool(g.learnt.any()))
    return out


def same_earthquake(ev, stead):
    """INSTANCE source_id -> (STEAD source_id, whether the model learnt a recording of that earthquake)."""
    se = stead[stead.trace_category == "earthquake_local"].copy()
    se["origin"] = pd.to_datetime(se.source_origin_time, utc=True, format="mixed", errors="coerce")
    se = se.dropna(subset=["origin"]).sort_values("origin")
    learnt = set(se.loc[se.learnt, "source_id"])
    src = ev.drop_duplicates("source_id")[["source_id", "source_origin_time", "source_latitude_deg",
                                           "source_longitude_deg"]].copy()
    src["origin"] = pd.to_datetime(src.source_origin_time, utc=True, format="ISO8601")
    j = pd.merge_asof(src.sort_values("origin"), se[["origin", "source_id", "source_latitude", "source_longitude"]],
                      on="origin", tolerance=pd.Timedelta(seconds=3), direction="nearest", suffixes=("", "_stead"))
    km = 111 * np.hypot(j.source_latitude - j.source_latitude_deg,
                        (j.source_longitude - j.source_longitude_deg) * np.cos(np.radians(j.source_latitude_deg)))
    j = j[km < 20]
    return {r.source_id: (r.source_id_stead, r.source_id_stead in learnt) for r in j.itertuples()}


def build():
    ev = pd.read_csv(EVENTS, low_memory=False)
    no = pd.read_csv(NOISE, low_memory=False)
    rows = []
    for df, file in ((ev, "events"), (no, "noise")):
        t = pd.DataFrame({
            "trace_name": df.trace_name,
            "true_label": df.source_type if file == "events" else "noise",
            "file": file,
            "network": df.station_network_code, "station": df.station_code, "channels": df.station_channels,
            "trace_start_time": df.trace_start_time,
            "source_id": df.source_id})
        for col, src in (("magnitude", "source_magnitude"), ("magnitude_type", "source_magnitude_type"),
                         ("distance_km", "path_ep_distance_km"), ("depth_km", "source_depth_km"),
                         ("p_arrival_sample", "trace_P_arrival_sample"), ("s_arrival_sample", "trace_S_arrival_sample")):
            t[col] = df[src] if src in df else np.nan
        t["snr_z_db"] = df["trace_Z_snr_db"] if "trace_Z_snr_db" in df else np.nan
        rows.append(t)
    inst = pd.concat(rows, ignore_index=True)
    inst["label"] = inst.true_label.map({"earthquake": 1, "noise": 0}).astype("Int64")   # quarry blast: empty
    inst["instrument"] = np.where(inst.channels.isin(ACCELEROMETERS), "acceleration", "velocity")
    inst["start"] = pd.to_datetime(inst.trace_start_time, utc=True, format="ISO8601")
    inst["p_arrival_s"] = (inst.p_arrival_sample / config.SAMPLING_RATE).round(2)
    inst["s_arrival_s"] = (inst.s_arrival_sample / config.SAMPLING_RATE).round(2)
    inst["distance_km"] = inst.distance_km.round(1)
    inst["snr_z_db"] = inst.snr_z_db.round(1)

    print("Reading STEAD (merge.csv) to check which INSTANCE recordings it also holds...", flush=True)
    stead = stead_tables()
    rec = same_recording(inst, stead)
    quake = same_earthquake(ev, stead)
    in_stead, fair = [], []
    for r in inst.itertuples():
        if r.trace_name in rec:
            text, learnt = rec[r.trace_name]
        elif r.file == "events" and r.source_id in quake:
            sid, learnt = quake[r.source_id]
            text = f"same earthquake at other stations (STEAD source_id {sid}{', learnt by the model' if learnt else ''})"
        else:
            text, learnt = "", False
        in_stead.append(text)
        fair.append("no" if learnt else "yes")
    inst["in_stead"], inst["fair_test"] = in_stead, fair

    cols = ["trace_name", "true_label", "label", "file", "network", "station", "channels", "instrument",
            "trace_start_time", "magnitude", "magnitude_type", "distance_km", "depth_km", "p_arrival_sample",
            "s_arrival_sample", "p_arrival_s", "s_arrival_s", "snr_z_db", "in_stead", "fair_test"]
    inst[cols].to_csv(config.INSTANCE_LIST_PATH, index=False)

    print(f"\n{len(inst):,} recordings -> {config.INSTANCE_LIST_PATH}")
    print(pd.crosstab(inst.true_label, inst.instrument, margins=True).to_string())
    print(f"\nAlso in STEAD, same station and time: {len(rec)}; same earthquake at other stations: "
          f"{inst.in_stead.str.startswith('same earthquake').sum()}")
    print(f"Not a fair test (the model learnt the recording or its earthquake): {(inst.fair_test == 'no').sum()}")
    print(f"Earthquakes with an S pick: {inst.s_arrival_sample[inst.true_label == 'earthquake'].notna().sum():,}")


if __name__ == "__main__":
    build()
