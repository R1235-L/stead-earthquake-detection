"""Regional (Mediterranean) dataset for fine-tuning Model 3 v3, built from STEAD only (no download).

Why: on 72,701 never-seen STEAD earthquakes, P and S picking is clearly weaker for Mediterranean earthquakes,
even at equal distance (src/picking_diagnosis.py), because 93.7% of the training earthquakes come from North
America. STEAD holds 31,948 Mediterranean earthquake traces with analyst P and S picks, 25,235 of them never
used (group UNSEEN of data/classification/).

Region: epicentre within 28-50 N, 10 W-50 E (the "Mediterranean / Middle East" region of src/unseen_eval.py).

Split, grouped by earthquake (source_id), so one earthquake never sits in two sets:
- earthquakes that are not in split_v3 TEST and that Model 3 v3 never saw (no recording in TRAIN or VALIDATION):
  70% reg_train, 15% reg_val, 15% reg_test;
- UNSEEN traces of earthquakes already seen by v3 in TRAIN or VALIDATION (other stations): reg_train only;
- traces of earthquakes present in split_v3 TEST: left out, so the official TEST stays untouched;
- noise: the clean noise traces recorded by stations inside the region, in their split_v3 set
  (train -> reg_train, validation -> reg_val, test -> reg_test). All clean noise is already in split_v3.
Defective traces (EXCLUDED) are never used.

Output (data/regional/): the same layout as the compact dataset (src/compact.py): {set}_X.npy float16
(preprocessed, no taper: the taper is applied on the fly), {set}_meta.csv, info.json, plus the v3 weights
(cnn_bilstm_phase.pt) so that the Kaggle notebook can start from them.

Usage (from the project folder):
    python -m src.build_regional            (counts only)
    python -m src.build_regional --build    (writes data/regional/, about 1 GB)
"""
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd

from . import config
from .data import FastReader, preprocess

OUT = config.PROJECT_DIR / "data" / "regional"
SETS = ["reg_train", "reg_val", "reg_test"]
FRACTIONS = (0.70, 0.15, 0.15)
LAT, LON = (28, 50), (-10, 50)
META_COLS = ["trace_name", "label", "trace_category", "source_id", "source_magnitude", "source_distance_km",
             "source_depth_km", "p_arrival_sample", "s_arrival_sample", "network_code", "receiver_code", "receiver_type",
             "source_latitude", "source_longitude", "group", "event_seen_by_v3"]


def make_split():
    meta = pd.read_csv(config.CSV_PATH, low_memory=False, usecols=[
        "trace_name", "trace_category", "source_latitude", "source_longitude", "receiver_latitude", "receiver_longitude"])
    cls = pd.concat([pd.read_csv(config.PROJECT_DIR / "data" / "classification" / f"{g}.csv", low_memory=False)
                     for g in ["train", "validation", "test", "unseen"]])      # EXCLUDED never used
    df = cls.merge(meta.drop(columns="trace_category"), on="trace_name", how="left")
    in_region = lambda lat, lon: lat.between(*LAT) & lon.between(*LON)

    eq = df[(df.label == 1) & in_region(df.source_latitude, df.source_longitude)].copy()
    test_events = set(df.loc[(df.group == "TEST") & (df.label == 1), "source_id"])
    seen = set(df.loc[df.group.isin(["TRAIN", "VALIDATION"]) & (df.label == 1), "source_id"])
    eq = eq[(eq.group == "UNSEEN") & ~eq.source_id.isin(test_events)]
    eq["event_seen_by_v3"] = eq.source_id.isin(seen)

    new_events = np.array(sorted(eq.loc[~eq.event_seen_by_v3, "source_id"].unique()))
    rng = np.random.default_rng(config.SEED)
    rng.shuffle(new_events)
    a, b = int(FRACTIONS[0] * len(new_events)), int((FRACTIONS[0] + FRACTIONS[1]) * len(new_events))
    assign = {**{e: "reg_train" for e in new_events[:a]}, **{e: "reg_val" for e in new_events[a:b]},
              **{e: "reg_test" for e in new_events[b:]}}
    eq["split"] = np.where(eq.event_seen_by_v3, "reg_train", eq.source_id.map(assign))

    nz = df[(df.label == 0) & in_region(df.receiver_latitude, df.receiver_longitude)].copy()
    nz["split"] = nz.group.map({"TRAIN": "reg_train", "VALIDATION": "reg_val", "TEST": "reg_test"})
    nz["event_seen_by_v3"] = False
    out = pd.concat([eq, nz])
    out = out[out.split.notna()].reset_index(drop=True)
    return out


def summary(split):
    rows = []
    for s in SETS:
        p = split[split.split == s]
        e = p[p.label == 1]
        rows.append({"set": s, "traces": len(p), "earthquakes": len(e), "noise": int((p.label == 0).sum()),
                     "earthquake events": e.source_id.nunique(), "events seen by v3": int(e.event_seen_by_v3.sum()),
                     "median distance km": round(e.source_distance_km.median(), 1),
                     "median magnitude": round(e.source_magnitude.median(), 2)})
    return pd.DataFrame(rows)


def build(split):
    OUT.mkdir(parents=True, exist_ok=True)
    reader = FastReader()
    info = {"source": "STEAD Mediterranean traces, see src/build_regional.py", "region_lat": LAT, "region_lon": LON,
            "bandpass_hz": list(config.BANDPASS_HZ), "dtype": "float16", "sets": {}}
    for s in SETS:
        part = split[split.split == s].reset_index(drop=True)
        part[META_COLS + ["split"]].to_csv(OUT / f"{s}_meta.csv", index=False)
        X = np.lib.format.open_memmap(OUT / f"{s}_X.npy", mode="w+", dtype=np.float16,
                                      shape=(len(part), config.N_SAMPLES, len(config.COMPONENTS)))
        order = np.argsort(part.trace_name.map(reader.offsets).values)
        t = time.time()
        for k, row in enumerate(order, 1):
            X[row] = preprocess(reader.read(part.at[row, "trace_name"])).astype(np.float16)
            if k % 5000 == 0 or k == len(order):
                print(f"  {s:9s} {k:>6,}/{len(order):,} | {k / (time.time() - t):,.0f} traces/s", flush=True)
        X.flush()
        del X
        info["sets"][s] = {"n": len(part), "earthquakes": int(part.label.sum()), "noise": int((part.label == 0).sum())}
    shutil.copy2(config.MODELS_DIR / "cnn_bilstm_phase.pt", OUT / "cnn_bilstm_phase.pt")
    json.dump(info, open(OUT / "info.json", "w"), indent=2)
    # check: re-read random rows against a fresh preprocess
    worst = 0.0
    for s in SETS:
        m = pd.read_csv(OUT / f"{s}_meta.csv")
        X = np.load(OUT / f"{s}_X.npy", mmap_mode="r")
        for r in np.random.default_rng(1).choice(len(m), min(100, len(m)), replace=False):
            worst = max(worst, float(np.abs(X[r].astype(np.float32) - preprocess(reader.read(m.at[r, "trace_name"]))).max()))
    print(f"check: largest difference to the float32 preprocess over 300 traces: {worst:.5f}")


def main():
    split = make_split()
    pd.set_option("display.width", 200)
    print(summary(split).to_string(index=False))
    assert not set(split[split.split == "reg_test"].source_id.dropna()) & set(split[split.split != "reg_test"].source_id.dropna())
    if "--build" in sys.argv:
        build(split)
        summary(split).to_csv(OUT / "regional_summary.csv", index=False)


if __name__ == "__main__":
    main()
