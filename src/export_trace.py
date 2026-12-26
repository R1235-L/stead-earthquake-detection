"""Export one STEAD waveform from merge.hdf5 to a CSV file (opens in Excel) and a picture.

merge.hdf5 is a binary HDF5 file (97.8 GB): one group "data" holding 1,265,657 arrays of 6,000 x 3 values
(60 s at 100 Hz, components E, N, Z), each named like the trace_name column of merge.csv. Excel cannot open
it; this script writes one of those arrays as a table.

Output, in exports/ (project folder):
- <trace_name>.csv: 6,000 rows, columns sample, time_s, E, N, Z (raw values as stored in STEAD), then the
  trace's metadata (category, P and S samples, magnitude, distance) stored with the array in the HDF5 file;
- <trace_name>.png: the three components, with the P and S arrivals when it is an earthquake.

Usage (from the project folder):
    python -m src.export_trace 109C.TA_20060723155859_EV
    python -m src.export_trace            (no name: the first earthquake and the first noise trace)
"""
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

OUT = config.PROJECT_DIR / "exports"
ATTRS = ["trace_category", "p_arrival_sample", "s_arrival_sample", "source_magnitude", "source_distance_km",
         "source_depth_km", "network_code", "receiver_code", "trace_start_time"]


def export(f, name):
    ds = f["data"][name]
    x = np.asarray(ds, dtype=np.float32)                      # (6000, 3): E, N, Z
    attrs = {k: (ds.attrs[k].decode() if isinstance(ds.attrs.get(k), bytes) else ds.attrs.get(k)) for k in ATTRS}
    attrs = {k: round(float(v), 2) if isinstance(v, (float, np.floating)) else v for k, v in attrs.items()}
    t = np.arange(len(x)) / config.SAMPLING_RATE
    df = pd.DataFrame({"sample": np.arange(len(x)), "time_s": t, "E": x[:, 0], "N": x[:, 1], "Z": x[:, 2]})
    OUT.mkdir(exist_ok=True)
    csv = OUT / f"{name}.csv"
    with open(csv, "w", newline="", encoding="utf-8") as fh:
        fh.write(f"# trace_name: {name}\n")
        for k, v in attrs.items():
            fh.write(f"# {k}: {v}\n")
        df.to_csv(fh, index=False)

    fig, axes = plt.subplots(3, 1, figsize=(13, 6.5), sharex=True)
    eq = str(attrs["trace_category"]).startswith("earthquake")
    for i, comp in enumerate(config.COMPONENTS):
        axes[i].plot(t, x[:, i], lw=0.5, color="k")
        axes[i].set_ylabel(comp)
        axes[i].grid(alpha=0.3)
        if eq:
            for key, color, lab in [("p_arrival_sample", "tab:red", "P"), ("s_arrival_sample", "tab:blue", "S")]:
                v = attrs[key]
                if v is not None and str(v) not in ("", "nan"):
                    axes[i].axvline(float(v) / config.SAMPLING_RATE, color=color, lw=1.2, label=f"{lab} arrival (analyst)")
    if eq:
        axes[0].legend(loc="upper right", fontsize=8)
    title = f"{name}: {attrs['trace_category']}"
    if eq:
        title += f", M{attrs['source_magnitude']} at {attrs['source_distance_km']} km"
    axes[0].set_title(title + " (raw values from merge.hdf5)", loc="left", fontsize=11)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    png = OUT / f"{name}.png"
    fig.savefig(png, dpi=120)
    plt.close(fig)
    print(f"{name}: {x.shape[0]} samples x {x.shape[1]} components -> {csv.name}, {png.name}")


def main():
    with h5py.File(config.HDF5_PATH, "r") as f:
        names = sys.argv[1:]
        if not names:
            meta = pd.read_csv(config.CSV_PATH, usecols=["trace_name", "trace_category"])
            names = [meta[meta.trace_category == "earthquake_local"].trace_name.iloc[0],
                     meta[meta.trace_category == "noise"].trace_name.iloc[0]]
        for name in names:
            if name not in f["data"]:
                print(f"{name}: not found in merge.hdf5 (check the trace_name column of merge.csv)")
                continue
            export(f, name)
    print("files in", OUT)


if __name__ == "__main__":
    main()
