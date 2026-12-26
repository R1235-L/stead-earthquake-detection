"""Compact dataset: the split's traces, already preprocessed, in one array per set.

Copying the full 91 GB STEAD file into every Kaggle session is slow. This module writes,
once, only the traces of the split, already through `preprocess` (band-pass 1-45 Hz,
scaled to [-1, 1]) and stored as float16. Values lie in [-1, 1], where float16 keeps
about 3 significant digits, far below the noise level of the recordings.

Layout of the output folder:
    {set}_X.npy      float16 array (n, 6000, 3), same row order as {set}_meta.csv
    {set}_meta.csv   trace_name, label and metadata for each row
    info.json        preprocessing settings and sizes
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import FastReader, load_split, preprocess

SETS = ["train", "validation", "test"]


def build(out_dir, split=None, log=print, every=20_000):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_split() if split is None else split
    reader = FastReader()
    info = {"split_file": config.SPLIT_PATH.name, "bandpass_hz": list(config.BANDPASS_HZ),
            "filter_order": config.FILTER_ORDER, "dtype": "float16", "sets": {}}
    start = time.time()
    for s in SETS:
        part = split[split["split"] == s].reset_index(drop=True)
        part.to_csv(out_dir / f"{s}_meta.csv", index=False)
        X = np.lib.format.open_memmap(out_dir / f"{s}_X.npy", mode="w+", dtype=np.float16,
                                      shape=(len(part), config.N_SAMPLES, len(config.COMPONENTS)))
        # Read in file order (fast), write each trace at its row in the split order
        order = np.argsort(part["trace_name"].map(reader.offsets).values)
        t = time.time()
        for k, row in enumerate(order, 1):
            X[row] = preprocess(reader.read(part.at[row, "trace_name"])).astype(np.float16)
            if k % every == 0 or k == len(order):
                speed = k / (time.time() - t)
                log(f"{s:10s} {k:>7,}/{len(order):,} ({k / len(order):4.0%}) | {speed:,.0f} traces/s "
                    f"| remaining ~{(len(order) - k) / speed / 60:.1f} min")
        X.flush()
        info["sets"][s] = {"n": len(part), "earthquakes": int(part["label"].sum()),
                           "noise": int((part["label"] == 0).sum())}
        del X
    info["build_seconds"] = round(time.time() - start, 1)
    with open(out_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)
    return info


def verify(out_dir, n=200, log=print):
    """Re-read random rows and compare them with a fresh preprocess of the original trace."""
    out_dir = Path(out_dir)
    reader = FastReader()
    worst = 0.0
    for s in SETS:
        meta = pd.read_csv(out_dir / f"{s}_meta.csv")
        X = np.load(out_dir / f"{s}_X.npy", mmap_mode="r")
        assert len(X) == len(meta), f"{s}: {len(X)} rows vs {len(meta)} in meta"
        rows = np.random.default_rng(config.SEED).choice(len(meta), min(n, len(meta)), replace=False)
        for r in rows:
            ref = preprocess(reader.read(meta.at[r, "trace_name"]))
            worst = max(worst, float(np.abs(X[r].astype(np.float32) - ref).max()))
        log(f"{s:10s} rows {len(X):,} match meta | label balance {meta['label'].mean():.3f}")
    log(f"Largest difference to the float32 preprocess over {3 * n} random traces: {worst:.5f}")
    return worst


def find_compact_dir():
    """Folder holding the compact dataset: Kaggle input if attached, else the local output folder."""
    import glob
    # Kaggle may mount the notebook output with or without its compact/ folder: look for train_X.npy.
    # validation_X.npy too: the Cyprus dataset also has info.json and train_X.npy (its sets are train/val/test)
    hits = [h for h in glob.glob("/kaggle/input/**/info.json", recursive=True)
            if (Path(h).parent / "train_X.npy").exists() and (Path(h).parent / "validation_X.npy").exists()]
    if hits:
        return Path(hits[0]).parent
    return config.OUTPUT_DIR / "compact"


def load(set_name, compact_dir=None):
    """Return (X memory-mapped float16 array, meta DataFrame) for one set."""
    d = Path(compact_dir) if compact_dir else find_compact_dir()
    return np.load(d / f"{set_name}_X.npy", mmap_mode="r"), pd.read_csv(d / f"{set_name}_meta.csv", low_memory=False)
