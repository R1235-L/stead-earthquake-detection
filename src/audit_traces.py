"""Quality audit of every STEAD trace, before any training.

For each of the 1,265,657 traces it checks the waveform itself:
- non-finite values (NaN, infinity)
- all-zero traces (no signal at all)
- dead components (one of E, N, Z is a flat line)
- identical components (E = N = Z: single-channel station copied three times)
- clipping (the sensor saturated: many samples stuck at the maximum amplitude)
and, for earthquakes, the consistency of the P and S labels.

Writes data/STEAD/trace_audit.csv (one row per trace) and prints a summary.

Usage (from the project folder, after `python -m src.build_index`):
    python -m src.audit_traces
"""
import time

import numpy as np
import pandas as pd

from . import config
from .data import FastReader, load_metadata


def audit_waveform(w):
    finite = np.isfinite(w)
    n_nonfinite = int((~finite).sum())
    if n_nonfinite:
        w = np.where(finite, w, 0.0)
    std = w.std(axis=0)
    max_abs = float(np.abs(w).max())
    identical = bool(np.array_equal(w[:, 0], w[:, 1]) and np.array_equal(w[:, 1], w[:, 2]))
    # Share of samples within 0.1% of the peak: high values mean the sensor was saturated
    clip_frac = float((np.abs(w) >= 0.999 * max_abs).mean()) if max_abs > 0 else 0.0
    return (n_nonfinite, max_abs, *std.tolist(), int((std == 0).sum()), identical, clip_frac)


def main():
    meta = load_metadata(["trace_name", "trace_category", "p_arrival_sample", "s_arrival_sample"])
    reader = FastReader()
    # Read in file order: sequential reads are much faster than random ones
    meta["offset"] = meta["trace_name"].map(reader.offsets)
    meta = meta.sort_values("offset").reset_index(drop=True)

    cols = ["n_nonfinite", "max_abs", "std_E", "std_N", "std_Z", "dead_components",
            "identical_components", "clip_frac"]
    results = []
    start = time.time()
    for i, name in enumerate(meta["trace_name"]):
        results.append(audit_waveform(reader.read(name)))
        if (i + 1) % 100_000 == 0:
            print(f"{i + 1:,} traces audited ({time.time() - start:.0f} s)", flush=True)

    audit = pd.concat([meta[["trace_name", "trace_category"]], pd.DataFrame(results, columns=cols)], axis=1)

    # Label consistency for earthquakes: P and S must lie inside the 6000-sample window, S after P
    eq = meta["trace_category"] == "earthquake_local"
    p, s = meta["p_arrival_sample"], meta["s_arrival_sample"]
    audit["bad_phase_labels"] = eq & ~((p >= 0) & (p < config.N_SAMPLES) & (s > p) & (s < config.N_SAMPLES))

    audit["flag_nonfinite"] = audit["n_nonfinite"] > 0
    audit["flag_all_zero"] = audit["max_abs"] == 0
    audit["flag_dead_component"] = (audit["dead_components"] > 0) & ~audit["flag_all_zero"]
    audit["flag_identical"] = audit["identical_components"] & ~audit["flag_all_zero"]
    audit.to_csv(config.AUDIT_PATH, index=False)
    print(f"Saved {len(audit):,} rows to {config.AUDIT_PATH} in {time.time() - start:.0f} s")

    flags = ["flag_nonfinite", "flag_all_zero", "flag_dead_component", "flag_identical", "bad_phase_labels"]
    print("\nTraces flagged, by class:")
    print(audit.groupby("trace_category")[flags].sum().T)
    print("\nclip_frac quantiles by class:")
    print(audit.groupby("trace_category")["clip_frac"].quantile([0.5, 0.99, 0.999]).unstack())


if __name__ == "__main__":
    main()
