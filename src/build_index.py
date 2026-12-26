"""Build trace_index.csv: the byte position of every trace inside merge.hdf5.

Walks the HDF5 group once (~10 minutes for 1.27 million traces) and records, for each
trace, where its data starts in the file. Afterwards `FastReader` reads any trace
directly at that position.

Usage (from the project folder):
    python -m src.build_index
"""
import time

import h5py
import pandas as pd

from . import config


def main():
    rows, bad = [], []
    start = time.time()
    with h5py.File(config.HDF5_PATH, "r") as h5:
        gid = h5["data"].id

        def visit(name):
            ds = h5py.h5d.open(gid, name)
            off = ds.get_offset()
            if off is None or ds.shape != (config.N_SAMPLES, 3) or ds.dtype.str != "<f4":
                bad.append(name.decode())
            else:
                rows.append((name.decode(), off))
            if len(rows) % 100_000 == 0:
                print(f"{len(rows):,} traces indexed ({time.time() - start:.0f} s)", flush=True)

        gid.links.iterate(visit)

    index = pd.DataFrame(rows, columns=["trace_name", "offset"])
    index.to_csv(config.INDEX_PATH, index=False)
    print(f"Saved {len(index):,} traces to {config.INDEX_PATH} in {time.time() - start:.0f} s")
    print(f"Traces not stored as a contiguous float32 (6000, 3) block: {len(bad)}")


if __name__ == "__main__":
    main()
