import json, sys

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# 04 · Build the compact training dataset

**Why:** Kaggle copies the full 91 GB STEAD file into every session before a notebook can use it.
All three models only need the 428,886 traces of `split_v3.csv`. This notebook writes them **once**,
already preprocessed (mean removed, band-pass 1-45 Hz, scaled to [-1, 1]), as float16 arrays:
about 15 GB instead of 91 GB. The training notebooks then use this notebook's output as their input.

**Output** (`/kaggle/working/compact/`): `{set}_X.npy` (n, 6000, 3) float16, `{set}_meta.csv`, `info.json`,
for set = train, validation, test.

This is a data-preparation step, with no learning involved: it can run in the background.
""")

code("""
import os, sys, glob, time
from pathlib import Path

if os.path.exists("/kaggle/input"):
    PROJECT = Path(glob.glob("/kaggle/input/**/src/config.py", recursive=True)[0]).parents[1]
else:
    PROJECT = Path(os.environ.get("STEAD_PROJECT_DIR", Path.cwd().parent))
sys.path.insert(0, str(PROJECT))

from src import config, compact
RUN_START = time.time()

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} | +{(time.time() - RUN_START) / 60:5.1f} min] {msg}", flush=True)

OUT = config.OUTPUT_DIR / "compact"
log(f"Split: {config.SPLIT_PATH.name} | band-pass {config.BANDPASS_HZ} Hz | output: {OUT}")
""")

code("""
info = compact.build(OUT, log=log)
log(f"Build finished in {info['build_seconds'] / 60:.1f} min")
info
""")

md("""
## Verification

Random rows of each set are re-read and compared with a fresh float32 preprocess of the original STEAD trace.
The only expected difference is float16 rounding (about 0.001 at most).
""")

code("""
worst = compact.verify(OUT, n=300, log=log)
assert worst < 0.01, "Compact data differs from the original preprocessing"
for f in sorted(OUT.iterdir()):
    log(f"{f.name:22s} {f.stat().st_size / 1e9:6.2f} GB")
log("Done")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", len(cells))
