"""Project-wide settings: paths, random seed, subset size, decision threshold and remarks.

Every notebook and script imports from here so that local runs and Kaggle runs
use exactly the same data, split and output format.
"""
import glob
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
ON_KAGGLE = os.path.exists("/kaggle/input")

if ON_KAGGLE:
    _h5 = glob.glob("/kaggle/input/**/merge.hdf5", recursive=True)
    _csv = glob.glob("/kaggle/input/**/merge.csv", recursive=True)
    HDF5_PATH = Path(_h5[0]) if _h5 else None
    CSV_PATH = Path(_csv[0]) if _csv else None
    OUTPUT_DIR = Path("/kaggle/working")
else:
    DATA_DIR = PROJECT_DIR / "data" / "STEAD"
    HDF5_PATH = DATA_DIR / "merge.hdf5"
    CSV_PATH = DATA_DIR / "merge.csv"
    OUTPUT_DIR = PROJECT_DIR

# Optional override, used for quick local tests so they never overwrite real results
if os.environ.get("STEAD_OUTPUT_DIR"):
    OUTPUT_DIR = Path(os.environ["STEAD_OUTPUT_DIR"])

# v1: first split, before the quality audit (kept for reference)
# v2: same method, defective traces removed (identical or dead components, see src/audit_traces.py)
# v3: same method, maximum balanced size: every clean noise trace and as many earthquakes (428,886 traces)
SPLIT_PATH = PROJECT_DIR / "data" / "splits" / "split_v3.csv"
# Byte positions are identical on Kaggle: it is the same merge.hdf5 file
INDEX_PATH = PROJECT_DIR / "data" / "STEAD" / "trace_index.csv"
AUDIT_PATH = (OUTPUT_DIR if ON_KAGGLE else PROJECT_DIR / "data" / "STEAD") / "trace_audit.csv"
# Data from elsewhere, never used for training: INSTANCE sample (INGV, Italy, CC BY 4.0), see src/build_instance_list.py
INSTANCE_DIR = PROJECT_DIR / "data" / "INSTANCE" / "sample_v3"
INSTANCE_LIST_PATH = PROJECT_DIR / "data" / "INSTANCE" / "instance_list.csv"
FIGURES_DIR = OUTPUT_DIR / "results" / "figures"
METRICS_DIR = OUTPUT_DIR / "results" / "metrics"
MODELS_DIR = OUTPUT_DIR / "models"

# Reproducibility
SEED = 42

# Balanced subset: same number of earthquake and noise traces
# None = as many as possible: all clean noise traces and the same number of earthquakes
N_PER_CLASS = None
SPLIT_RATIOS = {"train": 0.80, "validation": 0.10, "test": 0.10}

# Trace format
N_SAMPLES = 6000          # 60 s at 100 Hz
SAMPLING_RATE = 100       # Hz
COMPONENTS = ("E", "N", "Z")

# Preprocessing band-pass filter (decided 2026-10-14 for real-world use, see src/data.py)
BANDPASS_HZ = (1.0, 45.0)
FILTER_ORDER = 4

# Edge taper (decided 2026-10-15, Model 3 only): STEAD earthquake traces mostly have edges brought
# to zero, noise traces much less often, and Models 1 and 2 partly learned "tapered edges = earthquake".
# Model 3 applies the same cosine (Tukey) taper to every trace so that all traces share the same edges.
TAPER_SECONDS = 3.0

# Label: the output column is trace_category
LABEL_COLUMN = "trace_category"
LABEL_MAP = {"earthquake_local": 1, "noise": 0}

# Output format requested by the supervisor: a probability plus a remark
THRESHOLD = 0.5
REMARK_HIGH = "High probability of earthquake occurrence"
REMARK_LOW = "Low probability of earthquake occurrence"
