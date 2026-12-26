"""Edge robustness check, run locally, on the same 8,000 STEAD test traces as the Kaggle notebooks (section 6).

STEAD earthquake traces have tapered edges and noise traces do not, so a model can separate the classes by
looking at the edges only. The check changes the edges of every trace and counts the errors:
  - original traces
  - same 3 s taper on all traces (noise traces now have tapered edges, like earthquakes)
  - first and last 1 s set to zero
The traces are the 4,000 earthquakes and 4,000 noise traces drawn with random_state=3 from the test set of
split_v3, preprocessed as in the compact dataset (float16). Models 1 and 2 see the plain preprocessed traces;
the phase models apply their own taper afterwards, as in training. Inference only, no training.

Usage (from the project folder):
    python -m src.edge_check
Writes results/metrics/edge_check_local.csv
"""
import time

import numpy as np
import pandas as pd
import torch
from scipy.signal.windows import tukey

from . import config, phase
from .compare import load_models
from .data import FastReader, apply_taper, load_split, preprocess

PHASE_MODELS = {"cnn_bilstm_phase": "Model 3 v3 (before regional fine-tuning)",
                "cnn_bilstm_phase_regional": "Model 3 v3 regional (selected)"}
OUT = config.METRICS_DIR / "edge_check_local.csv"


def sample_traces():
    split = load_split()
    mt = split[split["split"] == "test"].reset_index(drop=True)
    idx = np.sort(pd.concat([mt[mt.label == lab].sample(4000, random_state=3) for lab in (0, 1)]).index.values)
    reader = FastReader()
    names = mt.trace_name.values[idx]
    order = np.argsort([reader.offsets[n] for n in names])          # read in file order (fast)
    X = np.empty((len(names), config.N_SAMPLES, 3), dtype=np.float32)
    for k in order:
        X[k] = preprocess(reader.read(names[k]))
    return X.astype(np.float16).astype(np.float32), mt.label.values[idx]   # same precision as the compact dataset


def variants(X):
    extra = tukey(config.N_SAMPLES, 0.1)[:, None].astype(np.float32)
    zero = X.copy()
    zero[:, :100] = 0
    zero[:, -100:] = 0
    return {"original traces": X, "same 3 s taper on all traces": X * extra, "first and last 1 s set to zero": zero}


def phase_proba(model, X, batch=256):
    out = []
    for i in range(0, len(X), batch):
        b = np.stack([apply_taper(x) for x in X[i:i + batch]])
        out.append(phase.predict(model, b)[0])
    return np.concatenate(out)


def main():
    torch.set_num_threads(4)
    start = time.time()
    X, y = sample_traces()
    print(f"{len(X):,} traces read and preprocessed ({time.time() - start:.0f} s)", flush=True)
    models = {}
    base = load_models()
    models["Model 1: Random Forest"] = lambda V: np.concatenate([base["random_forest"][0](V[i:i + 500]) for i in range(0, len(V), 500)])
    models["Model 2: CNN 1D"] = lambda V: np.concatenate([base["cnn1d"][0](V[i:i + 500]) for i in range(0, len(V), 500)])
    for key, label in PHASE_MODELS.items():
        ck = torch.load(config.MODELS_DIR / f"{key}.pt", map_location="cpu", weights_only=True)
        m = phase.CNNBiLSTMPhase()
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models[label] = lambda V, m=m: phase_proba(m, V)
    rows = []
    for name, V in variants(X).items():
        for label, fn in models.items():
            p = np.asarray(fn(V)).ravel()
            missed, alarms = int(((y == 1) & (p < 0.5)).sum()), int(((y == 0) & (p >= 0.5)).sum())
            rows.append({"model": label, "test": name, "missed earthquakes": missed, "false alarms": alarms})
            print(f"{label:42s} | {name:32s} | missed {missed:4d} | false alarms {alarms:4d} ({time.time() - start:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("written", OUT)


if __name__ == "__main__":
    main()
