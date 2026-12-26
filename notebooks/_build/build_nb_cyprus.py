"""Builds notebook 10: fine-tuning of the regional model on real Cyprus recordings picked by analysts (S wave fix).

Usage: python build_nb_cyprus.py <out.ipynb>
"""
import json, sys

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# 10 · Model 3 v3 regional, fine-tuned on real Cyprus recordings (S wave)

**Why.** On real Cyprus stations, the S arrival of the regional model (notebook 09, used in the app) is often wrong by
2 s or more: 3% of the S under 50 km, 23% at 50-150 km, mostly too late (src/s_refine.py, analyst picks of the
Geological Survey Department (GSD) and KOERI). The model learnt S on STEAD, mostly local earthquakes in North America;
at regional distance the S wave train is more complex and the model takes a later, stronger S energy, where the
analyst marks the first S onset. Rules on the output (rising edge of the S curve, AIC picker) did not fix it: the
model must see examples of the region with the right answer.

**What.** Start from the regional model and continue training gently (all weights, learning rate 1e-4) on:
- **real recordings of the Cyprus stations** (KO, CQ, GE) with the analysts' P and S (data/cyprus,
  src/build_cyprus_dataset.py): 4 min recordings; at every epoch new 60 s windows are cut with the P anywhere between
  3 and 50 s, plus a noise window before the P, each preprocessed exactly as in the app (src/cyprus.py);
- a **replay** of STEAD data (Mediterranean regional set and original training set) so that nothing learnt elsewhere
  is forgotten; its share of noise makes the whole training set 50 / 50 earthquakes / noise.

**Judged on**, before and after, with the same code:
- Cyprus **test** earthquakes, fixed before any training and never used here except for this final test: the
  earthquakes of Ram's Geological Survey package and about 15% of the others (grouped by earthquake);
- the Mediterranean test set and the official STEAD test set: nothing forgotten?
Best epoch = lowest weighted validation loss: 0.5 Cyprus + 0.25 Mediterranean + 0.25 original. An epoch that gains in
Cyprus but forgets elsewhere is not kept. Window-level scores here; the decisive test is the app's engine on whole
recordings, run locally afterwards (raw test of October 2026, GSD package, Cyprus test earthquakes).

### How to run (interactive mode)
1. Open with **Edit**; **Session options: Accelerator GPU T4 x2** (or P100).
2. Inputs: `stead-internship-code`, `stead-cyprus-analyst`, `stead-regional-mediterranean` and the output of
   `STEAD 04 Compact Dataset`.
3. In the start-switch cell, set `START = True`, then run the cells one by one.
4. The last cell packs the results: download `cnn_bilstm_phase_cyprus_b_results.zip` from the Output panel.

**Version B (2026-10-29).** The first run (model `cnn_bilstm_phase_cyprus`, 1,195 training recordings, EMSC 2024-2026
only) was not adopted: the S delay shrank but the large S errors at 100-150 km stayed (170 training recordings there).
This run uses the same notebook and settings on a larger dataset: EMSC 2024-2026 plus the ISC Reviewed Bulletin
2018-2023 (src/isc_download.py), with new gross-error checks on the labels (Wadati line, conflicting readings).
Only the data changed, so any difference comes from the data.

**Steps:** 1 data · 2 the regional model before fine-tuning (baseline) · 3 fine-tuning epoch by epoch · 4 test:
before vs after · 5 Cyprus test: S by distance, residuals and examples · 6 save and pack.
""")

code("""
import os, sys, glob, time, json, shutil
from pathlib import Path

if os.path.exists("/kaggle/input"):
    PROJECT = Path(glob.glob("/kaggle/input/**/src/config.py", recursive=True)[0]).parents[1]
else:
    PROJECT = Path(os.environ.get("STEAD_PROJECT_DIR", Path.cwd().parent))
sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from IPython.display import clear_output, display

from src import config, compact, cyprus, deep, phase
from src import evaluate as ev

MODEL, BASE = "cnn_bilstm_phase_cyprus_b", "cnn_bilstm_phase_regional"   # _b: dataset with ISC 2018-2023 (option B)
SMOKE = int(os.environ.get("SMOKE", 0))
for d in (config.FIGURES_DIR, config.METRICS_DIR, config.MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})
torch.manual_seed(config.SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUN_START = time.time()

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} | +{(time.time() - RUN_START) / 60:5.1f} min] {msg}", flush=True)

gpu = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "none"
log(f"Ready | fine-tuning {BASE} -> {MODEL} | device {DEVICE} ({gpu}) | smoke test: {SMOKE}")
if config.ON_KAGGLE and DEVICE.type != "cuda":
    log("WARNING: no GPU. Set Session options > Accelerator > GPU, otherwise training will be very slow.")
""")

md("""
## Start switch
Kaggle runs a notebook automatically when it is uploaded; training is run by hand. **Set `START = True`, then run the cells one by one.**
""")

code("""
START = False   # <- set to True in the Kaggle editor to begin training
if config.ON_KAGGLE and not START:
    raise RuntimeError("Training is run by hand: set START = True in this cell, then run the cells one by one.")
log("Start switch on: go ahead, run the next cells one by one")
""")

md("""
## 1. Data
**Cyprus** (whole recordings; windows cut on the fly), **Mediterranean** (STEAD, data/regional) and **original**
(compact dataset). The replay pool is drawn once; at every epoch a new random part of it is mixed with new Cyprus
windows. Its share of noise is chosen so that the training set is 50 / 50 earthquakes / noise.
""")

code("""
CY_DIR = Path(glob.glob("/kaggle/input/**/emsc_catalogue.csv", recursive=True)[0]).parent if config.ON_KAGGLE else PROJECT / "data" / "cyprus"
hits = glob.glob("/kaggle/input/**/reg_train_X.npy", recursive=True)
REG_DIR = Path(hits[0]).parent if hits else PROJECT / "data" / "regional"
COMPACT_DIR = compact.find_compact_dir()
REPLAY_RATIO = 2.0                           # replay items per Cyprus item at every epoch
N_POOL = 60 if SMOKE else 10_000             # replay pool: Mediterranean traces, and as many original traces
N_VAL_ORIG = 60 if SMOKE else 5_000          # original validation traces per class, to watch for forgetting
rng = np.random.default_rng(config.SEED)

def take(arr, rows):
    rows = np.sort(np.asarray(rows))
    out = np.empty((len(rows),) + arr.shape[1:], dtype=np.float16)
    for i in range(0, len(rows), 20_000):
        out[i:i + 20_000] = arr[rows[i:i + 20_000]]
    return out, rows

def sample(n_total, n):
    return np.arange(n_total) if not SMOKE else rng.choice(n_total, min(n, n_total), replace=False)

X, meta = {}, {}
for s in ["train", "val", "test"]:                                   # Cyprus: whole recordings, small enough for memory
    m = pd.read_csv(CY_DIR / f"{s}_meta.csv")
    rows = np.sort(sample(len(m), SMOKE))
    X[f"cy_{s}"] = np.load(CY_DIR / f"{s}_X.npy")[rows]
    meta[f"cy_{s}"] = m.iloc[rows].reset_index(drop=True)
    log(f"cy_{s:5s} {len(rows):>5,} recordings, {meta[f'cy_{s}'].event_id.nunique():>3} earthquakes, "
        f"{meta[f'cy_{s}'].station.nunique()} stations, median distance {meta[f'cy_{s}'].distance_km.median():.0f} km")

for s in ["reg_train", "reg_val", "reg_test"]:
    arr = np.load(REG_DIR / f"{s}_X.npy", mmap_mode="r")
    m = pd.read_csv(REG_DIR / f"{s}_meta.csv", low_memory=False)
    rows = rng.choice(len(m), min(N_POOL, len(m)), replace=False) if s == "reg_train" else sample(len(m), SMOKE)
    X[s], rows = take(arr, rows)
    meta[s] = m.iloc[rows].reset_index(drop=True)
    log(f"{s:9s} {len(rows):>6,} traces ({int(meta[s].label.sum()):,} earthquakes)")

arr, m = compact.load("train", COMPACT_DIR)
rows = np.concatenate([rng.choice(np.flatnonzero(m.label.values == l), N_POOL // 2, replace=False) for l in (0, 1)])
Xo, rows = take(arr, rows)
X["replay"] = np.concatenate([X.pop("reg_train"), Xo])
meta["replay"] = pd.concat([meta.pop("reg_train").assign(source="Mediterranean"), m.iloc[rows].assign(source="original")],
                           ignore_index=True)
del Xo
arr, m = compact.load("validation", COMPACT_DIR)
rows = np.concatenate([rng.choice(np.flatnonzero(m.label.values == l), N_VAL_ORIG, replace=False) for l in (0, 1)])
X["val_orig"], rows = take(arr, rows); meta["val_orig"] = m.iloc[rows].reset_index(drop=True)
arr, m = compact.load("test", COMPACT_DIR)
rows = sample(len(m), 4 * SMOKE)
X["test"], rows = take(arr, rows); meta["test"] = m.iloc[rows].reset_index(drop=True)
log(f"replay pool {len(meta['replay']):,} | original validation sample {len(meta['val_orig']):,} | original test {len(meta['test']):,}")

def stead(s, augment=False):
    mm = meta[s]
    return phase.PhaseDataset(X[s], mm.label, mm.p_arrival_sample, mm.s_arrival_sample,
                              augment=augment, taper=True, fill="noise", max_right_s=45)

datasets = {"cy_train": cyprus.CyprusWindows(X["cy_train"], meta["cy_train"], train=True),
            "cy_val": cyprus.CyprusWindows(X["cy_val"], meta["cy_val"], train=False),
            "cy_test": cyprus.CyprusWindows(X["cy_test"], meta["cy_test"], train=False),
            "replay": stead("replay", augment=True), **{s: stead(s) for s in ["reg_val", "reg_test", "val_orig", "test"]}}

# replay: as many noise traces as needed for a 50 / 50 training set
n_cy = len(datasets["cy_train"])
cy_eq = len(meta["cy_train"]) * cyprus.EQ_WINDOWS
n_rep = int(REPLAY_RATIO * n_cy)
rep_eq_share = float(np.clip((0.5 * (n_cy + n_rep) - cy_eq) / n_rep, 0.1, 0.9))
REP_EQ = np.flatnonzero(meta["replay"].label.values == 1)
REP_NZ = np.flatnonzero(meta["replay"].label.values == 0)

BATCH = 128
workers = 2 if config.ON_KAGGLE else 0
pin = DEVICE.type == "cuda"

def train_loader():
    \"\"\"New Cyprus windows and a new part of the replay pool at every epoch.\"\"\"
    k = int(round(rep_eq_share * n_rep))
    idx = np.concatenate([rng.choice(REP_EQ, k, replace=k > len(REP_EQ)), rng.choice(REP_NZ, n_rep - k, replace=n_rep - k > len(REP_NZ))])
    ds = ConcatDataset([datasets["cy_train"], Subset(datasets["replay"], idx)])
    return DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=workers, pin_memory=pin, drop_last=True,
                      worker_init_fn=cyprus.worker_init if workers else None)

loaders = {s: DataLoader(datasets[s], batch_size=512, num_workers=workers, pin_memory=pin)
           for s in ["cy_val", "cy_test", "reg_val", "reg_test", "val_orig", "test"]}
log(f"each epoch: {n_cy:,} Cyprus windows ({cy_eq:,} with the earthquake) + {n_rep:,} replay ({rep_eq_share:.0%} earthquakes) "
    f"= {n_cy + n_rep:,} windows, about 50 / 50")
pd.DataFrame({s: {"items": len(datasets[s])} for s in datasets}).T
""")

md("""
## 2. The regional model before fine-tuning (baseline)
Same sets, same code, same machine: the comparison after fine-tuning is fair. Picks are read at the app's threshold
(0.15, `PICK_THRESHOLD_APP`): at the usual 0.3 many uncertain S count as "not picked", while the app shows them. For the
S, besides the F1 (pick within 0.5 s), the share of windows with the analyst's S where the model's S is within 1 s,
2 s or more away (the large errors this notebook is about), or not picked.
""")

code("""
def load_base():
    net = phase.CNNBiLSTMPhase().to(DEVICE)
    ck = torch.load(CY_DIR / f"{BASE}.pt", map_location=DEVICE, weights_only=True)
    net.load_state_dict(ck["state_dict"])
    return net

def s_detail(out):
    \"\"\"S picks of the windows that contain an analyst S: within 0.5 s, within 1 s, 2 s or more away, no S picked.\"\"\"
    k = out["true_s"] >= 0
    has = out["pick_s"][k] >= 0
    err = np.abs(out["pick_s"][k] - out["true_s"][k]) / config.SAMPLING_RATE
    n = max(int(k.sum()), 1)
    return {"S windows": int(k.sum()), "S within 0.5 s": float((has & (err <= 0.5)).sum() / n),
            "S within 1 s": float((has & (err <= 1)).sum() / n), "S off by 2 s or more": float((has & (err >= 2)).sum() / n),
            "S not picked": float((~has).sum() / n), "S median error (s)": float(np.median(err[has])) if has.any() else np.nan}

PICK_THRESHOLD_APP = 0.15      # the app's laboratory setting (app/inference.py)

def scores(net, s):
    out = phase.run_epoch(net, loaders[s], DEVICE, pick_threshold=PICK_THRESHOLD_APP)
    d = ev.compute_metrics(out["label"], out["prob"])
    pm, sm = phase.pick_metrics(out["pick_p"], out["true_p"]), phase.pick_metrics(out["pick_s"], out["true_s"])
    return out, {"loss": out["loss"], "detection F1": d["f1"], "recall": d["recall"], "false alarms": d["FP"], "missed": d["FN"],
                 "P F1": pm["f1"], "P MAE (s)": pm["mae_s"], "S F1": sm["f1"], "S MAE (s)": sm["mae_s"], **s_detail(out)}

base = load_base()
BEFORE, BEFORE_OUT = {}, {}
for s in ["cy_val", "cy_test", "reg_val", "val_orig", "reg_test", "test"]:
    BEFORE_OUT[s], BEFORE[s] = scores(base, s)
    log(f"before | {s:8s} | P F1 {BEFORE[s]['P F1']:.4f} | S F1 {BEFORE[s]['S F1']:.4f} | S within 1 s {BEFORE[s]['S within 1 s']:.3f} "
        f"| S off by >= 2 s {BEFORE[s]['S off by 2 s or more']:.3f} | detection F1 {BEFORE[s]['detection F1']:.4f}")
del base
pd.DataFrame(BEFORE).T.round(4)
""")

md("""
## 3. Fine-tuning, epoch by epoch
Starts from the regional model. Learning rate 1e-4, halved after 1 epoch without improvement, early stopping after 4.
Best epoch = lowest weighted validation loss (0.5 Cyprus + 0.25 Mediterranean + 0.25 original); it must beat the
regional model itself (epoch 0).
""")

code("""
WEIGHTS = {"cy_val": 0.5, "reg_val": 0.25, "val_orig": 0.25}
model = load_base()
N_PARAMS = deep.count_parameters(model)
EPOCHS = 2 if SMOKE else 20
PATIENCE = 4
LR = 1e-4
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
best_path = config.MODELS_DIR / f"{MODEL}.pt"
history, waited, best_epoch = [], 0, 0
best_loss = sum(w * BEFORE[s]["loss"] for s, w in WEIGHTS.items())       # must beat the regional model itself
torch.save(model.state_dict(), best_path)

def show(history, note):
    h = pd.DataFrame(history)
    clear_output(wait=True)
    fig, axes = plt.subplots(1, 4, figsize=(21, 4))
    axes[0].plot(h.epoch, h.train_loss, "o-", label="train")
    for s, c in [("cy_val", "tab:red"), ("reg_val", "tab:blue"), ("val_orig", "tab:orange")]:
        axes[0].plot(h.epoch, h[f"{s}_loss"], "o-", color=c, label=s)
    axes[0].set(title="Loss (lower is better)", xlabel="Epoch"); axes[0].legend(fontsize=8)
    for ax, key, title in [(axes[1], "S within 1 s", "S within 1 s"), (axes[2], "S off by 2 s or more", "S off by 2 s or more (lower is better)"),
                           (axes[3], "P F1", "P picking F1")]:
        for s, c in [("cy_val", "tab:red"), ("reg_val", "tab:blue"), ("val_orig", "tab:orange")]:
            ax.plot(h.epoch, h[f"{s}_{key}"], "o-", color=c, label=s)
            ax.axhline(BEFORE[s][key], color=c, ls=":", lw=1)
        ax.set(title=f"{title} (dotted: before)", xlabel="Epoch"); ax.legend(fontsize=8)
    fig.suptitle(f"{MODEL} fine-tuning {note}")
    fig.tight_layout(); plt.show()
    display(h.round(4))
    return fig

fig = None
for epoch in range(1, EPOCHS + 1):
    t = time.time()
    def progress(b, nb, epoch=epoch):
        if b % max(1, nb // 10) == 0 or b == nb:
            print(f"  epoch {epoch}: batch {b:,}/{nb:,} ({b / nb:4.0%}) | {time.time() - t:.0f} s", flush=True)
    tr = phase.run_epoch(model, train_loader(), DEVICE, optimizer, scaler, progress)
    row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss": tr["loss"]}
    for s in WEIGHTS:
        _, sc = scores(model, s)
        row.update({f"{s}_{k}": sc[k] for k in ["loss", "P F1", "S F1", "S within 1 s", "S off by 2 s or more", "detection F1"]})
    row["seconds"] = round(time.time() - t, 1)
    sel = sum(w * row[f"{s}_loss"] for s, w in WEIGHTS.items())
    scheduler.step(sel)
    history.append(row)
    if sel < best_loss:
        best_loss, waited, best_epoch = sel, 0, epoch
        torch.save(model.state_dict(), best_path)
        note = f"(epoch {epoch}: new best model saved)"
    else:
        waited += 1
        note = f"(epoch {epoch}: no improvement for {waited} epoch(s))"
    fig = show(history, note)
    log(f"epoch {epoch:2d} | {row['seconds']:.0f} s | Cyprus S within 1 s {row['cy_val_S within 1 s']:.3f}, off by >= 2 s "
        f"{row['cy_val_S off by 2 s or more']:.3f} | Mediterranean S F1 {row['reg_val_S F1']:.4f} | original S F1 {row['val_orig_S F1']:.4f} {note}")
    if waited >= PATIENCE:
        log(f"Early stopping. Best epoch: {best_epoch}")
        break

pd.DataFrame(history).to_csv(config.METRICS_DIR / f"{MODEL}_training_history.csv", index=False)
if fig is not None:
    fig.savefig(config.FIGURES_DIR / f"{MODEL}_training_curves.png", dpi=150, bbox_inches="tight")
model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
log(f"Best model reloaded (epoch {best_epoch}; epoch 0 would mean that no epoch beat the regional model)")
""")

md("""
## 4. Test: the regional model vs the fine-tuned model
`cy_test`: Cyprus earthquakes never used in this notebook before now. `reg_test`: Mediterranean STEAD earthquakes never
seen. `test`: the official STEAD test set (forgetting check).
""")

code("""
AFTER, AFTER_OUT = {}, {}
TESTS = ["cy_test", "reg_test", "test"]
for s in TESTS:
    AFTER_OUT[s], AFTER[s] = scores(model, s)
cols = ["detection F1", "recall", "false alarms", "missed", "P F1", "P MAE (s)", "S F1", "S within 0.5 s", "S within 1 s",
        "S off by 2 s or more", "S not picked", "S median error (s)"]
comp = pd.concat({f"{s} | {name}": pd.Series(res[s])[cols] for s in TESTS for name, res in [("before", BEFORE), ("after", AFTER)]}, axis=1)
comp = comp.astype(float).round(4)
comp.to_csv(config.METRICS_DIR / f"{MODEL}_comparison.csv")
for s in TESTS:
    log(f"{s:8s} | S within 1 s {BEFORE[s]['S within 1 s']:.3f} -> {AFTER[s]['S within 1 s']:.3f} | S off by >= 2 s "
        f"{BEFORE[s]['S off by 2 s or more']:.3f} -> {AFTER[s]['S off by 2 s or more']:.3f} | P F1 {BEFORE[s]['P F1']:.4f} -> "
        f"{AFTER[s]['P F1']:.4f} | detection F1 {BEFORE[s]['detection F1']:.4f} -> {AFTER[s]['detection F1']:.4f}")
comp
""")

md("""
## 5. Cyprus test: S by distance, residuals and examples
""")

code("""
mt = datasets["cy_test"]
rec = np.repeat(np.arange(len(meta["cy_test"])), mt.per_rec)
dist = meta["cy_test"].distance_km.values[rec]
bins = pd.cut(dist, [-1, 50, 100, 150, 1000], labels=["< 50", "50-100", "100-150", ">= 150"])
rows = []
for name, out in [("before", BEFORE_OUT["cy_test"]), ("after", AFTER_OUT["cy_test"])]:
    for g in bins.categories:
        k = np.asarray(bins == g)
        if (out["true_s"][k] >= 0).sum() == 0:
            continue
        sub = {kk: out[kk][k] for kk in ["pick_s", "true_s"]}
        rows.append({"model": name, "distance km": g, **s_detail(sub)})
by_dist = pd.DataFrame(rows).round(3)
by_dist.to_csv(config.METRICS_DIR / f"{MODEL}_cy_test_by_distance.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(19, 4.5))
for ax, k in zip(axes[:2], ["S within 1 s", "S off by 2 s or more"]):
    p = by_dist.pivot(index="distance km", columns="model", values=k).reindex(bins.categories).dropna()[["before", "after"]]
    p.plot.bar(ax=ax, color=["tab:gray", "tab:green"], rot=0)
    ax.set(title=f"Cyprus test: {k} by distance", ylim=(0, 1.05), xlabel="distance (km)")
for name, out, c in [("before", BEFORE_OUT["cy_test"], "tab:gray"), ("after", AFTER_OUT["cy_test"], "tab:green")]:
    ok = (out["pick_s"] >= 0) & (out["true_s"] >= 0)
    axes[2].hist(np.clip((out["pick_s"][ok] - out["true_s"][ok]) / 100, -5, 5), bins=np.linspace(-5, 5, 101), histtype="step", lw=1.5, color=c, label=name)
axes[2].set(title="Cyprus test: S residuals (model - analyst, s)", xlabel="seconds, clipped to +/- 5"); axes[2].legend()
fig.tight_layout(); fig.savefig(config.FIGURES_DIR / f"{MODEL}_cy_test.png", dpi=150, bbox_inches="tight"); plt.show()
display(by_dist)

# examples: the test windows where the regional model's S was the most wrong, before and after
out_b, out_a = BEFORE_OUT["cy_test"], AFTER_OUT["cy_test"]
err_b = np.where((out_b["pick_s"] >= 0) & (out_b["true_s"] >= 0), np.abs(out_b["pick_s"] - out_b["true_s"]), -1)
pick = np.argsort(err_b)[::-1][:6]
base = load_base()
fig, axes = plt.subplots(len(pick), 1, figsize=(15, 2.6 * len(pick)), sharex=True)
for ax, i in zip(np.atleast_1d(axes), pick):
    x, _, _, true = mt[i]
    r, start, _ = mt.window(i)
    with torch.no_grad():
        _, cb = phase.predict(base, x.numpy().T[None], DEVICE)
        _, ca = phase.predict(model, x.numpy().T[None], DEVICE)
    tsec = np.arange(config.N_SAMPLES) / config.SAMPLING_RATE
    ax.plot(tsec, x[0].numpy() * 0.5 + 1.2, color="0.6", lw=0.4)
    ax.plot(tsec, cb[0, 1], color="tab:gray", label="S before"); ax.plot(tsec, ca[0, 1], color="tab:green", label="S after")
    ax.axvline(true[1].item() / 100, color="tab:blue", ls="--", label="analyst S"); ax.axvline(true[0].item() / 100, color="tab:red", ls="--", label="analyst P")
    ax.set_title(f"{meta['cy_test'].recording[r]} | {meta['cy_test'].distance_km[r]:.0f} km | S phase {meta['cy_test'].s_phase[r]}", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
np.atleast_1d(axes)[-1].set_xlabel("seconds in the window (grey: East component)")
fig.tight_layout(); fig.savefig(config.FIGURES_DIR / f"{MODEL}_cy_test_examples.png", dpi=120, bbox_inches="tight"); plt.show()
del base
""")

md("""
## 6. Saving the model and packing the results
The checkpoint has the same format as the regional model, so the app and the evaluation scripts can load it directly.
""")

code("""
torch.save({"model": MODEL, "base": BASE, "state_dict": model.state_dict(), "threshold": config.THRESHOLD, "bandpass_hz": config.BANDPASS_HZ,
            "taper_seconds": config.TAPER_SECONDS, "pick_threshold": phase.PICK_THRESHOLD, "sigma_s": phase.SIGMA_S,
            "best_epoch": best_epoch, "n_parameters": N_PARAMS, "learning_rate": LR, "replay_ratio": REPLAY_RATIO,
            "cyprus_train_recordings": len(meta["cy_train"]), "cyprus_test_events": sorted(meta["cy_test"].event_id.unique())}, best_path)
info = {"model_file_mb": round(best_path.stat().st_size / 1e6, 2), "n_parameters": N_PARAMS, "device": str(DEVICE),
        "train_seconds_total": float(pd.DataFrame(history).seconds.sum()) if history else 0.0, "epochs_run": len(history),
        "best_epoch": best_epoch, "cyprus_train_recordings": len(meta["cy_train"]), "windows_per_epoch": n_cy + n_rep, "smoke": SMOKE}
json.dump(info, open(config.METRICS_DIR / f"{MODEL}_cost.json", "w"), indent=2)
export = config.OUTPUT_DIR / "export"
shutil.rmtree(export, ignore_errors=True)
for sub in ["results/figures", "results/metrics", "models"]:
    (export / sub).mkdir(parents=True, exist_ok=True)
for f in config.FIGURES_DIR.glob(f"{MODEL}_*"):
    shutil.copy2(f, export / "results/figures" / f.name)
for f in config.METRICS_DIR.glob(f"{MODEL}_*"):
    shutil.copy2(f, export / "results/metrics" / f.name)
shutil.copy2(best_path, export / "models" / best_path.name)
zip_path = shutil.make_archive(str(config.OUTPUT_DIR / f"{MODEL}_results"), "zip", export)
log(f"Model saved ({info['model_file_mb']} MB). Packed {zip_path}: download it from the Output panel")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", len(cells))
