"""Builds notebook 09: regional fine-tuning of Model 3 v3 on STEAD Mediterranean earthquakes.

Usage: python build_nb_regional.py <out.ipynb>
"""
import json, sys

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# 09 · Model 3 v3, regional fine-tuning (Mediterranean)

**Why.** On 72,701 STEAD earthquakes never seen in training, Model 3 v3 detects as well everywhere (recall 0.99+), but
its P and S picks are clearly weaker for Mediterranean earthquakes, even at equal distance (beyond 50 km: P F1 0.84
vs 0.96, S F1 0.69 vs 0.92 at 50-150 km). 93.7% of its training earthquakes come from North America.

**What.** Start from the trained v3 weights and continue training gently (learning rate 10 times lower) on:
- the regional set `reg_train` (data/regional, src/build_regional.py): 19,807 Mediterranean earthquakes never used
  before, with analyst P and S picks, and 4,117 noise traces from stations of the region;
- a **replay** of the original training data (split_v3 train, compact dataset), so that the model does not forget
  what it learned elsewhere (catastrophic forgetting); the replay also restores the 50 / 50 balance.

**Judged on** (the same sets for v3 and for the fine-tuned model, both evaluated in this notebook):
- `reg_test`: 2,625 traces of 1,239 Mediterranean earthquakes never seen by v3 nor by the fine-tuning (grouped by earthquake);
- the official split_v3 **test** set (42,804 traces): nothing forgotten?
Best epoch = lowest mean of the regional and the original validation losses.

### How to run (interactive mode)
1. Open with **Edit**; **Session options: Accelerator GPU T4 x2** (or P100).
2. Inputs: `stead-internship-code`, `stead-regional-mediterranean` and the output of `STEAD 04 Compact Dataset`.
3. In the start-switch cell, set `START = True`, then run the cells one by one.
4. The last cell packs the results: download `cnn_bilstm_phase_regional_results.zip` from the Output panel.

**Steps:** 1 data · 2 v3 before fine-tuning (baseline) · 3 fine-tuning epoch by epoch · 4 test: v3 vs fine-tuned ·
5 picking by distance · 6 save and pack.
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
from torch.utils.data import DataLoader
from IPython.display import clear_output, display

from src import config, compact, deep, phase
from src import evaluate as ev

MODEL, BASE = "cnn_bilstm_phase_regional", "cnn_bilstm_phase"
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
Regional sets (Mediterranean) and the original sets (compact dataset). The replay draws earthquakes and noise from the
original training set so that the training set is balanced: as many noise traces as earthquakes.
""")

code("""
hits = glob.glob("/kaggle/input/**/reg_train_X.npy", recursive=True)
REG_DIR = Path(hits[0]).parent if hits else PROJECT / "data" / "regional"
COMPACT_DIR = compact.find_compact_dir()
N_REPLAY_EQ = 60 if SMOKE else 20_000        # original training earthquakes replayed
N_VAL_ORIG = 60 if SMOKE else 5_000          # original validation traces per class, to watch for forgetting
rng = np.random.default_rng(config.SEED)

def take(arr, rows):
    rows = np.sort(np.asarray(rows))
    out = np.empty((len(rows),) + arr.shape[1:], dtype=np.float16)
    for i in range(0, len(rows), 20_000):
        out[i:i + 20_000] = arr[rows[i:i + 20_000]]
    return out, rows

X, meta = {}, {}
for s in ["reg_train", "reg_val", "reg_test"]:
    arr = np.load(REG_DIR / f"{s}_X.npy", mmap_mode="r")
    m = pd.read_csv(REG_DIR / f"{s}_meta.csv", low_memory=False)
    rows = np.arange(len(m)) if not SMOKE else rng.choice(len(m), min(SMOKE, len(m)), replace=False)
    X[s], rows = take(arr, rows)
    meta[s] = m.iloc[rows].reset_index(drop=True)
    log(f"{s:9s} {len(rows):>6,} traces ({int(meta[s].label.sum()):,} earthquakes)")

arr, m = compact.load("train", COMPACT_DIR)
reg_eq, reg_nz = int(meta["reg_train"].label.sum()), int((meta["reg_train"].label == 0).sum())
n_nz = min(reg_eq + N_REPLAY_EQ - reg_nz, int((m.label == 0).sum()))   # noise needed for a 50 / 50 training set
rows = np.concatenate([rng.choice(np.flatnonzero(m.label.values == 1), N_REPLAY_EQ, replace=False),
                       rng.choice(np.flatnonzero(m.label.values == 0), n_nz, replace=False)])
Xr, rows = take(arr, rows)
X["train"] = np.concatenate([X["reg_train"], Xr])
meta["train"] = pd.concat([meta["reg_train"].assign(source="regional"), m.iloc[rows].assign(source="replay")], ignore_index=True)
del Xr
log(f"training set: {len(meta['train']):,} traces = regional {reg_eq + reg_nz:,} + replay {len(rows):,} "
    f"| earthquakes {int(meta['train'].label.sum()):,}, noise {int((meta['train'].label == 0).sum()):,}")

arr, m = compact.load("validation", COMPACT_DIR)
rows = np.concatenate([rng.choice(np.flatnonzero(m.label.values == l), N_VAL_ORIG, replace=False) for l in (0, 1)])
X["val_orig"], rows = take(arr, rows); meta["val_orig"] = m.iloc[rows].reset_index(drop=True)
arr, m = compact.load("test", COMPACT_DIR)
rows = np.arange(len(m)) if not SMOKE else rng.choice(len(m), min(4 * SMOKE, len(m)), replace=False)
X["test"], rows = take(arr, rows); meta["test"] = m.iloc[rows].reset_index(drop=True)
log(f"original validation sample {len(meta['val_orig']):,} | original test {len(meta['test']):,}")

def dataset(s, augment=False):
    mm = meta[s]
    return phase.PhaseDataset(X[s], mm.label, mm.p_arrival_sample, mm.s_arrival_sample,
                              augment=augment, taper=True, fill="noise", max_right_s=45)

BATCH = 128
workers = 2 if config.ON_KAGGLE else 0
pin = DEVICE.type == "cuda"
loader = lambda s, **k: DataLoader(dataset(s, **{kk: v for kk, v in k.items() if kk == "augment"}), batch_size=BATCH if k.get("augment") else 512,
                                   shuffle=bool(k.get("augment")), num_workers=workers, pin_memory=pin, drop_last=bool(k.get("augment")))
loaders = {"train": loader("train", augment=True), **{s: loader(s) for s in ["reg_val", "val_orig", "reg_test", "test"]}}
pd.DataFrame({s: {"traces": len(meta[s]), "earthquakes": int(meta[s].label.sum()), "noise": int((meta[s].label == 0).sum())}
              for s in ["train", "reg_val", "val_orig", "reg_test", "test"]}).T
""")

md("""
## 2. Model 3 v3 before fine-tuning (baseline)
Same sets, same code, same machine: the comparison after fine-tuning is fair.
""")

code("""
def load_v3():
    net = phase.CNNBiLSTMPhase().to(DEVICE)
    ck = torch.load(REG_DIR / f"{BASE}.pt", map_location=DEVICE, weights_only=True)
    net.load_state_dict(ck["state_dict"])
    return net

def scores(net, s):
    out = phase.run_epoch(net, loaders[s], DEVICE)
    d = ev.compute_metrics(out["label"], out["prob"])
    pm, sm = phase.pick_metrics(out["pick_p"], out["true_p"]), phase.pick_metrics(out["pick_s"], out["true_s"])
    return out, {"loss": out["loss"], "detection F1": d["f1"], "recall": d["recall"], "false alarms": d["FP"], "missed": d["FN"],
                 "P F1": pm["f1"], "P MAE (s)": pm["mae_s"], "S F1": sm["f1"], "S MAE (s)": sm["mae_s"]}

base = load_v3()
BEFORE, BEFORE_OUT = {}, {}
for s in ["reg_val", "val_orig", "reg_test", "test"]:
    BEFORE_OUT[s], BEFORE[s] = scores(base, s)
    log(f"v3 on {s:8s} | P F1 {BEFORE[s]['P F1']:.4f} | S F1 {BEFORE[s]['S F1']:.4f} | detection F1 {BEFORE[s]['detection F1']:.4f}")
del base
pd.DataFrame(BEFORE).T.round(4)
""")

md("""
## 3. Fine-tuning, epoch by epoch
Starts from the v3 weights. Learning rate 1e-4 (v3 was trained at 1e-3), halved after 1 epoch without improvement,
early stopping after 3. Best epoch = lowest mean of the regional and original validation losses: an epoch that gains in
the region but forgets elsewhere is not kept.
""")

code("""
model = load_v3()
N_PARAMS = deep.count_parameters(model)
EPOCHS = 2 if SMOKE else 12
PATIENCE = 3
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
best_path = config.MODELS_DIR / f"{MODEL}.pt"
history, waited, best_epoch = [], 0, 0
best_loss = (BEFORE["reg_val"]["loss"] + BEFORE["val_orig"]["loss"]) / 2      # must beat v3 itself
torch.save(model.state_dict(), best_path)

def show(history, note):
    h = pd.DataFrame(history)
    clear_output(wait=True)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    axes[0].plot(h.epoch, h.train_loss, "o-", label="train")
    axes[0].plot(h.epoch, h.reg_val_loss, "o-", label="regional validation"); axes[0].plot(h.epoch, h.val_orig_loss, "o-", label="original validation")
    axes[0].set(title="Loss (lower is better)", xlabel="Epoch"); axes[0].legend(fontsize=8)
    for ax, k, key, title in [(axes[1], "P_F1", "P F1", "P picking F1"), (axes[2], "S_F1", "S F1", "S picking F1"),
                              (axes[3], "det_F1", "detection F1", "Detection F1")]:
        ax.plot(h.epoch, h[f"reg_val_{k}"], "o-", color="tab:blue", label="regional validation")
        ax.plot(h.epoch, h[f"val_orig_{k}"], "o-", color="tab:orange", label="original validation")
        ax.axhline(BEFORE["reg_val"][key], color="tab:blue", ls=":", lw=1)
        ax.axhline(BEFORE["val_orig"][key], color="tab:orange", ls=":", lw=1)
        ax.set(title=f"{title} (dotted: v3 before)", xlabel="Epoch"); ax.legend(fontsize=8)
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
    tr = phase.run_epoch(model, loaders["train"], DEVICE, optimizer, scaler, progress)
    row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss": tr["loss"]}
    for s in ["reg_val", "val_orig"]:
        _, sc = scores(model, s)
        row.update({f"{s}_loss": sc["loss"], f"{s}_P_F1": sc["P F1"], f"{s}_S_F1": sc["S F1"], f"{s}_det_F1": sc["detection F1"]})
    row["seconds"] = round(time.time() - t, 1)
    sel = (row["reg_val_loss"] + row["val_orig_loss"]) / 2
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
    log(f"epoch {epoch:2d} | {row['seconds']:.0f} s | regional P F1 {row['reg_val_P_F1']:.4f} S F1 {row['reg_val_S_F1']:.4f} | "
        f"original P F1 {row['val_orig_P_F1']:.4f} S F1 {row['val_orig_S_F1']:.4f} {note}")
    if waited >= PATIENCE:
        log(f"Early stopping. Best epoch: {best_epoch}")
        break

pd.DataFrame(history).to_csv(config.METRICS_DIR / f"{MODEL}_training_history.csv", index=False)
if fig is not None:
    fig.savefig(config.FIGURES_DIR / f"{MODEL}_training_curves.png", dpi=150, bbox_inches="tight")
model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
log(f"Best model reloaded (epoch {best_epoch}; epoch 0 would mean that no epoch beat v3)")
""")

md("""
## 4. Test: Model 3 v3 vs the fine-tuned model
`reg_test`: Mediterranean earthquakes never seen. `test`: the official split_v3 test set (forgetting check).
""")

code("""
AFTER, AFTER_OUT = {}, {}
for s in ["reg_test", "test"]:
    AFTER_OUT[s], AFTER[s] = scores(model, s)
cols = ["detection F1", "recall", "false alarms", "missed", "P F1", "P MAE (s)", "S F1", "S MAE (s)"]
comp = pd.concat({f"{s} | v3": pd.Series(BEFORE[s])[cols] for s in ["reg_test", "test"]} |
                 {f"{s} | fine-tuned": pd.Series(AFTER[s])[cols] for s in ["reg_test", "test"]}, axis=1)
comp = comp[["reg_test | v3", "reg_test | fine-tuned", "test | v3", "test | fine-tuned"]].astype(float).round(4)
comp.to_csv(config.METRICS_DIR / f"{MODEL}_comparison.csv")
for s in ["reg_test", "test"]:
    log(f"{s:8s} | P F1 {BEFORE[s]['P F1']:.4f} -> {AFTER[s]['P F1']:.4f} | S F1 {BEFORE[s]['S F1']:.4f} -> {AFTER[s]['S F1']:.4f} | "
        f"detection F1 {BEFORE[s]['detection F1']:.4f} -> {AFTER[s]['detection F1']:.4f}")
comp
""")

md("""
## 5. Regional test: picking by distance, and residuals
""")

code("""
mt = meta["reg_test"]
bins = pd.cut(mt.source_distance_km, [-1, 50, 100, 150, 250, 1000], labels=["< 50", "50-100", "100-150", "150-250", ">= 250"])
rows = []
for name, out in [("v3", BEFORE_OUT["reg_test"]), ("fine-tuned", AFTER_OUT["reg_test"])]:
    for g in bins.cat.categories:
        k = (bins == g).values
        if k.sum() == 0:
            continue
        pm, sm = phase.pick_metrics(out["pick_p"][k], out["true_p"][k]), phase.pick_metrics(out["pick_s"][k], out["true_s"][k])
        rows.append({"model": name, "distance km": g, "earthquakes": int(mt.label.values[k].sum()), "P F1": pm["f1"], "S F1": sm["f1"],
                     "P MAE (s)": pm["mae_s"], "S MAE (s)": sm["mae_s"]})
by_dist = pd.DataFrame(rows).round(4)
by_dist.to_csv(config.METRICS_DIR / f"{MODEL}_reg_test_by_distance.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(19, 4.5))
for ax, k in zip(axes[:2], ["P F1", "S F1"]):
    p = by_dist.pivot(index="distance km", columns="model", values=k).reindex(bins.cat.categories).dropna()[["v3", "fine-tuned"]]
    p.plot.bar(ax=ax, color=["tab:gray", "tab:green"], rot=0)
    ax.set(title=f"Regional test: {k} by distance (pick within 0.5 s)", ylim=(0, 1.05), xlabel="distance (km)")
for name, out, c in [("v3", BEFORE_OUT["reg_test"], "tab:gray"), ("fine-tuned", AFTER_OUT["reg_test"], "tab:green")]:
    ok = (out["pick_s"] >= 0) & (out["true_s"] >= 0)
    axes[2].hist(np.clip((out["pick_s"][ok] - out["true_s"][ok]) / 100, -2, 2), bins=np.linspace(-2, 2, 81), histtype="step", lw=1.5, color=c, label=name)
axes[2].set(title="Regional test: S residuals (predicted - analyst, s)", xlabel="seconds, clipped to +/- 2"); axes[2].legend()
fig.tight_layout(); fig.savefig(config.FIGURES_DIR / f"{MODEL}_reg_test.png", dpi=150, bbox_inches="tight"); plt.show()
by_dist
""")

md("""
## 6. Saving the model and packing the results
The checkpoint has the same format as v3, so the app and the evaluation scripts can load it directly.
""")

code("""
torch.save({"model": MODEL, "base": BASE, "state_dict": model.state_dict(), "threshold": config.THRESHOLD, "bandpass_hz": config.BANDPASS_HZ,
            "taper_seconds": config.TAPER_SECONDS, "pick_threshold": phase.PICK_THRESHOLD, "sigma_s": phase.SIGMA_S,
            "best_epoch": best_epoch, "n_parameters": N_PARAMS, "learning_rate": 1e-4, "n_replay_earthquakes": N_REPLAY_EQ}, best_path)
info = {"model_file_mb": round(best_path.stat().st_size / 1e6, 2), "n_parameters": N_PARAMS, "device": str(DEVICE),
        "train_seconds_total": float(pd.DataFrame(history).seconds.sum()) if history else 0.0, "epochs_run": len(history),
        "best_epoch": best_epoch, "training_traces": len(meta["train"]), "smoke": SMOKE}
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
