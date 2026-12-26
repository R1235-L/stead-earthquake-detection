"""Builds notebook 08: Model 3 v3, detection plus P and S picking. Usage: python build_nb_phase.py <out.ipynb>"""
import json, sys

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# 08 · Model 3 v3: detection plus P and S picking

**Task:** for a 60 s three-component window, (1) is there an earthquake (probability + remark), and (2) at which
instant do the P and S waves arrive (a probability curve for each, for every 0.01 s).
**Data:** cleaned balanced split `split_v3.csv` (428,886 traces, 80 / 10 / 10, grouped by earthquake), compact dataset.
**Preprocessing:** mean removed, band-pass 1-45 Hz, scaled to [-1, 1], edge taper (same as Model 3 v2).

**Model.** Same base as Model 3 v2 (convolutional encoder, bidirectional LSTM, attention-pooled detection output),
plus a decoder that goes back from 93 steps to the 6,000 samples of the window, reusing the fine detail of the first
layers (U-Net skip connections, as in PhaseNet). For every sample it gives the probability of P, S or nothing.
About 209,000 parameters. Training keeps everything learned so far: edge taper, noise-filled time shifts up to 45 s
(the P and S labels move with the signal).

**Labels.** Each analyst pick becomes a Gaussian bell of 0.2 s centred on it.
**Picking rule.** A phase is picked at the highest peak of its curve if it exceeds 0.3; a pick is correct within 0.5 s.

### How to run (interactive mode)
1. Open with **Edit**; **Session options: Accelerator GPU T4 x2** (or P100).
2. Inputs: `stead-internship-code` and the output of `STEAD 04 Compact Dataset`.
3. In the start-switch cell, set `START = True`, then run the cells one by one.
4. The last cell packs the results: download the zip from the Output panel.

**Steps:** 1 data · 2 training epoch by epoch (live charts: losses, detection F1, P and S picking F1) ·
3 threshold · 4 test: detection and picking · 5 examples · 6 edge robustness · 7 late P check · 8 save and pack.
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

MODEL = "cnn_bilstm_phase"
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
log(f"Ready | model {MODEL} | device {DEVICE} ({gpu}) | smoke test: {SMOKE}")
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
## 1. Data loading
The three sets are copied into memory once. Each trace comes with its analyst P and S picks (sample index), which
become the phase labels.
""")

code("""
COMPACT_DIR = compact.find_compact_dir()
X, meta = {}, {}
for s in ["train", "validation", "test"]:
    arr, meta[s] = compact.load(s, COMPACT_DIR)
    n = min(SMOKE, len(arr)) if SMOKE else len(arr)
    X[s] = np.empty((n,) + arr.shape[1:], dtype=np.float16)
    for i in range(0, n, 20_000):
        X[s][i:i + 20_000] = arr[i:min(i + 20_000, n)]
        log(f"loading {s:10s} {min(i + 20_000, n):>7,}/{n:,}")
    meta[s] = meta[s].iloc[:n].reset_index(drop=True)

def dataset(s, augment=False):
    m = meta[s]
    return phase.PhaseDataset(X[s], m.label, m.p_arrival_sample, m.s_arrival_sample,
                              augment=augment, taper=True, fill="noise", max_right_s=45)

BATCH = 128
workers = 2 if config.ON_KAGGLE else 0
pin = DEVICE.type == "cuda"
loaders = {"train": DataLoader(dataset("train", augment=True), batch_size=BATCH, shuffle=True, num_workers=workers, pin_memory=pin, drop_last=True),
           "validation": DataLoader(dataset("validation"), batch_size=512, num_workers=workers, pin_memory=pin),
           "test": DataLoader(dataset("test"), batch_size=512, num_workers=workers, pin_memory=pin)}
pd.DataFrame({s: {"traces": len(meta[s]), "earthquakes": int(meta[s].label.sum()), "batches": len(loaders[s])} for s in meta}).T
""")

md("""
## 2. Training, epoch by epoch
Loss = detection binary cross-entropy + phase cross-entropy (P / S / nothing for every sample).
After each epoch, on the validation set: detection F1, and P and S picking F1 (correct within 0.5 s).
Best epoch = lowest validation loss; learning rate halved after 2 epochs without improvement; early stopping after 4.
""")

code("""
model = phase.CNNBiLSTMPhase().to(DEVICE)
N_PARAMS = deep.count_parameters(model)
log(f"{MODEL}: {N_PARAMS:,} trainable parameters")

EPOCHS = 2 if SMOKE else 30
PATIENCE = 4
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
best_path = config.MODELS_DIR / f"{MODEL}.pt"
history, best_loss, waited, best_epoch = [], float("inf"), 0, 0

def show(history, note):
    h = pd.DataFrame(history)
    clear_output(wait=True)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    axes[0].plot(h.epoch, h.train_loss, "o-", label="train"); axes[0].plot(h.epoch, h.val_loss, "o-", label="validation")
    axes[0].set(title="Total loss (lower is better)", xlabel="Epoch"); axes[0].legend()
    axes[1].plot(h.epoch, h.val_det_f1, "o-", color="tab:purple"); axes[1].set(title="Detection F1 (validation)", xlabel="Epoch")
    axes[2].plot(h.epoch, h.val_p_f1, "o-", color="tab:red"); axes[2].set(title="P picking F1 (validation, 0.5 s)", xlabel="Epoch")
    axes[3].plot(h.epoch, h.val_s_f1, "o-", color="tab:blue"); axes[3].set(title="S picking F1 (validation, 0.5 s)", xlabel="Epoch")
    fig.suptitle(f"{MODEL} training {note}")
    fig.tight_layout(); plt.show()
    display(h[["epoch", "lr", "seconds", "train_loss", "val_loss", "val_det_f1", "val_p_f1", "val_s_f1", "val_p_mae_s", "val_s_mae_s"]].round(4))
    return fig

for epoch in range(1, EPOCHS + 1):
    t = time.time()
    def progress(b, nb, epoch=epoch):
        if b % max(1, nb // 10) == 0 or b == nb:
            print(f"  epoch {epoch}: batch {b:,}/{nb:,} ({b / nb:4.0%}) | {time.time() - t:.0f} s", flush=True)
    tr = phase.run_epoch(model, loaders["train"], DEVICE, optimizer, scaler, progress)
    va = phase.run_epoch(model, loaders["validation"], DEVICE)
    det = ev.compute_metrics(va["label"], va["prob"])
    pm, sm = phase.pick_metrics(va["pick_p"], va["true_p"]), phase.pick_metrics(va["pick_s"], va["true_s"])
    scheduler.step(va["loss"])
    history.append({"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - t, 1),
                    "train_loss": tr["loss"], "val_loss": va["loss"], "val_det_loss": va["det_loss"], "val_phase_loss": va["phase_loss"],
                    "val_det_f1": det["f1"], "val_det_recall": det["recall"], "val_p_f1": pm["f1"], "val_s_f1": sm["f1"],
                    "val_p_mae_s": pm["mae_s"], "val_s_mae_s": sm["mae_s"]})
    if va["loss"] < best_loss:
        best_loss, waited, best_epoch = va["loss"], 0, epoch
        torch.save(model.state_dict(), best_path)
        note = f"(epoch {epoch}: new best model saved)"
    else:
        waited += 1
        note = f"(epoch {epoch}: no improvement for {waited} epoch(s))"
    fig = show(history, note)
    log(f"epoch {epoch:2d} | {history[-1]['seconds']:.0f} s | train loss {tr['loss']:.4f} | val loss {va['loss']:.4f} | "
        f"det F1 {det['f1']:.4f} | P F1 {pm['f1']:.4f} (MAE {pm['mae_s']:.3f} s) | S F1 {sm['f1']:.4f} (MAE {sm['mae_s']:.3f} s) {note}")
    if waited >= PATIENCE:
        log(f"Early stopping: validation loss has not improved for {PATIENCE} epochs. Best epoch: {best_epoch}")
        break

pd.DataFrame(history).to_csv(config.METRICS_DIR / f"{MODEL}_training_history.csv", index=False)
fig.savefig(config.FIGURES_DIR / f"{MODEL}_training_curves.png", dpi=150, bbox_inches="tight")
model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
log(f"Best model (epoch {best_epoch}, validation loss {best_loss:.4f}) reloaded")
""")

md("""
## 3. Detection threshold (validation set)
""")

code("""
VA = phase.run_epoch(model, loaders["validation"], DEVICE)
fig, best_threshold = ev.plot_threshold(MODEL, VA["label"], VA["prob"])
plt.show()
log(f"Threshold giving the best validation F1: {best_threshold:.2f} (threshold used: {config.THRESHOLD})")
""")

md("""
## 4. Final evaluation on the test set: detection and picking
Picking metrics: precision, recall and F1 with a 0.5 s tolerance, and the residuals (predicted minus analyst pick,
in seconds) of the correct picks: mean (bias), standard deviation and mean absolute error.
""")

code("""
TE = phase.run_epoch(model, loaders["test"], DEVICE)
results = {"validation": ev.compute_metrics(VA["label"], VA["prob"]), "test": ev.compute_metrics(TE["label"], TE["prob"])}
picking = pd.DataFrame({
    "P (validation)": phase.pick_metrics(VA["pick_p"], VA["true_p"]), "S (validation)": phase.pick_metrics(VA["pick_s"], VA["true_s"]),
    "P (test)": phase.pick_metrics(TE["pick_p"], TE["true_p"]), "S (test)": phase.pick_metrics(TE["pick_s"], TE["true_s"])})
picking.to_csv(config.METRICS_DIR / f"{MODEL}_picking_metrics.csv")
table = ev.save_metrics(MODEL, results, extra={
    "best_epoch": best_epoch, "epochs_run": len(history), "n_parameters": N_PARAMS, "bandpass_hz": config.BANDPASS_HZ,
    "taper_seconds": config.TAPER_SECONDS, "best_validation_threshold": best_threshold, "smoke": SMOKE,
    "picking": {k: {kk: (float(vv) if vv == vv else None) for kk, vv in v.items()} for k, v in picking.to_dict().items()}})
m = results["test"]
log(f"test detection | acc {m['accuracy']:.4f} | precision {m['precision']:.4f} | recall {m['recall']:.4f} | F1 {m['f1']:.4f} | "
    f"AUC {m['roc_auc']:.4f} | TP {m['TP']} TN {m['TN']} FP {m['FP']} FN {m['FN']}")
for c in ["P (test)", "S (test)"]:
    r = picking[c]
    log(f"{c:9s} picking | precision {r['precision']:.4f} | recall {r['recall']:.4f} | F1 {r['f1']:.4f} | "
        f"mean {r['mean_residual_s']:+.3f} s | std {r['std_residual_s']:.3f} s | MAE {r['mae_s']:.3f} s")
display(table.loc[["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "TP", "TN", "FP", "FN"]].round(4))
picking.round(4)
""")

code("""
ev.plot_confusion_matrix(MODEL, results["test"]); plt.show()
ev.plot_roc_pr(MODEL, TE["label"], TE["prob"]); plt.show()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, ph_, c in [(axes[0], "p", "tab:red"), (axes[1], "s", "tab:blue")]:
    pred, true = TE[f"pick_{ph_}"], TE[f"true_{ph_}"]
    ok = (pred >= 0) & (true >= 0)
    res = (pred[ok] - true[ok]) / config.SAMPLING_RATE
    ax.hist(np.clip(res, -1, 1), bins=np.linspace(-1, 1, 81), color=c)
    ax.axvline(-phase.TOLERANCE_S, color="k", ls="--", lw=1); ax.axvline(phase.TOLERANCE_S, color="k", ls="--", lw=1)
    ax.set(title=f"{ph_.upper()} pick residuals (test set), dashed = +/- 0.5 s", xlabel="predicted - analyst pick (s), clipped to +/- 1 s", ylabel="traces")
fig.tight_layout(); fig.savefig(config.FIGURES_DIR / f"{MODEL}_pick_residuals.png", dpi=150, bbox_inches="tight"); plt.show()
""")

md("""
## 5. Examples: the P and S probability curves under the signal
""")

code("""
mt = meta["test"]
ex_idx = list(mt[mt.label == 1].sample(3, random_state=1).index) + list(mt[mt.label == 0].sample(1, random_state=1).index)
xb = np.stack([phase.apply_taper(np.asarray(X["test"][i], np.float32)) for i in ex_idx])
pd_, curves = phase.predict(model, xb)
t = np.arange(config.N_SAMPLES) / config.SAMPLING_RATE
fig, axes = plt.subplots(len(ex_idx), 1, figsize=(14, 3.1 * len(ex_idx)), sharex=True)
for ax, i, x, c, p in zip(axes, ex_idx, xb, curves, pd_):
    r = mt.loc[i]
    ax.plot(t, x[:, 2] / np.abs(x[:, 2]).max(), color="0.6", lw=0.5, label="signal (Z)")
    ax.plot(t, c[0], color="tab:red", lw=1.6, label="P probability"); ax.plot(t, c[1], color="tab:blue", lw=1.6, label="S probability")
    if r.label == 1:
        ax.axvline(r.p_arrival_sample / 100, color="tab:red", ls=":", lw=1.2); ax.axvline(r.s_arrival_sample / 100, color="tab:blue", ls=":", lw=1.2)
    ax.set_title(f"{r.trace_name}: {'earthquake M%.1f, %.0f km' % (r.source_magnitude, r.source_distance_km) if r.label == 1 else 'noise'} | detection probability {p:.3f} (dotted = analyst picks)", fontsize=9, loc="left")
    ax.set_ylim(-1.05, 1.05)
axes[0].legend(fontsize=8, loc="upper right"); axes[-1].set_xlabel("Time (s)")
fig.tight_layout(); fig.savefig(config.FIGURES_DIR / f"{MODEL}_examples.png", dpi=150, bbox_inches="tight"); plt.show()
""")

md("""
## 6. Edge robustness check (detection), same 8,000 test traces as the other models
""")

code("""
from scipy.signal.windows import tukey
idx = np.sort(pd.concat([mt[mt.label == l].sample(4000, random_state=3) for l in (0, 1)]).index.values) if not SMOKE else np.arange(len(mt))
Xs = np.asarray(X["test"][idx], dtype=np.float32)
extra = tukey(config.N_SAMPLES, 0.1)[:, None].astype(np.float32)
zero = Xs.copy(); zero[:, :100] = 0; zero[:, -100:] = 0
rows = []
for name, V in {"original traces": Xs, "same 3 s taper on all traces": Xs * extra, "first and last 1 s set to zero": zero}.items():
    out = phase.run_epoch(model, DataLoader(phase.PhaseDataset(V, mt.label.values[idx], mt.p_arrival_sample.values[idx],
                                                               mt.s_arrival_sample.values[idx], taper=True), batch_size=512), DEVICE)
    m = ev.compute_metrics(out["label"], out["prob"])
    rows.append({"test": name, "missed earthquakes": m["FN"], "false alarms": m["FP"], "f1": round(m["f1"], 4)})
    log(f"{name:32s} | missed {m['FN']:4d} | false alarms {m['FP']:4d} | F1 {m['f1']:.4f}")
robust = pd.DataFrame(rows); robust.to_csv(config.METRICS_DIR / f"{MODEL}_edge_robustness.csv", index=False); robust
""")

md("""
## 7. Late P check: detection and picking when the P wave arrives later in the window
""")

code("""
def move(x, p, target_s):
    k = int(target_s * config.SAMPLING_RATE) - (int(p) - 100) if np.isfinite(p) else int(target_s * config.SAMPLING_RATE)
    if k <= 100:
        return x, 0
    ds = deep.WaveformDataset(x[None], [0], p_samples=[p])
    out = np.empty_like(x); out[:k] = ds._background(x, 0, k); out[k:] = x[100:100 + len(x) - k]
    return out, k - 100

rows = []
P0, S0 = mt.p_arrival_sample.values[idx], mt.s_arrival_sample.values[idx]
for target in [7, 20, 35, 50]:
    moved = [move(Xs[j], P0[j], target) for j in range(len(Xs))]
    V = np.stack([m_[0] for m_ in moved]); sh = np.array([m_[1] for m_ in moved])
    out = phase.run_epoch(model, DataLoader(phase.PhaseDataset(V, mt.label.values[idx], P0 + sh, S0 + sh, taper=True), batch_size=512), DEVICE)
    m = ev.compute_metrics(out["label"], out["prob"]); pm = phase.pick_metrics(out["pick_p"], out["true_p"]); sm = phase.pick_metrics(out["pick_s"], out["true_s"])
    rows.append({"P position (s)": target, "detection recall": round(m["recall"], 4), "false alarms": m["FP"],
                 "P pick F1": round(pm["f1"], 4), "P MAE (s)": round(pm["mae_s"], 3), "S pick F1": round(sm["f1"], 4), "S MAE (s)": round(sm["mae_s"], 3)})
    log(f"P at {target:2d} s | detection recall {m['recall']:.4f} | P F1 {pm['f1']:.4f} | S F1 {sm['f1']:.4f}")
late = pd.DataFrame(rows); late.to_csv(config.METRICS_DIR / f"{MODEL}_late_p_check.csv", index=False); late
""")

md("""
## 8. Saving the model and packing the results
""")

code("""
torch.save({"model": MODEL, "state_dict": model.state_dict(), "threshold": config.THRESHOLD, "bandpass_hz": config.BANDPASS_HZ,
            "taper_seconds": config.TAPER_SECONDS, "pick_threshold": phase.PICK_THRESHOLD, "sigma_s": phase.SIGMA_S,
            "best_epoch": best_epoch, "n_parameters": N_PARAMS}, best_path)
sample = np.stack([phase.apply_taper(np.asarray(x, np.float32)) for x in X["test"][:512]])
phase.predict(model, sample[:8]); t = time.time(); phase.predict(model, sample); ms = (time.time() - t) / len(sample) * 1000
info = {"model_file_mb": round(best_path.stat().st_size / 1e6, 2), "n_parameters": N_PARAMS, "inference_ms_per_trace": round(ms, 4),
        "device": str(DEVICE), "train_seconds_total": float(pd.DataFrame(history).seconds.sum()), "epochs_run": len(history), "best_epoch": best_epoch}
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
log(f"Model saved ({info['model_file_mb']} MB, {ms:.3f} ms per trace). Packed {zip_path}: download it from the Output panel")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", len(cells))
