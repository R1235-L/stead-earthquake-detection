"""Builds notebooks 05 (CNN 1D) and 06 (CNN + BiLSTM). Usage: python build_nb_deep.py <model> <out.ipynb>"""
import json, sys

MODEL = sys.argv[1]
INFO = {
    "cnn1d": ("05", "Model 2: 1D CNN", """A 1D convolutional neural network reads the **whole preprocessed waveform** (3 x 6000 values) and learns
its own features, instead of the 45 hand-crafted ones of the Random Forest. Five convolution blocks
(convolution, batch normalization, ReLU, max pooling) progressively shorten the signal (6000 to 23 steps)
while detecting more and more complex patterns; a global average pooling then summarizes the window
and a final layer outputs the probability of an earthquake. About 111,000 parameters."""),
    "cnn_bilstm": ("06", "Model 3: CNN + BiLSTM", """A convolutional encoder first shortens the preprocessed waveform into a sequence of 93 learned feature
vectors. A **bidirectional LSTM** then reads this sequence forward and backward, so each moment is interpreted
together with what came before and after it (for example a P arrival followed, seconds later, by an S arrival).
An attention layer learns which moments matter most, and a final layer outputs the probability of an
earthquake. About 87,000 parameters."""),
    "cnn_bilstm_v2": ("07", "Model 3 v2: CNN + BiLSTM with realistic time shifts", """Same architecture as Model 3 (convolutional encoder, bidirectional LSTM, attention pooling, about 87,000
parameters) and the same edge taper. One change in training, coming from the real-data test on KOERI stations.

**Lesson from the real-data test.** On real Cyprus recordings, Model 3 was the best when the P wave arrived early
in the window, but it detected only 17.5% of earthquakes when the P wave arrived 15 to 40 s into the window, and in
continuous monitoring it fired only about 21 s after the P arrival. Cause: its shift augmentation filled the start of
shifted traces with zeros, so it had only seen late P waves preceded by a flat line, never by real background noise.

**Change:** shifted training traces (half of them, shifts of 1 to 45 s) are now filled with **the trace's own
background noise** (its part before the P arrival, mirrored so that it joins smoothly), as on a real station; the
first second of the trace, tapered to zero in STEAD earthquakes, is dropped so that no flat segment remains. Noise
traces are shifted and filled the same way. Section 7 measures detection when the P wave is moved to 7, 20, 35 and
50 s into the window."""),
}[MODEL]
NUM, TITLE, DESC = INFO
# Model 3 carries the lessons learned on Models 1 and 2 (decided by Ram on 2026-10-15)
TAPER = MODEL in ("cnn_bilstm", "cnn_bilstm_v2")
FILL = "noise" if MODEL == "cnn_bilstm_v2" else "zeros"
MAX_RIGHT_S = 45 if MODEL == "cnn_bilstm_v2" else 30
TAPER_NOTE = """

**Lessons from Models 1 and 2 applied here.** A robustness check of the first two models showed that STEAD
earthquake traces mostly have their edges brought to zero (a taper applied when the dataset was built), much
more often than noise traces, and that both models partly learned "tapered edges = earthquake": when the same
taper was given to every trace, their false alarms jumped (CNN 3 to 345, Random Forest 64 to 201 on 8,000 test
traces). This model therefore applies **the same 3 s cosine taper to the edges of every trace**, in training and
in use, so that all traces share the same edges. Section 6 repeats the robustness check on this model.""" if TAPER else ""

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(f"""
# {NUM} · {TITLE}

**Task:** binary classification, earthquake (1) or noise (0), from a 60 s three-component waveform.
**Data:** cleaned balanced split `split_v3.csv` (428,886 traces, 80 / 10 / 10, grouped by earthquake), from the compact
dataset (notebook 04). Exactly the same data as the two other models.
**Preprocessing:** mean removed, band-pass 1-45 Hz, scaled to [-1, 1] (same function for every model).{TAPER_NOTE}

{DESC}

### How to run this notebook (interactive mode)
1. Open it on Kaggle with **Edit**. In **Session options**, set **Accelerator: GPU T4 x2** (or P100).
2. Check the two inputs: `stead-internship-code` and the output of `STEAD 04 Compact Dataset`.
3. In the start-switch cell, change `START = False` to `START = True`.
4. Run the cells **one by one** with Shift+Enter. During training, the charts update after every epoch.
5. Run the last cell to pack the results, then download the zip from the Output panel.

**Steps**
1. Data loading
2. Training epoch by epoch, with live train / validation curves and early stopping
3. Decision threshold (validation set)
4. Final evaluation on the test set, used once
5. Error analysis
{("6. Robustness check (trace edges)" + chr(10) + ("7. Late P check" + chr(10) + "8" if MODEL == "cnn_bilstm_v2" else "7")) if TAPER else "6"}. Saving the model and packing the results
""")

code(f"""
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

from src import config, compact, deep
from src.data import apply_taper
from src import evaluate as ev

MODEL = "{MODEL}"
TAPER = {TAPER}   # same edge taper on every trace (lesson from Models 1 and 2)
FILL, MAX_RIGHT_S = "{FILL}", {MAX_RIGHT_S}   # time-shift augmentation settings
SMOKE = int(os.environ.get("SMOKE", 0))   # > 0: quick local test
for d in (config.FIGURES_DIR, config.METRICS_DIR, config.MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({{"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3}})
torch.manual_seed(config.SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUN_START = time.time()

def log(msg):
    print(f"[{{time.strftime('%H:%M:%S')}} | +{{(time.time() - RUN_START) / 60:5.1f}} min] {{msg}}", flush=True)

gpu = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "none"
log(f"Ready | model {{MODEL}} | device {{DEVICE}} ({{gpu}}) | band-pass {{config.BANDPASS_HZ}} Hz | smoke test: {{SMOKE}}")
if config.ON_KAGGLE and DEVICE.type != "cuda":
    log("WARNING: no GPU. Set Session options > Accelerator > GPU, otherwise training will be very slow.")
""")

md("""
## Start switch

Kaggle runs a notebook automatically in the background when it is uploaded. Training is run by hand,
so this switch stops any automatic run here. **Change `START = False` to `START = True`, then run the cells one by one.**
""")

code("""
START = False   # <- set to True in the Kaggle editor to begin training
if config.ON_KAGGLE and not START:
    raise RuntimeError("Training is run by hand: set START = True in this cell, then run the cells one by one.")
log("Start switch on: go ahead, run the next cells one by one")
""")

md("""
## 1. Data loading

The three sets are copied from disk into memory once (about 15 GB as float16), so each epoch reads them
from RAM. During training, half of the traces are shifted in time at random (up to 30 s later or 3 s earlier):
in STEAD the P wave almost always arrives around 7 s, while on a real station it can arrive at any time.
Validation and test traces are never shifted.
""")

code("""
COMPACT_DIR = compact.find_compact_dir()
X, meta = {}, {}
for s in ["train", "validation", "test"]:
    arr, meta[s] = compact.load(s, COMPACT_DIR)
    n = min(SMOKE, len(arr)) if SMOKE else len(arr)
    t = time.time()
    X[s] = np.empty((n,) + arr.shape[1:], dtype=np.float16)
    for i in range(0, n, 20_000):
        X[s][i:i + 20_000] = arr[i:min(i + 20_000, n)]
        log(f"loading {s:10s} {min(i + 20_000, n):>7,}/{n:,}")
    meta[s] = meta[s].iloc[:n].reset_index(drop=True)
    log(f"{s} in memory: {X[s].nbytes / 1e9:.1f} GB in {time.time() - t:.0f} s")

BATCH = 256
workers = 2 if config.ON_KAGGLE else 0
loaders = {
    "train": DataLoader(deep.WaveformDataset(X["train"], meta["train"].label, augment=True, taper=TAPER,
                                            fill=FILL, p_samples=meta["train"].p_arrival_sample, max_right_s=MAX_RIGHT_S), batch_size=BATCH,
                        shuffle=True, num_workers=workers, pin_memory=DEVICE.type == "cuda", drop_last=True),
    "validation": DataLoader(deep.WaveformDataset(X["validation"], meta["validation"].label, taper=TAPER), batch_size=1024,
                             num_workers=workers, pin_memory=DEVICE.type == "cuda"),
    "test": DataLoader(deep.WaveformDataset(X["test"], meta["test"].label, taper=TAPER), batch_size=1024,
                       num_workers=workers, pin_memory=DEVICE.type == "cuda"),
}
pd.DataFrame({s: {"traces": len(meta[s]), "earthquakes": int(meta[s].label.sum()),
                  "batches per epoch": len(loaders[s])} for s in meta}).T
""")

md("""
## 2. Training, epoch by epoch

At every **epoch** the network sees all the training traces once and adjusts its weights after each batch
of 256 traces (optimizer AdamW, learning rate 0.001). After each epoch it is scored on the validation set.

- The **best model** (lowest validation loss) is kept.
- If the validation loss does not improve for 2 epochs, the learning rate is halved.
- **Early stopping:** if it does not improve for 4 epochs, training stops (the model has started to overfit).

How to read the charts: both losses should go down; if the training loss keeps falling while the validation
loss rises, the network is memorizing the training traces instead of learning (overfitting).
Note: train scores are measured during the epoch, with dropout and random shifts active, so they can be
slightly lower than validation scores.
""")

code("""
model = deep.MODELS[MODEL]().to(DEVICE)
N_PARAMS = deep.count_parameters(model)
log(f"{MODEL}: {N_PARAMS:,} trainable parameters")
print(model)
""")

code("""
EPOCHS = 2 if SMOKE else 30
PATIENCE = 4
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
best_path = config.MODELS_DIR / f"{MODEL}.pt"
history, best_loss, waited = [], float("inf"), 0

def show(history, note=""):
    h = pd.DataFrame(history)
    clear_output(wait=True)
    fig, axes = plt.subplots(1, 4, figsize=(19, 4))
    for ax, k, title in zip(axes, ["loss", "accuracy", "f1", "roc_auc"], ["Loss (lower is better)", "Accuracy", "F1-score", "ROC-AUC"]):
        ax.plot(h.epoch, h[f"train_{k}"], "o-", label="train")
        ax.plot(h.epoch, h[f"val_{k}"], "o-", label="validation")
        ax.set(xlabel="Epoch", title=title)
        ax.legend()
    fig.suptitle(f"{MODEL} training {note}")
    fig.tight_layout()
    plt.show()
    display(h[["epoch", "lr", "seconds", "train_loss", "val_loss", "train_accuracy", "val_accuracy", "val_f1", "val_roc_auc"]].round(4))
    return fig

for epoch in range(1, EPOCHS + 1):
    t = time.time()
    def progress(b, nb, epoch=epoch):
        if b % max(1, nb // 10) == 0 or b == nb:
            print(f"  epoch {epoch}: batch {b:,}/{nb:,} ({b / nb:4.0%}) | {time.time() - t:.0f} s", flush=True)
    tr_loss, tr_p, tr_y = deep.run_epoch(model, loaders["train"], DEVICE, optimizer, scaler, progress)
    va_loss, va_p, va_y = deep.run_epoch(model, loaders["validation"], DEVICE)
    tr, va = ev.compute_metrics(tr_y, tr_p), ev.compute_metrics(va_y, va_p)
    scheduler.step(va_loss)
    history.append({"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - t, 1),
                    "train_loss": tr_loss, "val_loss": va_loss,
                    **{f"train_{k}": tr[k] for k in ["accuracy", "f1", "roc_auc"]},
                    **{f"val_{k}": va[k] for k in ["accuracy", "f1", "roc_auc", "recall", "precision"]}})
    if va_loss < best_loss:
        best_loss, waited, best_epoch = va_loss, 0, epoch
        torch.save(model.state_dict(), best_path)
        note = f"(epoch {epoch}: new best model saved)"
    else:
        waited += 1
        note = f"(epoch {epoch}: no improvement for {waited} epoch(s))"
    fig = show(history, note)
    log(f"epoch {epoch:2d} | {history[-1]['seconds']:.0f} s | train loss {tr_loss:.4f} acc {tr['accuracy']:.4f} | "
        f"val loss {va_loss:.4f} acc {va['accuracy']:.4f} F1 {va['f1']:.4f} AUC {va['roc_auc']:.4f} {note}")
    if waited >= PATIENCE:
        log(f"Early stopping: validation loss has not improved for {PATIENCE} epochs. Best epoch: {best_epoch}")
        break

pd.DataFrame(history).to_csv(config.METRICS_DIR / f"{MODEL}_training_history.csv", index=False)
fig.savefig(config.FIGURES_DIR / f"{MODEL}_training_curves.png", dpi=150, bbox_inches="tight")
model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
log(f"Best model (epoch {best_epoch}, validation loss {best_loss:.4f}) reloaded")
""")

md("""
## 3. Decision threshold (validation set)

The network gives a probability; the threshold turns it into a decision and a remark.
""")

code("""
_, p_val, y_val = deep.run_epoch(model, loaders["validation"], DEVICE)
fig, best_threshold = ev.plot_threshold(MODEL, y_val, p_val)
plt.show()
log(f"Threshold giving the best validation F1: {best_threshold:.2f} (threshold used: {config.THRESHOLD})")
""")

md("""
## 4. Final evaluation on the test set

The test set is used **once**, with the best epoch and the threshold chosen above.
""")

code("""
_, p_test, y_test = deep.run_epoch(model, loaders["test"], DEVICE)
_, p_tr, y_tr = deep.run_epoch(model, DataLoader(deep.WaveformDataset(X["train"], meta["train"].label, taper=TAPER),
                                                 batch_size=1024, num_workers=workers), DEVICE)
results = {"train": ev.compute_metrics(y_tr, p_tr), "validation": ev.compute_metrics(y_val, p_val),
           "test": ev.compute_metrics(y_test, p_test)}
table = ev.save_metrics(MODEL, results, extra={
    "best_epoch": best_epoch, "epochs_run": len(history), "n_parameters": N_PARAMS,
    "bandpass_hz": config.BANDPASS_HZ, "best_validation_threshold": best_threshold, "smoke": SMOKE})
for s in ["train", "validation", "test"]:
    m = results[s]
    log(f"{s:10s} acc {m['accuracy']:.4f} | precision {m['precision']:.4f} | recall {m['recall']:.4f} | "
        f"F1 {m['f1']:.4f} | AUC {m['roc_auc']:.4f} | TP {m['TP']} TN {m['TN']} FP {m['FP']} FN {m['FN']}")
table.loc[["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "log_loss",
           "TP", "TN", "FP", "FN", "n"]].round(4)
""")

code("""
ev.plot_confusion_matrix(MODEL, results["test"]); plt.show()
ev.plot_roc_pr(MODEL, y_test, p_test); plt.show()
ev.plot_probability_hist(MODEL, y_test, p_test); plt.show()
""")

md("""
## 5. Error analysis

Which earthquakes does the network miss? Magnitude and distance were never given to the model.
""")

code("""
fig, mag, dist = ev.error_analysis(MODEL, meta["test"], p_test)
plt.show()
display(mag.round(4)); display(dist.round(4))
""")


if TAPER:
    md("""
## 6. Robustness check: are the trace edges used as a shortcut?

The same 8,000 test traces used to check Models 1 and 2 (4,000 earthquakes, 4,000 noise) are scored three
times: as they are, with an extra 3 s cosine taper on every trace, and with the first and last second set to
zero on every trace. A model that looks at the earthquake itself keeps the same results in the three cases.

Reference, Models 1 and 2 on the same traces (missed earthquakes / false alarms):

| Test | Model 2 CNN | Model 1 Random Forest |
|---|---|---|
| Original traces | 6 / 3 | 60 / 64 |
| Same 3 s taper on all traces | 7 / **345** | 57 / **201** |
| First and last 1 s set to zero | **62** / 9 | 64 / **136** |
""")
    code("""
from scipy.signal.windows import tukey
mt = meta["test"]
idx = np.sort(pd.concat([mt[mt.label == l].sample(4000, random_state=3) for l in (0, 1)]).index.values)
Xs = np.asarray(X["test"][idx], dtype=np.float32)
ys = mt.label.values[idx]
extra = tukey(config.N_SAMPLES, 0.1)[:, None].astype(np.float32)
zero = Xs.copy(); zero[:, :100] = 0; zero[:, -100:] = 0
rows = []
for name, V in {"original traces": Xs, "same 3 s taper on all traces": Xs * extra, "first and last 1 s set to zero": zero}.items():
    _, p, yy = deep.run_epoch(model, DataLoader(deep.WaveformDataset(V, ys, taper=TAPER), batch_size=1024), DEVICE)
    m = ev.compute_metrics(yy, p)
    rows.append({"test": name, "missed earthquakes": m["FN"], "false alarms": m["FP"], "f1": round(m["f1"], 4)})
    log(f"{name:32s} | missed {m['FN']:4d} | false alarms {m['FP']:4d} | F1 {m['f1']:.4f}")
robust = pd.DataFrame(rows)
robust.to_csv(config.METRICS_DIR / f"{MODEL}_edge_robustness.csv", index=False)
robust
""")


if MODEL == "cnn_bilstm_v2":
    md("""
## 7. Late P check: detection when the P wave arrives later in the window

The same 4,000 test earthquakes are scored with their P wave moved to 7, 20, 35 and 50 s into the window, the gap
filled with each trace's own background noise (as on a real station). The 4,000 test noise traces get the same
treatment. Model 3 (first version) detected only 17.5% of real earthquakes with P at 15-40 s.
""")
    code("""
def move_p(x, p, target_s):
    # Same construction as the training shift: drop the tapered first second, prepend own background noise
    k = int(target_s * config.SAMPLING_RATE) - (int(p) - 100) if np.isfinite(p) else int(target_s * config.SAMPLING_RATE)
    if k <= 100:   # P already at (or just after) the target position: nothing to move
        return x
    ds = deep.WaveformDataset(x[None], [0], p_samples=[p])
    out = np.empty_like(x)
    out[:k] = ds._background(x, 0, k)
    out[k:] = x[100:100 + len(x) - k]
    return out

rows = []
for target in [7, 20, 35, 50]:
    V = np.stack([move_p(Xs[j], mt.p_arrival_sample.values[idx][j], target) for j in range(len(Xs))])
    _, p, yy = deep.run_epoch(model, DataLoader(deep.WaveformDataset(V, ys, taper=TAPER), batch_size=1024), DEVICE)
    m = ev.compute_metrics(yy, p)
    rows.append({"P position (s)": target, "recall": round(m["recall"], 4), "missed": m["FN"], "false alarms": m["FP"]})
    log(f"P at {target:2d} s | recall {m['recall']:.4f} | missed {m['FN']:4d} | false alarms {m['FP']:4d}")
late = pd.DataFrame(rows)
late.to_csv(config.METRICS_DIR / f"{MODEL}_late_p_check.csv", index=False)
late
""")

md(f"""
## {(8 if MODEL == "cnn_bilstm_v2" else 7) if TAPER else 6}. Saving the model and packing the results

The weights of the best epoch are saved with the settings needed to use them. The last cell packs
everything into one zip: download it from the **Output** panel (right side, `/kaggle/working`).
""")

code("""
torch.save({"model": MODEL, "state_dict": model.state_dict(), "threshold": config.THRESHOLD,
            "bandpass_hz": config.BANDPASS_HZ, "taper_seconds": config.TAPER_SECONDS if TAPER else 0, "shift_fill": FILL, "max_shift_s": MAX_RIGHT_S, "best_epoch": best_epoch, "n_parameters": N_PARAMS}, best_path)
sample = np.asarray(X["test"][:1000], dtype=np.float32)
if TAPER:
    sample = np.stack([apply_taper(x) for x in sample])
deep.predict_proba(model, sample[:8])
t = time.time(); deep.predict_proba(model, sample); ms_gpu = (time.time() - t) / len(sample) * 1000
info = {"model_file_mb": round(best_path.stat().st_size / 1e6, 2), "n_parameters": N_PARAMS,
        "inference_ms_per_trace": round(ms_gpu, 4), "device": str(DEVICE),
        "train_seconds_total": float(pd.DataFrame(history).seconds.sum()), "epochs_run": len(history), "best_epoch": best_epoch}
json.dump(info, open(config.METRICS_DIR / f"{MODEL}_cost.json", "w"), indent=2)
log(f"Model saved: {info['model_file_mb']} MB | {ms_gpu:.3f} ms per trace on {DEVICE}")
info
""")

code("""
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
log(f"Packed {zip_path} ({Path(zip_path).stat().st_size / 1e6:.1f} MB): download it from the Output panel")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", MODEL, len(cells))
