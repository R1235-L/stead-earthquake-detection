"""Model loading, prediction and figures for the Flask interface.

The interface uses one model only: Model 3 v3 (CNN + BiLSTM with edge taper and noise-filled time
shifts, plus P and S picking), adopted on 2026-10-15: same detection quality as v2 on STEAD, better recall
on real KOERI data, and P / S arrival times, which the event list and the future location need.
Continuous recordings go through the detection engine (src/monitor.py), which turns the sliding windows
into a list of events.
Every prediction goes through exactly the same preprocessing as in training (src/data.py): mean removed,
band-pass 1-45 Hz, scaled to [-1, 1], then the edge taper.

Every result is shown twice: a static image (matplotlib) and an interactive chart (Plotly) with the
measured signal on top and the model's response over time below.
"""
import base64
import io
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src import config, monitor, phase  # noqa: E402
from src.data import load_metadata, load_split, preprocess  # noqa: E402
from src.predict import remark_for  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(4)

# Model used by the app (Ram, 2026-10-18): Model 3 v3 fine-tuned on STEAD Mediterranean earthquakes (notebook 09).
# On the real KOERI windows: recall 0.847 / 0.803 vs 0.820 / 0.760 for v3, same false alarms; on the 29 recorded hours:
# S timed for 18 of 18 main earthquakes, no detection in the quiet hours (src/regional_real_eval.py).
# To go back to v3: MODEL_FILE = monitor.MODEL_FILE and MODEL_NAME = monitor.MODEL_NAME.
MODEL_FILE = "cnn_bilstm_phase_regional.pt"
MODEL_NAME = "Model 3 v3 regional (Mediterranean fine-tuning)"
STEP_S = 1            # window step (s), laboratory setting (was 5 s for records of 3 minutes or more)
PICK_THRESHOLD = 0.15  # P and S peak height kept inside the vote (the model's default is 0.3)
FS = config.SAMPLING_RATE
N = config.N_SAMPLES


class Model:
    """The selected model, loaded once, with the preprocessing settings saved alongside its weights."""

    def __init__(self):
        self.detector = monitor.Detector(MODEL_FILE)
        # Laboratory setting (Ram, 2026-10-17): P and S peaks from 0.15 inside the vote (with a 1 s window step in
        # app.py). On the 29 real KOERI hours: S timed for 17 of 18 main earthquakes instead of 14, no extra false
        # alarm in quiet hours; about 5 times slower (src/vote_eval.py, Notion log)
        self.detector.pick_threshold = PICK_THRESHOLD
        self.net = self.detector.net
        self.taper = self.detector.taper
        self.threshold = self.detector.threshold

    def predict(self, raw_windows):
        """raw_windows: (n, 6000, 3) raw counts, components E N Z. Returns n probabilities of earthquake."""
        x = np.stack([preprocess(w, taper=self.taper) for w in np.asarray(raw_windows, dtype=np.float32)])
        return np.concatenate([phase.predict(self.net, x[i:i + 256])[0] for i in range(0, len(x), 256)])

    def result(self, p):
        """Probability, prediction and remark for one window."""
        p = float(p)
        return {"probability": p, "prediction": "Earthquake" if p >= self.threshold else "Noise", "remark": remark_for(p)}


def sliding(A, t0, model, step_s=STEP_S):
    """Slide a 60 s window every step_s seconds over a record A (n, 3). x = window end, in seconds."""
    starts = np.arange(0, len(A) - N + 1, int(step_s * FS))
    ok = [i for i in starts if not np.isnan(A[i:i + N]).any()]
    if not ok:
        return pd.DataFrame()
    df = pd.DataFrame({"offset_s": np.array(ok) / FS, "probability": model.predict(np.stack([A[i:i + N] for i in ok]))})
    df["end_s"] = df.offset_s + N / FS
    if t0 is not None:
        df["window_start"] = [str(t0 + o) for o in df.offset_s]
    return df


def triggers(df, threshold):
    """Runs of consecutive windows at or above the threshold."""
    if df.empty:
        return []
    on = (df.probability.values >= threshold).astype(int)
    edges = np.flatnonzero(np.diff(np.r_[0, on, 0]))
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        pmax = float(df.probability.values[a:b].max())
        out.append({"start": df.window_start.values[a][:19].replace("T", " "),
                    "duration_s": float(df.offset_s.values[b - 1] + 60 - df.offset_s.values[a]),
                    "p_max": pmax, "remark": remark_for(pmax)})
    return out


_SOS_DISPLAY = None


def display_z(z):
    """Vertical component band-passed 1-45 Hz for display (gaps kept as NaN), in counts."""
    global _SOS_DISPLAY
    from scipy.signal import butter, sosfiltfilt
    if _SOS_DISPLAY is None:
        _SOS_DISPLAY = butter(config.FILTER_ORDER, config.BANDPASS_HZ, btype="bandpass", fs=FS, output="sos")
    z = np.asarray(z, dtype=np.float64)
    gap = np.isnan(z)
    zz = np.where(gap, 0.0, z - np.nanmean(z))
    out = sosfiltfilt(_SOS_DISPLAY, zz)
    out[gap] = np.nan
    return out


def with_background(raw, p_sample=None):
    """60 s of the trace's own background noise (mirrored, as in training) followed by the trace.

    Used for STEAD traces, which are only 60 s long, so the model can be slid onto the trace and its
    response seen rising when the earthquake enters the window. Returns (record, seconds added before).
    """
    end = int(p_sample) - 50 if p_sample is not None and np.isfinite(p_sample) else 900
    seg = raw[100:max(end, 300)].astype(np.float32)
    cycle = np.concatenate([seg, seg[::-1]])
    bg = np.tile(cycle, (N // len(cycle) + 2, 1))
    bg = bg[len(bg) - N:]                     # ends on seg[0] = raw[100]: joins the trace smoothly
    rec = np.concatenate([bg, raw[100:].astype(np.float32)])
    return rec, N / FS   # the original trace starts (at its second 1) at 60 s in the record


# ---------------------------------------------------------------- static images (matplotlib)

def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def png_window(raw, title, p_s=None, s_s=None, p_label="P arrival", taper=True):
    """Static image: the three components of the 60 s window, exactly as the model receives them."""
    x = preprocess(raw, taper=taper)
    t = np.arange(len(x)) / FS
    fig, axes = plt.subplots(3, 1, figsize=(13, 5.6), sharex=True)
    for i, comp in enumerate(config.COMPONENTS):
        axes[i].plot(t, x[:, i], lw=0.5, color="k")
        axes[i].set_ylabel(comp)
        for val, color, lab in [(p_s, "tab:blue", p_label), (s_s, "tab:red", "S arrival")]:
            if val is not None and np.isfinite(val):
                axes[i].axvline(val, color=color, lw=1.2, label=lab)
        axes[i].grid(alpha=0.3)
    if p_s is not None and np.isfinite(p_s):
        axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(title, fontsize=11, loc="left")
    axes[-1].set_xlabel("Time (s)  |  signal after band-pass 1-45 Hz, scaling and edge taper, as given to the model")
    fig.tight_layout()
    return _png(fig)


CURVES_TITLE = "P and S wave probability at every instant (average of the 60 s windows that contain it)"


def _bin_max(y, x, target=12000):
    """Highest value of each bin, so hours of curve stay light while the peaks stay visible (NaN = no window)."""
    b = max(1, len(y) // target)
    if b == 1:
        return x, y
    n = len(y) // b * b
    return x[:n:b], np.fmax.reduce(y[:n].reshape(-1, b), axis=1)


def png_response(z, df, title, threshold, marks=None, minutes=False, shade_until=None, curves=None):
    """Static image: measured signal (top) and the model's response over time (bottom).

    curves: the model's P and S probability at every sample of the record (2, len(z)), averaged over the windows
    (monitor.Detector.score). One window (60 s): drawn with its probability bar; several: in a middle panel,
    aligned with the signal, above the probability of each window."""
    k = 60.0 if minutes else 1.0
    three = curves is not None and len(df) > 1
    fig, axes = plt.subplots(3 if three else 2, 1, figsize=(13, 8.5 if three else 6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 0.8, 1.1] if three else [1, 1.1]})
    resp = axes[-1]
    zz = display_z(z)
    axes[0].plot(np.arange(len(zz)) / FS / k, zz, lw=0.4, color="k")
    axes[0].set(ylabel="ground motion (Z)")
    axes[0].set_title("Measured signal (vertical component, band-pass 1-45 Hz)", fontsize=10)
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    if three:
        for c, (lab, color) in enumerate([("P wave probability", "tab:red"), ("S wave probability", "tab:blue")]):
            axes[1].plot(*_bin_max(curves[c], np.arange(curves.shape[1]) / FS / k), color=color, lw=1.3, label=lab)
        axes[1].set(ylim=(-0.03, 1.03), ylabel="probability")
        axes[1].set_title(CURVES_TITLE, fontsize=10)
        axes[1].legend(fontsize=8, loc="upper right")
    if not df.empty:
        x, p = df.end_s / k, df.probability
        many = len(df) > 1                 # a single window has no curve over time: no legend entries for it
        resp.plot(x, p, color="tab:purple", lw=1.8, label=MODEL_NAME if many else None)
        resp.fill_between(x, 0, p, where=p >= threshold, color="tab:red", alpha=0.25,
                          label="High probability of earthquake occurrence" if many else None)
        if len(df) == 1:      # a 60 s recording is one window: its single probability holds for the whole window
            a, b, p1 = df.offset_s.iloc[0] / k, df.end_s.iloc[0] / k, float(df.probability.iloc[0])
            resp.hlines(p1, a, b, color="tab:red" if p1 >= threshold else "tab:purple", lw=5,
                        alpha=0.4 if curves is not None else 1)
            resp.text((a + b) / 2, min(p1 + 0.07, 0.9) if p1 < 0.5 else p1 - 0.1,
                      f"the only 60 s window: earthquake probability {p1:.4f}", ha="center", fontsize=9)
            if curves is not None:     # the model's P and S probability at every instant: their peaks give P and S
                ts = np.arange(curves.shape[1]) / FS / k
                resp.plot(ts, curves[0], color="tab:red", lw=1.3, label="P wave probability, at each instant")
                resp.plot(ts, curves[1], color="tab:blue", lw=1.3, label="S wave probability, at each instant")
    resp.axhline(threshold, color="gray", ls="--", lw=1, label=f"threshold {threshold}")
    if shade_until:
        for ax in axes:
            ax.axvspan(0, shade_until / k, color="0.85", zorder=0)
        axes[0].text(shade_until / k / 2, 0.95, "reconstructed background noise", transform=axes[0].get_xaxis_transform(),
                     ha="center", va="top", fontsize=8, color="0.35")
    for m_s, lab, color in (marks or []):
        for ax in axes:
            ax.axvline(m_s / k, color=color, ls=":", lw=1.4)
        axes[0].text(m_s / k, 0.97, " " + lab, color=color, fontsize=8, va="top", transform=axes[0].get_xaxis_transform(),
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    resp.set_title(f"{MODEL_NAME}: " + ("earthquake probability of each 60 s window, plotted at its end time" if three
                                        else "response"), fontsize=10)
    resp.set(ylim=(-0.03, 1.03), ylabel="probability",
             xlabel=("minutes" if minutes else "seconds") + " since start of recording"
                    + ("" if curves is not None and len(df) == 1 else " (response plotted at the window end time)"))
    resp.legend(fontsize=8, loc="center left" if len(df) == 1 else "upper left")   # one window: its bar is at 0 or 1
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return _png(fig)


# ---------------------------------------------------------------- interactive charts (Plotly)

DARK = dict(template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#111827",
            font=dict(size=13, color="#d1d5db"), margin=dict(l=70, r=30, t=70, b=60))


def _envelope(z, x, target=12000):
    """Min / max of each bin, so hours of signal stay light in the browser while peaks stay visible."""
    b = max(1, len(z) // target)
    if b == 1:
        return x, z
    n = len(z) // b * b
    zb = z[:n].reshape(-1, b)
    return np.repeat(x[:n:b], 2), np.column_stack([np.nanmin(zb, axis=1), np.nanmax(zb, axis=1)]).ravel()


def fig_response(z, df, title, threshold, marks=None, t0=None, shade_until=None, events=None, curves=None):
    """Interactive chart: measured signal (top) and the model's response over time (bottom).

    x axis: seconds since the start of the record, or UTC time when t0 is given. Recording gaps break
    the curve instead of being bridged. curves: the model's P and S probability at every sample of the record
    (2, len(z)), see png_response: with the bar of a single 60 s window, or in a middle panel for several windows.
    """
    zz = display_z(z)
    secs = np.arange(len(zz)) / FS
    xs, ys = _envelope(zz, secs)
    conv = (lambda v: pd.to_datetime(t0.timestamp + np.asarray(v, dtype=float), unit="s")) if t0 is not None else (lambda v: np.asarray(v, dtype=float))
    xfmt = "%{x|%H:%M:%S}" if t0 is not None else "%{x:.0f} s"

    three = curves is not None and len(df) > 1
    r = 3 if three else 2                 # row of the earthquake probability of the windows
    sig_title = "Measured signal (vertical component, band-pass 1-45 Hz)"
    titles = ((sig_title, CURVES_TITLE, f"{MODEL_NAME}: earthquake probability of each 60 s window, plotted at its end time")
              if three else (sig_title, f"{MODEL_NAME}: response"))
    fig = make_subplots(rows=r, cols=1, shared_xaxes=True, vertical_spacing=0.08 if three else 0.1,
                        subplot_titles=titles, row_heights=[0.38, 0.27, 0.35] if three else None)
    fig.add_trace(go.Scattergl(x=conv(xs), y=ys, mode="lines", line=dict(width=0.8, color="#cbd5e1"),
                               name="ground motion (Z)", hovertemplate="%{y:.3s}<extra>Z</extra>"), row=1, col=1)
    if not df.empty:
        step = float(np.median(np.diff(df.end_s))) if len(df) > 1 else STEP_S
        grid = np.round(np.arange(df.end_s.min(), df.end_s.max() + step / 2, step), 3)
        prob = df.set_index(df.end_s.round(3)).probability.reindex(grid)
        xx = conv(grid)
        ok = prob.notna().values
        edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        for n, (a, b) in enumerate(zip(edges[::2], edges[1::2])):
            fig.add_trace(go.Scatter(x=xx[a:b], y=prob.values[a:b], mode="lines", line=dict(width=2.2, color="#a855f7"),
                                     fill="tozeroy", fillcolor="rgba(168,85,247,0.15)", name="probability of earthquake",
                                     legendgroup="p", showlegend=n == 0 and len(df) > 1,
                                     hovertemplate="probability %{y:.4f}<br>window ending " + xfmt + "<extra></extra>"),
                          row=r, col=1)
        hi = np.where(prob >= threshold, prob, np.nan)
        fig.add_trace(go.Scatter(x=xx, y=hi, mode="lines", line=dict(width=3, color="#ef4444"), showlegend=len(df) > 1,
                                 name="High probability of earthquake occurrence", hoverinfo="skip"), row=r, col=1)
        if len(df) == 1:      # a 60 s recording is one window: its single probability holds for the whole window
            p1 = float(df.probability.iloc[0])
            fig.add_trace(go.Scatter(x=conv([df.offset_s.iloc[0], df.end_s.iloc[0]]), y=[p1, p1], mode="lines+text",
                                     line=dict(width=6, color="#ef4444" if p1 >= threshold else "#a855f7"),
                                     opacity=0.45 if curves is not None else 1,
                                     text=["", f"the only 60 s window: earthquake probability {p1:.4f}"],
                                     textposition="bottom left" if p1 >= 0.5 else "top left",
                                     textfont=dict(color="#e5e7eb"), name="earthquake probability of the window",
                                     hovertemplate=f"earthquake probability {p1:.4f}<extra></extra>"), row=2, col=1)
        if curves is not None:    # the model's P and S probability at every instant: their peaks give P and S
            ts = np.arange(curves.shape[1]) / FS
            for c, (lab, color) in enumerate([("P wave probability", "#ef4444"), ("S wave probability", "#3b82f6")]):
                xc, yc = _bin_max(curves[c], ts)
                fig.add_trace(go.Scattergl(x=conv(xc), y=yc, mode="lines", line=dict(width=1.8, color=color), name=lab,
                                           hovertemplate=lab + " %{y:.3f}<br>" + xfmt + "<extra></extra>"), row=2, col=1)
    fig.add_hline(y=threshold, line=dict(color="#9ca3af", width=1, dash="dash"), row=r, col=1,
                  annotation_text=f"threshold {threshold}", annotation_position="top right")
    if shade_until:
        fig.add_vrect(x0=conv([0])[0], x1=conv([shade_until])[0], fillcolor="#6b7280", opacity=0.18, line_width=0,
                      annotation_text="reconstructed background noise", annotation_position="top left", row=1, col=1)
        for row in range(2, r + 1):
            fig.add_vrect(x0=conv([0])[0], x1=conv([shade_until])[0], fillcolor="#6b7280", opacity=0.18, line_width=0,
                          row=row, col=1)
    for m_s, lab, color in (marks or []):
        when = conv([m_s])[0]
        fig.add_vline(x=when, line=dict(color=color, width=1.4, dash="dot"))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=color, dash="dot"), name=lab), row=1, col=1)
    if events:
        top = float(np.nanmax(np.abs(zz))) if np.isfinite(zz).any() else 1.0
        for key, color, sym, lab in [("p_s", "#ef4444", "triangle-down", "detected P"), ("s_s", "#3b82f6", "triangle-down", "detected S")]:
            pts = [(e[key], e["n"]) for e in events if e.get(key) is not None]
            if pts:
                fig.add_trace(go.Scatter(x=conv([p for p, _ in pts]), y=[top * (1.05 if key == "p_s" else 0.9)] * len(pts),
                                         mode="markers+text", text=[f"{lab[9]}{n}" for _, n in pts], textposition="top center",
                                         marker=dict(color=color, size=11, symbol=sym), name=lab,
                                         hovertemplate=lab + " event %{text}<br>" + xfmt + "<extra></extra>"), row=1, col=1)
    fig.update_layout(**DARK, title=dict(text=title, x=0.01, font=dict(size=15)), height=880 if three else 680,
                      hovermode="x unified", legend=dict(orientation="h", y=-0.13 if three else -0.17, x=0.5, xanchor="center"))
    fig.update_layout(margin=dict(l=70, r=30, t=80, b=120))
    fig.update_yaxes(title_text="ground motion (counts)", row=1, col=1)
    for row in range(2, r + 1):
        fig.update_yaxes(title_text="probability", range=[-0.02, 1.05], row=row, col=1)
    fig.update_xaxes(title_text=("UTC time" if t0 is not None else "seconds since start of recording")
                     + ("" if curves is not None and len(df) == 1 else " (response plotted at the window end time)"),
                     row=r, col=1)
    return fig.to_json()


CACHE = Path(__file__).resolve().parent / "stead_cache.npz"
_SOURCES = [config.CSV_PATH, config.INDEX_PATH, config.SPLIT_PATH]


def build_cache():
    """Read the STEAD metadata, trace index and split once, and store what the app needs as plain arrays.

    Reading 1.27 million text rows at every start-up took 25 to 70 s; the binary cache loads in 1-2 s.
    It is rebuilt automatically if merge.csv, trace_index.csv or the split file is newer.
    """
    cols = ["trace_name", "trace_category", "source_magnitude", "source_distance_km", "source_depth_km",
            "p_arrival_sample", "s_arrival_sample", "receiver_code", "network_code"]
    meta = load_metadata(cols)
    index = pd.read_csv(config.INDEX_PATH)
    meta = meta.merge(index, on="trace_name").sort_values("trace_name").reset_index(drop=True)
    used = set(load_split()["trace_name"])
    np.savez(CACHE,
             names=np.asarray(meta.trace_name.tolist(), dtype=str),   # fixed-width text, loadable without pickle
             offsets=meta.offset.values.astype(np.int64),
             is_eq=(meta.trace_category == "earthquake_local").values,
             in_split=meta.trace_name.isin(used).values,
             station=np.asarray((meta.network_code.astype(str) + "." + meta.receiver_code.astype(str)).tolist(), dtype=str),
             **{c: meta[c].values.astype(np.float32) for c in cols[2:7]})


class Data:
    """Access to the STEAD traces outside the training split and to the real KOERI test windows."""

    def __init__(self):
        if not CACHE.exists() or CACHE.stat().st_mtime < max(p.stat().st_mtime for p in _SOURCES):
            print("First start (or data changed): building the STEAD cache, about 30 s...", flush=True)
            build_cache()
        c = np.load(CACHE)   # plain arrays only, no pickle
        self.names, self.offsets = c["names"], c["offsets"]
        self.is_eq, self.in_split, self.station = c["is_eq"], c["in_split"], c["station"]
        self.cols = {k: c[k] for k in ["source_magnitude", "source_distance_km", "source_depth_km",
                                       "p_arrival_sample", "s_arrival_sample"]}
        self.unseen = {True: np.flatnonzero(~self.in_split & self.is_eq), False: np.flatnonzero(~self.in_split & ~self.is_eq)}
        self.mm = np.memmap(config.HDF5_PATH, dtype=np.uint8, mode="r")
        real = config.PROJECT_DIR / "data" / "real"
        self.real_X = np.load(real / "windows_X.npy", mmap_mode="r") if (real / "windows_X.npy").exists() else None
        self.real_meta = pd.read_csv(real / "windows_meta.csv") if (real / "windows_meta.csv").exists() else None
        seg = real / "continuous" / "segments.csv"
        self.segments = pd.read_csv(seg) if seg.exists() else pd.DataFrame()
        self.rng = np.random.default_rng()

    def stead_trace(self, name=None, kind="earthquake_local"):
        """Returns (name, raw waveform (6000, 3), metadata dict) for a named or random unseen trace."""
        if name:
            i = int(np.searchsorted(self.names, name))
            if i >= len(self.names) or self.names[i] != name:
                raise KeyError(f"Unknown trace name: {name}")
        else:
            pool = self.unseen[kind == "earthquake_local"]
            i = int(pool[self.rng.integers(len(pool))])
        nbytes = config.N_SAMPLES * len(config.COMPONENTS) * 4
        off = int(self.offsets[i])
        raw = np.frombuffer(self.mm[off:off + nbytes], dtype="<f4").reshape(config.N_SAMPLES, 3).copy()
        meta = {"is_eq": bool(self.is_eq[i]), "in_split": bool(self.in_split[i]), "station": str(self.station[i]),
                **{k: float(v[i]) for k, v in self.cols.items()}}
        return str(self.names[i]), raw, meta
