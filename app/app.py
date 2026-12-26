"""Earthquake Monitor: give the selected model (Model 3 v3 regional, see inference.py) a seismic recording.

One page: a seismic recording, not downloaded by the tool. Two ways to give it:
- the name of a STEAD recording (trace_name, e.g. from test.csv): the signal and its true label are read from
  merge.hdf5 on this PC, with the recording's role in the project (train, validation, test, unseen, excluded);
  or the name of an INSTANCE recording (data from elsewhere, INGV Italy, data/INSTANCE/instance_list.csv): read from
  the INSTANCE HDF5 files, with its true label and whether it is a fair test (src/build_instance_list.py);
- a file from anywhere (another dataset, a laboratory, a colleague): any format ObsPy reads (MiniSEED, SAC,
  GSE2...) with three components, or a CSV with one row per sample and columns E, N, Z (src/export_trace.py).
Pasting the values was removed on 2026-10-27 (Ram: too heavy, the name is enough); see archive/paste_removed_2026-10-27/. A 60 s window slides every
second over the recording; the page shows what the model answers: the verdict (highest probability and remark),
the list of earthquakes found with their P and S arrival times, a CSV of that list, an interactive chart and a
static image. When the CSV carries the true label (lines "# trace_category: ..." and "# p_arrival_sample: ..."),
it is shown next to the model's answer.

Run (from the project folder):
    python app/app.py
then open http://127.0.0.1:5000 in a browser.
"""
import base64
import io
import re
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import plotly
from flask import Flask, render_template, request, send_file
from obspy import Stream, Trace, UTCDateTime, read

from inference import MODEL_NAME, STEP_S, Model, fig_response, png_response
from src import clipping, config
from src.continuous import _arrays
from src.monitor import Event, to_frame
from src.predict import remark_for

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024   # files up to 200 MB (about 2 days of 100 Hz MiniSEED)

print(f"Loading {MODEL_NAME}...", flush=True)
MODEL = Model()
print("Ready: open http://127.0.0.1:5000", flush=True)

WINDOW_S = config.N_SAMPLES / config.SAMPLING_RATE
_META = re.compile(r"^#\s*([^:]+):\s*(.*)$")
_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")
NO_START = UTCDateTime(0)      # recording without a start time: times are shown in seconds from its start
_STEAD_NAME = re.compile(r"^[A-Za-z0-9]+\.[A-Za-z0-9]+_\d{10,16}_(EV|NO)$")   # e.g. BBGB.NC_20150413154804_EV
# Role of a STEAD recording in the project: is the model's answer a fair test?
ROLES = {"train": "TRAIN: the model learnt from this recording, so it is not a fair test",
         "validation": "VALIDATION: used during training to decide when to stop, so not a fully independent test",
         "test": "TEST: never seen in training, a fair test",
         "unseen": "UNSEEN: clean, never used for training or testing, a fair test",
         "excluded": "EXCLUDED: defective recording ({}), removed by the cleaning"}
_roles = None


def role_of(name):
    """Role of a STEAD recording: split_v3 set, excluded by the cleaning, else unseen (files read once)."""
    global _roles
    if _roles is None:
        split = pd.read_csv(config.SPLIT_PATH, usecols=["trace_name", "split"])
        _roles = dict(zip(split.trace_name, split.split))
        excluded = config.PROJECT_DIR / "data" / "classification" / "excluded.csv"
        if excluded.exists():
            ex = pd.read_csv(excluded, usecols=["trace_name", "defect"])
            _roles.update({n: ("excluded", d) for n, d in zip(ex.trace_name, ex.defect)})
    r = _roles.get(name, "unseen")
    return ROLES["excluded"].format(r[1]) if isinstance(r, tuple) else ROLES[r]


def read_stead(name):
    """A STEAD recording read by its name from merge.hdf5 on this PC -> (stream, metadata with the true label)."""
    if config.HDF5_PATH is None or not Path(config.HDF5_PATH).exists():
        raise ValueError("merge.hdf5 is not on this PC (data/STEAD/merge.hdf5): a recording cannot be read by its name.")
    with h5py.File(config.HDF5_PATH, "r") as f:
        if name not in f["data"]:
            raise ValueError(f"{name}: no recording of this name in STEAD or INSTANCE. Copy a name from the trace_name "
                             "column of merge.csv or test.csv (STEAD, e.g. BBGB.NC_20150413154804_EV), or of "
                             "data/INSTANCE/instance_list.csv (INSTANCE, e.g. 11030611.IV.OFFI..HH).")
        ds = f["data"][name]
        x = np.asarray(ds, dtype=np.float64)                    # (6000, 3): E, N, Z
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in ds.attrs.items()}
    meta = {"trace_name": name, "source": "STEAD", "role": role_of(name),
            **{k: str(attrs.get(k, "")) for k in ("trace_category", "p_arrival_sample", "s_arrival_sample",
                                                   "trace_start_time", "network_code", "receiver_code")}}
    try:
        start = UTCDateTime(meta["trace_start_time"])
    except Exception:
        start = NO_START
    st = Stream([Trace(data=x[:, k].copy(), header={"network": meta["network_code"], "station": meta["receiver_code"],
                                                    "channel": "HH" + c, "sampling_rate": config.SAMPLING_RATE,
                                                    "starttime": start})
                 for k, c in enumerate(config.COMPONENTS)])
    return st, meta


INSTANCE_FILES = {"events": "Instance_events_counts_10k.hdf5", "noise": "Instance_noise_1k.hdf5"}
_instance = None


def instance_row(name):
    """Row of data/INSTANCE/instance_list.csv for this name, or None (list read once)."""
    global _instance
    if _instance is None:
        p = config.INSTANCE_LIST_PATH
        _instance = pd.read_csv(p, index_col="trace_name") if p.exists() else pd.DataFrame()
    return _instance.loc[name] if name in _instance.index else None


def instance_role(r):
    """Is an INSTANCE recording a fair test of the model? (see src/build_instance_list.py)"""
    if r["fair_test"] == "no":
        role = f"FROM ELSEWHERE (INSTANCE, INGV Italy) but NOT a fair test: also in STEAD, {r['in_stead']}"
    else:
        role = "FROM ELSEWHERE: INSTANCE (INGV, Italy), never used to train or test this model, a fair test"
    if r["instrument"] == "acceleration":
        role += (f"; ACCELEROMETER ({r['channels']}): in STEAD the model saw accelerometers record noise only, never an "
                 "earthquake, so a missed earthquake here can come from that")
    if r["true_label"] == "quarry blast":
        role += "; a quarry blast is an explosion, not an earthquake"
    return role


def read_instance(name, r):
    """An INSTANCE recording read by its name -> (stream, metadata with the true label)."""
    h5 = config.INSTANCE_DIR / "data" / INSTANCE_FILES[r["file"]]
    if not h5.exists():
        raise ValueError(f"{h5.name} is not on this PC (data/INSTANCE/sample_v3/data/).")
    with h5py.File(h5, "r") as f:
        x = np.asarray(f["data"][name])                    # (3, 12000) counts: E, N, Z, 120 s at 100 Hz
    meta = {"trace_name": name, "source": "INSTANCE", "role": instance_role(r), "trace_category": r["true_label"],
            **{k: str(r[k]) for k in ("p_arrival_sample", "s_arrival_sample", "trace_start_time")}}
    st = Stream([Trace(data=x[k].copy(), header={"network": r["network"], "station": r["station"],
                                                 "channel": r["channels"] + c, "sampling_rate": config.SAMPLING_RATE,
                                                 "starttime": UTCDateTime(r["trace_start_time"])})
                 for k, c in enumerate(config.COMPONENTS)])
    return st, meta


def page(**kw):
    kw.setdefault("form", {"name": ""})
    return render_template("index.html", model_name=MODEL_NAME, threshold=MODEL.threshold, **kw)


@app.route("/plotly.min.js")
def plotly_js():
    # Plotly's own JavaScript bundle, shipped with the Python package: the charts work offline
    return send_file(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", mimetype="application/javascript")


@app.route("/")
def index():
    return page()


def _cells(line):
    """Split one row on tabs (HDFView, Excel), else commas, else semicolons, else spaces."""
    for sep in ("\t", ",", ";"):
        if sep in line:
            return [c.strip().strip("\"'") for c in line.split(sep)]
    return line.split()


def read_table(text, name):
    """Signal given as a CSV (or text) file. Returns (stream, metadata).

    Optional "# key: value" lines, then one row per sample, separated by commas, tabs, semicolons or spaces.
    With a header row, the columns named E, N and Z are used (and time_s for the sampling rate); without one,
    exactly three columns in the order E, N, Z. Sampling rate: time_s column, else a "# sampling_rate:" line,
    else 100 Hz.
    """
    meta, rows = {}, []
    for line in text.splitlines():
        line = line.strip()
        m = _META.match(line)
        if m:
            meta[m[1].strip().lower()] = m[2].strip()
        elif line and not line.startswith("#"):
            rows.append(_cells(line))
    if not rows:
        raise ValueError(f"{name}: no values found.")
    if all(_NUM.match(c) for c in rows[0]):
        if len(rows[0]) != 3:
            raise ValueError(f"{name}: without a header row, give exactly three columns, E, N and Z in this order "
                             f"(found {len(rows[0])}).")
        idx, t_idx = [0, 1, 2], None
    else:
        names, rows = rows[0], rows[1:]
        header = [h.upper() for h in names]
        if not {"E", "N", "Z"} <= set(header):
            if "TRACE_NAME" in header:    # a list of recordings (split, classification, merge.csv), not a recording
                raise ValueError(f"{name} is a list of {len(rows):,} recordings (names and labels), not a recording: it "
                                 "holds no signal. Export one recording of the list with python -m src.export_trace "
                                 "<trace_name> and give the file it writes, exports/<trace_name>.csv.")
            raise ValueError(f"{name}: the columns must be named E, N and Z (found: {', '.join(names)}).")
        idx = [header.index(c) for c in ("E", "N", "Z")]
        t_idx = header.index("TIME_S") if "TIME_S" in header else None
    try:
        data = np.array([[float(r[i]) for i in idx] for r in rows])
        times = np.array([float(r[t_idx]) for r in rows]) if t_idx is not None else None
    except (ValueError, IndexError):
        raise ValueError(f"{name}: every row must hold a number in each of the E, N and Z columns.")
    if times is not None and len(times) > 1:
        fs = 1 / float(np.median(np.diff(times)))
    else:
        fs = float(meta.get("sampling_rate") or config.SAMPLING_RATE)
    need = int(round(WINDOW_S * fs))
    if len(data) < need:
        raise ValueError(f"{name}: {len(data):,} row{'s' if len(data) > 1 else ''}, that is {len(data) / fs:.2f} s of signal. "
                         f"One row is one instant (1/{fs:g} s); the model needs at least {need:,} rows ({WINDOW_S:.0f} s).")
    try:
        start = UTCDateTime(meta["trace_start_time"])
    except Exception:
        start = NO_START
    net, sta = meta.get("network_code", ""), meta.get("receiver_code", "")
    st = Stream([Trace(data=data[:, k], header={"network": net, "station": sta, "channel": "HH" + c,
                                                "sampling_rate": round(fs, 6), "starttime": start})
                 for k, c in enumerate(("E", "N", "Z"))])
    return st, meta


def read_upload(f):
    """Uploaded file -> (stream, metadata). CSV by its extension, any other format left to ObsPy."""
    raw = f.read()
    if not raw:
        raise ValueError("The file is empty.")
    if f.filename.lower().endswith((".csv", ".txt")):
        return read_table(raw.decode("utf-8-sig", errors="replace"), f.filename)
    try:
        st = read(io.BytesIO(raw))
    except Exception:
        raise ValueError(f"{f.filename}: format not recognised. Use MiniSEED, SAC or another format ObsPy reads, "
                         "or a CSV with columns E, N, Z.")
    sub, note = _one_instrument(st)
    return sub, ({"note": note} if note else {})


GAP_S = 600                                  # recordings more than 10 min apart are separate recordings (data packages)
INSTRUMENTS = {"H": "seismometer", "L": "low-gain seismometer", "N": "accelerometer"}   # SEED instrument code, best first


def _one_instrument(st):
    """The best station and instrument of the file with three components, and a note for the page (or None).

    Data packages (e.g. the Cyprus Geological Survey's) hold several stations, instruments and earthquakes, plus
    state-of-health channels (voltage, temperature, GPS). Kept: seismic channels (instrument code H, L or N, sampled
    at 20 Hz or more) with E, N and Z (unoriented 1 and 2 count as N and E). Preferred: a seismometer over an
    accelerometer (the model never learnt an accelerometer earthquake), then the highest sampling rate (it learnt
    100 Hz data), then the station code. When that instrument holds separate recordings, the first one is analysed.
    Until 2026-10-28 the first network and band in alphabetical order was taken, mixing stations and sometimes
    picking state-of-health channels (Ram's GSD packages).
    """
    groups = defaultdict(list)
    for tr in st:
        c = tr.stats.channel
        if len(c) == 3 and c[1] in INSTRUMENTS and tr.stats.sampling_rate >= 20:
            groups[(tr.stats.network, tr.stats.station, tr.stats.location, c[:2])].append(tr)
    full = {k: v for k, v in groups.items()
            if {"E", "N", "Z"} <= {{"1": "N", "2": "E"}.get(t.stats.channel[-1], t.stats.channel[-1]) for t in v}}
    if not full:
        return st, None                                   # analyse() says which components are missing
    rate = {k: max(t.stats.sampling_rate for t in v) for k, v in full.items()}
    best = min(full, key=lambda k: (list(INSTRUMENTS).index(k[3][1]), -rate[k], k))
    traces = sorted(full[best], key=lambda t: t.stats.starttime)
    parts, end = [[traces[0]]], traces[0].stats.endtime
    for t in traces[1:]:
        if t.stats.starttime - end > GAP_S:
            parts.append([])
        parts[-1].append(t)
        end = max(end, t.stats.endtime)
    label = lambda k: f"{k[0]}.{k[1]} {k[3]} ({rate[k]:g} Hz, {INSTRUMENTS[k[3][1]]})"
    notes = []
    if len(full) > 1:
        others = [label(k) for k in sorted(full, key=lambda k: (list(INSTRUMENTS).index(k[3][1]), -rate[k], k)) if k != best]
        notes.append(f"This file holds {len(full)} instruments with three components. Analysed: {label(best)}, the best "
                     f"for the model. Others: {', '.join(others[:12])}{' ...' if len(others) > 12 else ''}.")
    if len(parts) > 1:
        notes.append(f"This instrument holds {len(parts)} separate recordings ({str(parts[0][0].stats.starttime)[:16]} to "
                     f"{str(parts[-1][0].stats.starttime)[:16]}); the first one was analysed.")
    if notes:
        notes.append("To analyse another one, split the file: python -m src.split_package <file> (one file per "
                     "earthquake, station and instrument).")
    return Stream(parts[0]), " ".join(notes) or None


def truth(meta, t0, rate):
    """True label carried by the file (CSV exported from STEAD or another labelled dataset), or None."""
    cat = meta.get("trace_category")
    if not cat:
        return None

    def at(key):
        try:
            s = float(meta[key]) / rate
        except (KeyError, ValueError):
            return None
        if not np.isfinite(s):
            return None
        return f"{s:.2f} s from the start" if t0 == NO_START else str(t0 + s)[11:22]
    name = meta.get("trace_name", "")
    role = meta.get("role") or (role_of(name) if _STEAD_NAME.match(name) else None)
    return {"category": cat, "p": at("p_arrival_sample"), "s": at("s_arrival_sample"),
            "where": {"STEAD": "in STEAD", "INSTANCE": "in INSTANCE"}.get(meta.get("source"), "in the file"), "role": role}


def analyse(label, st):
    """Run the detection engine on one recording; returns the view dict, or an error string."""
    st = st.copy().merge(method=1, fill_value=None)        # one trace per component, gaps kept as masked values
    for tr in st:                                           # unoriented horizontals 1 and 2 are used as N and E
        tr.stats.channel = tr.stats.channel[:-1] + {"1": "N", "2": "E"}.get(tr.stats.channel[-1], tr.stats.channel[-1])
    comps = {tr.stats.channel[-1] for tr in st}
    if not {"E", "N", "Z"} <= comps:
        return f"{label}: components {sorted(comps)}; the model needs three (E, N, Z)."
    t0 = max(tr.stats.starttime for tr in st)
    t1 = min(tr.stats.endtime + tr.stats.delta for tr in st)   # the last sample lasts one sampling interval
    if t1 - t0 < WINDOW_S - 1e-6:
        return f"{label}: the recording lasts {t1 - t0:.1f} s; at least {WINDOW_S:.0f} s are needed."
    A = _arrays(st, t0, t1)
    clipped = clipping.segments(st)        # saturated parts: the digitiser reached its limit (src/clipping.py)
    # A 60 s window slides every second (laboratory setting, Ram 2026-10-17: more votes, fewer missed P and S)
    step = STEP_S
    # The model's P and S probability at every instant, averaged over the windows that contain it (Ram 2026-10-27:
    # the curves rise and fall under the waves, for any length; a 60 s recording is one window, so its own curves)
    curves = np.full((2, len(A)), np.nan)
    win, events = MODEL.detector.run(A, t0, st[0].stats.network, st[0].stats.station, step_s=step, mean_curves=curves)
    if win.empty:
        return f"{label}: no complete {WINDOW_S:.0f} s window without gaps."
    df = win[["offset_s", "probability"]].copy()
    df["end_s"] = df.offset_s + WINDOW_S
    relative = t0 == NO_START                 # no start time given (pasted values): times in seconds from the start
    rows = []
    for n, e in enumerate(events, 1):
        p_s, s_s = UTCDateTime(e.p_time) - t0, (UTCDateTime(e.s_time) - t0) if e.s_time else None
        rows.append({"n": n, "p_time": f"{p_s:.2f} s" if relative else e.p_time[:22].replace("T", " "),
                     "s_time": "not determined" if s_s is None else f"{s_s:.2f} s" if relative else e.s_time[11:22],
                     "s_minus_p": e.s_minus_p_s, "distance": e.distance_km, "probability": e.detection_probability,
                     "votes": e.p_votes, "remark": remark_for(e.detection_probability), "p_s": p_s, "s_s": s_s,
                     "clipped": clipping.overlaps(clipped, UTCDateTime(e.p_time) - 1,
                                                  (UTCDateTime(e.s_time) if e.s_time else UTCDateTime(e.p_time) + 15) + 5)})
    ev = to_frame(events) if events else pd.DataFrame(columns=list(Event.__dataclass_fields__))
    pmax = float(df.probability.max())
    # Runs of windows above the threshold that contain no timed P arrival: an earthquake too distant for the
    # model to time its arrivals (it was trained mostly on earthquakes within 300 km), or noise
    on = (df.probability.values >= MODEL.threshold).astype(int)
    edges = [i for i in range(len(on) + 1) if (on[i - 1] if i else 0) != (on[i] if i < len(on) else 0)]
    untimed = []
    for a_, b_ in zip(edges[::2], edges[1::2]):
        lo, hi = df.offset_s.values[a_], df.offset_s.values[b_ - 1] + WINDOW_S
        if not any(lo <= r["p_s"] <= hi for r in rows):
            untimed.append({"start": f"{lo:.0f} s" if relative else str(t0 + lo)[:19].replace("T", " "),
                            "end": f"{hi:.0f} s" if relative else str(t0 + hi)[11:19],
                            "probability": float(df.probability.values[a_:b_].max()), "windows": int(b_ - a_)})
    rates = sorted({tr.stats.sampling_rate for tr in st})
    low_rate = min(rates) < config.SAMPLING_RATE
    hours = (t1 - t0) / 3600
    title = (f"{label}: {_duration(t1 - t0)} recording" if relative
             else f"{label}: {str(t0)[:19].replace('T', ' ')} to {str(t1)[:19].replace('T', ' ')} UTC")
    return {
        "label": label, "start": "not given (times from the start)" if relative else str(t0)[:19].replace("T", " "),
        "duration": _duration(t1 - t0), "t0": t0,
        "rate": ", ".join(sorted({f"{tr.stats.sampling_rate:g} Hz" for tr in st})),
        "channels": ", ".join(sorted({tr.stats.channel for tr in st})),
        "probability": pmax, "remark": remark_for(pmax),
        "verdict": "quake" if rows else "maybe" if untimed else "noise",
        "events": rows, "untimed": untimed, "windows": len(df),
        "low_rate": f"{min(rates):g} Hz" if low_rate else None,
        "clipped": {"seconds": round(sum(b - a for a, b, _ in clipped), 1), "first": str(clipped[0][0])[11:21],
                    "components": ", ".join(sorted({c for *_, c in clipped}))} if clipped else None,
        "csv": base64.b64encode(ev.to_csv(index=False).encode()).decode(),
        "csv_name": f"earthquakes_{label}.csv" if relative else f"earthquakes_{label}_{str(t0)[:16].replace(':', '')}.csv",
        "fig": fig_response(A[:, 2], df, title, MODEL.threshold, t0=None if relative else t0, events=rows, curves=curves),
        "png": png_response(A[:, 2], df, title, MODEL.threshold,
                            [(r["p_s"], f"P{r['n']}", "tab:red") for r in rows[:30]], minutes=hours > 0.1, curves=curves),
        "step": step,
    }


def _duration(s):
    return f"{s:.0f} s" if s < 120 else f"{s / 60:.1f} min" if s < 7200 else f"{s / 3600:.2f} h"


@app.route("/analyse", methods=["POST"])
def run():
    t = time.time()
    f = request.files.get("file")
    name = request.form.get("name", "").strip()
    form = {"name": name}
    try:
        if name and instance_row(name) is not None:
            row = instance_row(name)
            st, meta = read_instance(name, row)
            source = f"INSTANCE ({INSTANCE_FILES[row['file']]})"
        elif name:
            st, meta = read_stead(name)
            source = "STEAD (merge.hdf5)"
        elif f is not None and f.filename:
            st, meta = read_upload(f)
            source = f.filename
        else:
            raise ValueError("Give the name of a STEAD recording, or choose a recording file.")
    except ValueError as err:
        return page(error=str(err), form=form)
    tr0 = st[0].stats
    label = meta.get("trace_name") or f"{tr0.network}.{tr0.station}".strip(".") or Path(f.filename).stem
    r = analyse(label, st)
    if isinstance(r, str):
        return page(error=r, form=form)
    r["file"] = source
    r["note"] = meta.get("note")
    r["truth"] = truth(meta, r.pop("t0"), max(tr.stats.sampling_rate for tr in st))
    return page(results=[r], form=form, elapsed=time.time() - t)


@app.errorhandler(413)
def too_large(_):
    return page(error="The file is larger than 200 MB: cut the recording into shorter files."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
