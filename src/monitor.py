"""Detection engine: turns a continuous 3-component recording into a list of earthquake events.

Model 3 v3 (CNN + BiLSTM + P/S picking) is slid over the recording, one 60 s window every STEP_S seconds.
Each window gives a detection probability and P / S probability curves. Because the windows overlap,
one P arrival is seen by up to 60 / STEP_S windows; each window that detects an earthquake "votes" for
the absolute times of its P and S peaks. Votes closer than CLUSTER_S are grouped; a group supported by
enough windows becomes one event, timed by the median of its votes. This removes isolated doubtful
picks and separates two close earthquakes (an aftershock) that a simple trigger would merge.

The engine does not depend on Flask: the archive mode, the live monitor and the multi-station
location all use it.
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks

from . import config, phase
from .data import preprocess

MODEL_FILE = "cnn_bilstm_phase.pt"
MODEL_NAME = "Model 3 v3: CNN + BiLSTM + P/S picking"
STEP_S = 5                 # window step, seconds
CLUSTER_S = 0.5            # votes closer than this belong to the same arrival
MIN_VOTES = 3              # minimum windows supporting an arrival...
MIN_VOTE_FRACTION = 0.3    # ...and at least this fraction of the detecting windows that contain it
MERGE_S = 2.0              # P groups closer than this are the same event
# S searched up to 45 s after P (about 360 km). Was 30 s (about 250 km) until 2026-10-17: 22.9% of the STEAD
# earthquakes at 150 km or more have S - P above 30 s, so their S could never be timed (src/vote_eval.py)
MAX_S_MINUS_P_S = 45.0
LONG_S_MINUS_P_S = 30.0    # beyond this S - P, an S is kept only if no other P was detected between P and S
KM_PER_S_MINUS_P = 8.0     # rule of thumb: distance (km) = 8 x (S - P) for crustal velocities (Vp 6, Vs 3.5 km/s)
FS = config.SAMPLING_RATE
N = config.N_SAMPLES


@dataclass
class Event:
    network: str
    station: str
    p_time: str               # UTC, ISO format
    p_probability: float      # median height of the P peaks that voted
    p_votes: int
    p_spread_s: float         # interquartile range of the P votes
    s_time: str | None
    s_probability: float | None
    s_votes: int
    s_minus_p_s: float | None
    distance_km: float | None  # rough, from S - P
    detection_probability: float  # highest detection probability among the windows containing P
    windows_detecting: int


class Detector:
    """Model 3 v3, loaded once, with the preprocessing and thresholds saved alongside its weights."""

    def __init__(self, model_file=MODEL_FILE, device="cpu"):
        ck = torch.load(config.MODELS_DIR / model_file, map_location=device, weights_only=True)
        self.net = phase.CNNBiLSTMPhase()
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.device = torch.device(device)
        self.taper = bool(ck.get("taper_seconds", 0))
        self.threshold = float(ck.get("threshold", config.THRESHOLD))
        self.pick_threshold = float(ck.get("pick_threshold", phase.PICK_THRESHOLD))
        # S timed on the rising edge of the S curve (fraction of the peak) instead of its peak: the peak is where the
        # S energy is strongest, analysts mark where it starts (src/s_refine.py). None = peak (evaluation default)
        self.s_edge = None

    def score(self, A, step_s=STEP_S, batch=128, mean_curves=None):
        """Slide the model over a record A (n, 3), components E N Z, raw counts (NaN = gap).

        Returns one row per complete window: offset_s, probability, and the P and S peaks of the window
        (lists of [time in record (s), peak height]).
        mean_curves: optional array (2, n), filled with the P and S probability at every sample of the record,
        averaged over the windows that contain it (NaN where no complete window does). Used by the app's charts.
        """
        starts = np.arange(0, len(A) - N + 1, int(step_s * FS))
        ok = [i for i in starts if not np.isnan(A[i:i + N]).any()]
        rows = []
        if mean_curves is not None:
            total, count = np.zeros((2, len(A))), np.zeros(len(A))
        for b in range(0, len(ok), batch):
            idx = ok[b:b + batch]
            x = np.stack([preprocess(A[i:i + N].astype(np.float32), taper=self.taper) for i in idx])
            det, curves = phase.predict(self.net, x, self.device)
            for j, i in enumerate(idx):
                off = i / FS
                rows.append({"offset_s": off, "probability": float(det[j]),
                             "p_peaks": self._peaks(curves[j, 0], off),
                             "s_peaks": self._peaks(curves[j, 1], off, edge=self.s_edge)})
                if mean_curves is not None:
                    total[:, i:i + N] += curves[j]
                    count[i:i + N] += 1
        if mean_curves is not None:
            with np.errstate(invalid="ignore"):
                mean_curves[:] = total / count          # 0 / 0 = NaN where no window covers the sample
        return pd.DataFrame(rows, columns=["offset_s", "probability", "p_peaks", "s_peaks"])

    def _peaks(self, curve, off, edge=None):
        """Peaks of a P or S curve: [(time in record, height)]. edge: time of the rising edge at edge x height."""
        i, props = find_peaks(curve, height=self.pick_threshold, distance=int(FS))
        if edge is None:
            return [(off + k / FS, float(h)) for k, h in zip(i, props["peak_heights"])]
        out = []
        for k, h in zip(i, props["peak_heights"]):
            j = k
            while j > 0 and curve[j - 1] >= edge * h:
                j -= 1
            out.append((off + j / FS, float(h)))
        return out

    def events(self, win, t0, network="", station="", min_votes=MIN_VOTES):
        """Group the votes of the detecting windows into events. t0: UTCDateTime of the record start.

        min_votes: windows needed to accept an arrival (lowered for records too short for several windows).
        """
        if win.empty:
            return []
        det = win[win.probability >= self.threshold]
        p_votes = [(t, h, o) for o, peaks in zip(det.offset_s, det.p_peaks) for t, h in peaks]
        s_votes = [(t, h, o) for o, peaks in zip(det.offset_s, det.s_peaks) for t, h in peaks]
        groups = []
        for grp in _clusters(p_votes):
            tp = float(np.median([g[0] for g in grp]))
            containing = det[(det.offset_s <= tp) & (det.offset_s + N / FS > tp)]
            if len(grp) >= max(min_votes, MIN_VOTE_FRACTION * len(containing)):
                groups.append(grp)
        # One arrival sometimes splits into two groups about 1 s apart (P and a strong later onset):
        # groups closer than MERGE_S are one event, timed on the earliest group (the first arrival is P)
        merged = []
        for grp in groups:
            if merged and np.median([g[0] for g in grp]) - np.median([g[0] for g in merged[-1][0]]) <= MERGE_S:
                merged[-1][1].extend(grp)
            else:
                merged.append((grp, list(grp)))
        out = []
        p_times = [float(np.median([g[0] for g in grp])) for grp, _ in merged]
        for k, (grp, all_votes) in enumerate(merged):
            times = np.array([g[0] for g in grp])
            tp = float(np.median(times))
            containing = det[(det.offset_s <= tp) & (det.offset_s + N / FS > tp)]
            next_p = p_times[k + 1] if k + 1 < len(p_times) else np.inf
            s = self._s_for(tp, s_votes, det, min_votes, next_p)
            ev = Event(network=network, station=station, p_time=str(t0 + tp),
                       p_probability=float(np.median([g[1] for g in grp])), p_votes=len(all_votes),
                       p_spread_s=float(np.subtract(*np.percentile(times, [75, 25]))),
                       s_time=None, s_probability=None, s_votes=0, s_minus_p_s=None, distance_km=None,
                       detection_probability=float(containing.probability.max()) if len(containing) else float("nan"),
                       windows_detecting=len(containing))
            if s is not None:
                ts, sh, sv = s
                ev.s_time, ev.s_probability, ev.s_votes = str(t0 + ts), sh, sv
                ev.s_minus_p_s = round(ts - tp, 2)
                ev.distance_km = round(KM_PER_S_MINUS_P * (ts - tp), 1)
            out.append(ev)
        return _drop_s_as_p(_unshare_s(out))

    def _s_for(self, tp, s_votes, det, min_votes=MIN_VOTES, next_p=np.inf):
        """Best-supported S cluster after P (most votes), or None.

        A long S - P (above LONG_S_MINUS_P_S) is accepted only if no other P was detected in between: in an
        aftershock sequence, the wave of the next earthquake would otherwise be taken as the S of this one.
        """
        cand = [v for v in s_votes if tp + 0.3 < v[0] <= tp + MAX_S_MINUS_P_S
                and (v[0] - tp <= LONG_S_MINUS_P_S or v[0] < next_p)]
        best = None
        for grp in _clusters(cand):
            ts = float(np.median([g[0] for g in grp]))
            containing = det[(det.offset_s <= ts) & (det.offset_s + N / FS > ts)]
            if len(grp) < max(min_votes, MIN_VOTE_FRACTION * len(containing)):
                continue
            if best is None or len(grp) > best[2]:
                best = (ts, float(np.median([g[1] for g in grp])), len(grp))
        return best

    def run(self, A, t0, network="", station="", step_s=STEP_S, min_votes=MIN_VOTES, mean_curves=None):
        """Score a record and return (windows DataFrame, list of events). mean_curves: see score()."""
        win = self.score(A, step_s=step_s, mean_curves=mean_curves)
        return win, self.events(win, t0, network, station, min_votes=min(min_votes, max(len(win), 1)))


def _clusters(votes):
    """Split votes (time, height, window) into groups separated by more than CLUSTER_S."""
    if not votes:
        return []
    votes = sorted(votes)
    groups, cur = [], [votes[0]]
    for v in votes[1:]:
        if v[0] - cur[-1][0] <= CLUSTER_S:
            cur.append(v)
        else:
            groups.append(cur)
            cur = [v]
    groups.append(cur)
    return groups


def _unshare_s(events):
    """One S wave belongs to one earthquake: when several events got the same S (within CLUSTER_S), keep it only for the
    event whose P is the latest before it (the nearest earthquake in time); the others get no S.

    Found on 2025-11-12 (M5.3 sequence, CQ.NATA and CQ.AKMS): an aftershock P 18 s before the next one received the S of
    that next one (S - P 21 s instead of about 4 s), below the 30 s limit of the long S - P guard."""
    with_s = sorted((e for e in events if e.s_time), key=lambda e: pd.Timestamp(e.p_time))
    for i, a in enumerate(with_s):
        for b in with_s[i + 1:]:
            if a.s_time and b.s_time and abs((pd.Timestamp(a.s_time) - pd.Timestamp(b.s_time)).total_seconds()) <= CLUSTER_S:
                a.s_time = a.s_probability = a.s_minus_p_s = a.distance_km = None    # b has the later P: the S is b's
                a.s_votes = 0
    return events


def _drop_s_as_p(events):
    """A strong S phase can also attract a few P votes; drop a P event that coincides with the S of an earlier event."""
    keep = []
    for e in events:
        tp = pd.Timestamp(e.p_time)
        # compare with the S of the OTHER events only: a very close earthquake (S - P under 1 s, within about
        # 8 km) must not be dropped because of its own S
        if any(o is not e and o.s_time and abs((tp - pd.Timestamp(o.s_time)).total_seconds()) <= 1.0 for o in events):
            continue
        keep.append(e)
    return keep


def to_frame(events):
    return pd.DataFrame([asdict(e) for e in events])
