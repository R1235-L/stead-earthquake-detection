"""Cyprus fine-tuning data: 60 s windows cut from whole real recordings, with the analysts' P and S as labels.

The recordings (data/cyprus, src/build_cyprus_dataset.py) are 4 min long: 1 min before to 3 min after the origin.
Windows are cut when they are used, not stored:
- each window is preprocessed on its own, exactly as the app does it (mean removed, band-pass 1-45 Hz, scaled to
  [-1, 1], edge taper), so the model learns on what it will see;
- training: new random windows at every epoch, the P anywhere between P_OFFSET_S[0] and P_OFFSET_S[1] seconds
  (on a station the engine slides windows every second, so the P can be anywhere), plus one noise window taken
  before the P (label 0);
- evaluation: fixed windows (P at EVAL_P_OFFSETS_S and one noise window), identical at every epoch, so the scores of
  two epochs or two models are comparable.
A window never contains a gap, nor the predicted arrivals of another catalogued earthquake (column other_arrivals),
which would be an earthquake without a label.

Items have the format of phase.PhaseDataset: x (3, 6000), detection label, phase target (3, 6000) for [P, S, nothing],
true P and S samples in the window (-1 when absent); phase.run_epoch works on both.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from . import config, phase
from .data import preprocess

FS, N = config.SAMPLING_RATE, config.N_SAMPLES
BEFORE_S, AFTER_S = 60, 180          # recording = origin - 60 s to origin + 180 s (as downloaded by src/analyst_eval.py)
REC_SAMPLES = (BEFORE_S + AFTER_S) * FS
P_OFFSET_S = (3.0, 50.0)            # training: P placed anywhere in this part of the window
EVAL_P_OFFSETS_S = (5.0, 15.0, 30.0, 45.0)
EQ_WINDOWS = 4                       # training windows per recording and epoch with the earthquake...
NOISE_WINDOWS = 1                    # ...and before it (noise)
NOISE_MARGIN_S = 1.0                 # a noise window ends at least this long before the P
STEP = 10                            # candidate window starts every 0.1 s


def worker_init(worker_id):
    """DataLoader worker_init_fn: a new random generator in every worker and every epoch.

    Workers are restarted at each epoch with a copy of the dataset, random generator included: without this, every
    epoch would draw exactly the same "random" windows and time shifts. torch gives each worker a different seed
    at each epoch; the datasets (also inside ConcatDataset / Subset) take it.
    """
    info = torch.utils.data.get_worker_info()
    for d in getattr(info.dataset, "datasets", [info.dataset]):
        d = getattr(d, "dataset", d)
        if hasattr(d, "rng"):
            d.rng = np.random.default_rng(info.seed % 2 ** 32)


def parse_intervals(text):
    """'a-b;c-d' (samples) -> [(a, b), (c, d)]."""
    if not isinstance(text, str) or not text:
        return []
    return [tuple(int(v) for v in part.split("-")) for part in text.split(";")]


def valid_starts(rec, p, s, other):
    """Window starts allowed for one recording: (earthquake starts, noise starts), arrays of sample indices.

    rec: (REC_SAMPLES, 3) recording (scaled float16, see build_cyprus_dataset) with NaN gaps; p, s: P and S samples in the recording; other: intervals of
    another earthquake's arrivals. Earthquake windows contain the P between P_OFFSET_S; noise windows end before P.
    """
    starts = np.arange(0, len(rec) - N + 1, STEP)
    bad = np.isnan(rec).any(axis=1).astype(np.int64)
    c = np.concatenate([[0], np.cumsum(bad)])
    ok = (c[starts + N] - c[starts]) == 0
    for a, b in other:
        ok &= (starts + N <= a) | (starts >= b)
    eq = ok & (starts <= p - P_OFFSET_S[0] * FS) & (starts >= p - P_OFFSET_S[1] * FS)
    nz = ok & (starts + N <= p - NOISE_MARGIN_S * FS)
    return starts[eq], starts[nz]


class CyprusWindows(Dataset):
    """Windows of the Cyprus recordings. train=True: random windows; False: fixed windows."""

    def __init__(self, X, meta, train, taper=True, seed=config.SEED):
        self.X, self.train, self.taper = X, train, taper
        self.p = meta.p_sample.to_numpy(float)
        self.s = meta.s_sample.to_numpy(float)
        self.rng = np.random.default_rng(seed)
        self.eq, self.nz = [], []
        for i, other in enumerate(meta.other_arrivals):
            e, n = valid_starts(np.asarray(X[i]), self.p[i], self.s[i], parse_intervals(other))
            self.eq.append(e)
            self.nz.append(n)
        self.per_rec = (EQ_WINDOWS if train else len(EVAL_P_OFFSETS_S)) + NOISE_WINDOWS
        n = np.arange(N)
        self._n, self._sig = n, phase.SIGMA_S * FS

    def __len__(self):
        return len(self.p) * self.per_rec

    def window(self, i):
        """(recording, start sample, label) of item i."""
        r, k = divmod(i, self.per_rec)
        eq, nz = self.eq[r], self.nz[r]
        noise = k >= self.per_rec - NOISE_WINDOWS and len(nz) > 0
        if self.train:
            start = self.rng.choice(nz) if noise else self.rng.choice(eq)
        elif noise:
            start = nz[-1]                                               # the noise just before the P
        else:
            target = self.p[r] - EVAL_P_OFFSETS_S[min(k, len(EVAL_P_OFFSETS_S) - 1)] * FS
            start = eq[np.argmin(np.abs(eq - target))]                   # closest allowed window
        return r, int(start), 0 if noise else 1

    def _bell(self, center):
        if not np.isfinite(center) or center < 0 or center >= N:
            return np.zeros(N, dtype=np.float32), -1.0
        return np.exp(-0.5 * ((self._n - center) / self._sig) ** 2).astype(np.float32), float(center)

    def __getitem__(self, i):
        r, start, y = self.window(i)
        x = preprocess(np.asarray(self.X[r][start:start + N], dtype=np.float32), taper=self.taper)
        p, s = (self.p[r] - start, self.s[r] - start) if y else (np.nan, np.nan)
        tp, p_true = self._bell(p)
        ts, s_true = self._bell(s)
        both = np.maximum(tp + ts, 1.0)
        tp, ts = tp / both, ts / both
        target = np.stack([tp, ts, 1 - tp - ts])
        return (torch.from_numpy(x.T.copy()), torch.tensor(float(y)), torch.from_numpy(target),
                torch.tensor([p_true, s_true], dtype=torch.float32))
