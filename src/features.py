"""Hand-crafted features for the Random Forest.

A Random Forest cannot read 18,000 raw values the way a neural network does, so each
preprocessed trace is summarized by 45 numbers that a seismologist would look at:
how impulsive the signal is, where its energy sits in frequency, whether a classic
STA/LTA trigger fires, and how the three components move together.

All functions work on a batch of preprocessed traces of shape (n, 6000, 3).
"""
import numpy as np
from scipy.stats import kurtosis, skew

from . import config

FS = config.SAMPLING_RATE
BANDS_HZ = [(0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 50)]
STA_S, LTA_S = 1, 10          # short-term and long-term average windows, seconds
WINDOW_S = 5                  # window used for the energy concentration feature


def _moving_mean(x, n):
    """Mean over a sliding window of n samples along axis 1 (valid part only)."""
    c = np.cumsum(x, axis=1, dtype=np.float64)
    c = np.concatenate([np.zeros_like(c[:, :1]), c], axis=1)
    return (c[:, n:] - c[:, :-n]) / n


def _per_component(x):
    """x: (n, 6000) one component of every trace. Returns (n, 14) features."""
    feats = {}
    std = x.std(axis=1)
    feats["std"] = std
    feats["kurtosis"] = kurtosis(x, axis=1)
    feats["skewness"] = skew(x, axis=1)
    feats["crest_factor"] = np.abs(x).max(axis=1) / (std + 1e-12)
    feats["zero_cross_rate"] = (np.diff(np.signbit(x), axis=1) != 0).mean(axis=1)

    # Share of the signal energy in each frequency band
    power = np.abs(np.fft.rfft(x, axis=1)) ** 2
    freqs = np.fft.rfftfreq(x.shape[1], d=1 / FS)
    total = power.sum(axis=1) + 1e-12
    for lo, hi in BANDS_HZ:
        feats[f"band_{lo}_{hi}Hz"] = power[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) / total
    feats["dominant_freq"] = freqs[power[:, 1:].argmax(axis=1) + 1]

    # STA/LTA: ratio between short- and long-term average energy, the classic earthquake trigger
    e = x.astype(np.float64) ** 2
    sta = _moving_mean(e, STA_S * FS)[:, (LTA_S - STA_S) * FS:]
    lta = _moving_mean(e, LTA_S * FS)
    feats["sta_lta_max"] = (sta / (lta + 1e-12)).max(axis=1)

    # Fraction of the total energy contained in the most energetic 5 s window
    w = _moving_mean(e, WINDOW_S * FS) * WINDOW_S * FS
    feats["energy_concentration"] = w.max(axis=1) / (e.sum(axis=1) + 1e-12)
    return feats


def extract_features(batch):
    """batch: (n, 6000, 3) preprocessed traces. Returns (n, 45) float32 array."""
    batch = np.asarray(batch, dtype=np.float32)
    cols = []
    for i, comp in enumerate(config.COMPONENTS):
        cols.append(np.column_stack(list(_per_component(batch[:, :, i]).values())))
    centered = batch - batch.mean(axis=1, keepdims=True)
    norm = np.sqrt((centered ** 2).sum(axis=1)) + 1e-12
    corr = [(centered[:, :, a] * centered[:, :, b]).sum(axis=1) / (norm[:, a] * norm[:, b])
            for a, b in [(0, 1), (0, 2), (1, 2)]]
    cols.append(np.column_stack(corr))
    return np.nan_to_num(np.hstack(cols).astype(np.float32))


def feature_names():
    per = list(_per_component(np.random.default_rng(0).normal(size=(1, config.N_SAMPLES))).keys())
    names = [f"{c}_{f}" for c in config.COMPONENTS for f in per]
    return names + ["corr_E_N", "corr_E_Z", "corr_N_Z"]
