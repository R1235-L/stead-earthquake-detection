"""Data access for STEAD: metadata, train/validation/test split, waveform reading and preprocessing.

The preprocessing function is the single place where a raw trace becomes a model input.
Training, evaluation and prediction all call it, so a trace picked at random by anyone
goes through exactly the same steps as the training data.
"""
import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import tukey
from sklearn.model_selection import GroupShuffleSplit

from . import config


def load_metadata(columns=None):
    """Read merge.csv (1,265,657 rows). Pass `columns` to load only what you need."""
    return pd.read_csv(config.CSV_PATH, low_memory=False, usecols=columns)


def build_split(df, n_per_class=config.N_PER_CLASS, seed=config.SEED):
    """Balanced subset split 80/10/10, grouped by earthquake (source_id).

    All traces of one earthquake go to the same set, so the model is never tested
    on an event it has already seen through another station.
    """
    eq = df[df[config.LABEL_COLUMN] == "earthquake_local"]
    noise = df[df[config.LABEL_COLUMN] == "noise"]
    if n_per_class is None:
        n_per_class = min(len(eq), len(noise))
    sub = pd.concat([
        eq.sample(n_per_class, random_state=seed),
        noise.sample(n_per_class, random_state=seed),
    ])
    groups = sub["source_id"].fillna(sub["trace_name"])

    r = config.SPLIT_RATIOS
    gss = GroupShuffleSplit(n_splits=1, test_size=r["test"], random_state=seed)
    trainval_idx, test_idx = next(gss.split(sub, groups=groups))
    trainval = sub.iloc[trainval_idx]
    val_share = r["validation"] / (r["train"] + r["validation"])
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_share, random_state=seed)
    tr_idx, va_idx = next(gss2.split(trainval, groups=groups.iloc[trainval_idx]))

    split = pd.Series("test", index=sub.index)
    split.loc[trainval.index[tr_idx]] = "train"
    split.loc[trainval.index[va_idx]] = "validation"

    out = sub.assign(
        label=sub[config.LABEL_COLUMN].map(config.LABEL_MAP),
        split=split,
    )
    return out


def load_split():
    """Read the saved split file (trace_name, label, split and a few metadata columns)."""
    return pd.read_csv(config.SPLIT_PATH, low_memory=False)


class FastReader:
    """Read waveforms straight from their byte position in merge.hdf5.

    Looking a trace up by name among 1.27 million entries costs ~30 ms; reading it at a
    known position is almost free. The positions come from trace_index.csv, built once
    by `python -m src.build_index`. Every STEAD trace is a contiguous float32 (6000, 3)
    block, so its bytes can be read directly with a memory map.
    """

    def __init__(self, hdf5_path=config.HDF5_PATH, index_path=config.INDEX_PATH):
        index = pd.read_csv(index_path)
        self.offsets = dict(zip(index["trace_name"], index["offset"]))
        self.mm = np.memmap(hdf5_path, dtype=np.uint8, mode="r")
        self.nbytes = config.N_SAMPLES * len(config.COMPONENTS) * 4

    def read(self, trace_name):
        off = self.offsets[trace_name]
        return (np.frombuffer(self.mm[off:off + self.nbytes], dtype="<f4")
                .reshape(config.N_SAMPLES, len(config.COMPONENTS)).copy())


def read_waveform(h5, trace_name):
    """Raw waveform of one trace as a float32 array of shape (6000, 3), components E, N, Z."""
    return np.asarray(h5["data"][trace_name], dtype=np.float32)


# Band-pass filter, designed once: 4th-order Butterworth, 1-45 Hz at 100 Hz sampling
_BANDPASS_SOS = butter(config.FILTER_ORDER, config.BANDPASS_HZ, btype="bandpass",
                       fs=config.SAMPLING_RATE, output="sos")


_TAPER = tukey(config.N_SAMPLES, 2 * config.TAPER_SECONDS * config.SAMPLING_RATE / config.N_SAMPLES)[:, None].astype(np.float32)


def apply_taper(x):
    """Same cosine taper on the first and last TAPER_SECONDS of a scaled trace, then scaled to [-1, 1] again.

    Applied to the output of preprocess, it gives exactly the same result as tapering before scaling,
    so it can be applied on the fly to the compact dataset. Used by Model 3 only.
    """
    x = np.asarray(x, dtype=np.float32) * _TAPER
    peak = np.abs(x).max()
    return x / peak if peak > 0 else x


def preprocess(wave, taper=False):
    """Turn a raw (6000, 3) waveform into a model input.

    1. Remove the mean of each component (the sensor offset carries no information)
    2. Band-pass filter 1-45 Hz: removes the ocean microseism (< 1 Hz), strong at real
       coastal stations but rare in STEAD, and high-frequency electronic noise. Local
       earthquakes are mostly between 1 and 20 Hz. The filter is applied forward and
       backward (zero phase), so it does not shift the P and S arrival times
    3. Divide by the largest absolute value over the three components, so every trace
       lies in [-1, 1]: the model learns the shape of the signal, not the station gain
    4. Only if taper=True (Model 3): same cosine taper on both edges of every trace, see apply_taper
    """
    wave = np.asarray(wave, dtype=np.float32)
    if wave.shape != (config.N_SAMPLES, len(config.COMPONENTS)):
        raise ValueError(f"Expected shape ({config.N_SAMPLES}, 3), got {wave.shape}")
    wave = wave - wave.mean(axis=0, keepdims=True)
    wave = sosfiltfilt(_BANDPASS_SOS, wave, axis=0).astype(np.float32)
    peak = np.abs(wave).max()
    wave = wave / peak if peak > 0 else wave
    return apply_taper(wave) if taper else wave


def load_batch(trace_names, h5=None):
    """Read and preprocess several traces. Returns an array of shape (n, 6000, 3)."""
    close = h5 is None
    h5 = h5 or h5py.File(config.HDF5_PATH, "r")
    try:
        return np.stack([preprocess(read_waveform(h5, n)) for n in trace_names])
    finally:
        if close:
            h5.close()
