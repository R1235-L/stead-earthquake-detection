"""Saturated (clipped) recordings: the digitiser reached its limit and the signal is stuck at one value.

A real ground motion never stays at exactly the same value for a tenth of a second while the signal is strong. A run of
MIN_RUN_S (and at least MIN_RUN_SAMPLES) of identical consecutive samples, at an amplitude above MIN_LEVEL of the
component's peak, is a clipped segment. Recordings whose integer counts stay below MIN_PEAK_COUNTS are skipped: at such
low values identical neighbours are only rounding (first version, 2 samples at
20 Hz, flagged 9 small earthquakes at GE.CSS, counts between -29 and 181). Found on 2025-11-12 at CQ.NATA, 15 km from an
M5.3: square plateaus on Z and E at 83-84% of the peak (the peak includes overshoots at the jumps), 70 to 227 samples
long, values up to 17 million counts. With these rules: NATA flagged, 0 flags on the 1,611 recordings of the analyst
evaluation (src/analyst_eval.py, M 2.2 to 5.3).
Close to a strong earthquake the P is still timed (it arrives before the saturation), but times inside clipped parts,
especially S, are unreliable; STEAD has almost no clipped recordings, so the model never learnt them.
"""
import numpy as np

MIN_RUN_S = 0.1
MIN_RUN_SAMPLES = 10
MIN_LEVEL = 0.5
MIN_PEAK_COUNTS = 1000


def segments(st):
    """Clipped segments of an ObsPy stream: list of (start, end, component), UTCDateTime, merged per component."""
    out = []
    for tr in st:
        x = np.ma.filled(tr.data.astype(np.float64), np.nan) if np.ma.isMaskedArray(tr.data) else tr.data.astype(np.float64)
        if len(x) < 3:
            continue
        x = x - np.nanmedian(x)
        peak = np.nanmax(np.abs(x))
        if not np.isfinite(peak) or peak == 0:
            continue
        if np.issubdtype(tr.data.dtype, np.integer) and peak < MIN_PEAK_COUNTS:
            continue
        same = np.diff(x) == 0                                   # sample equal to the next one
        strong = np.abs(x[:-1]) >= MIN_LEVEL * peak
        flag = (same & strong).astype(np.int8)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], flag, [0]])))
        min_run = max(MIN_RUN_SAMPLES, int(round(MIN_RUN_S * tr.stats.sampling_rate)))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a + 1 >= min_run:
                out.append((tr.stats.starttime + a * tr.stats.delta, tr.stats.starttime + (b + 1) * tr.stats.delta,
                            tr.stats.channel[-1]))
    return sorted(out, key=lambda s: s[0])


def overlaps(segs, t0, t1):
    """True if a clipped segment overlaps the time span t0 to t1 (UTCDateTime)."""
    return any(a < t1 and b > t0 for a, b, _ in segs)
