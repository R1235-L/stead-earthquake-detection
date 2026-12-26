"""Picking improvement, step 3: does voting across sliding windows (the app's engine) improve P and S times?

The app does not use one 60 s window: the window slides every 5 s (every 1 s for short records), each
detecting window votes for its P and S peak times, and votes closer than CLUSTER_S (0.5 s) are grouped; a
group needs MIN_VOTES (3) votes. The per-trace errors of distant picks are spread both ways (median residual
0 s, src/picking_diagnosis.py), so a median of votes should help, but votes spread over more than 0.5 s may
also be split into groups too small to count.

Test records built from STEAD only (no download): 30 s of real noise, the earthquake trace (edges cut,
see build_record), 30 s of noise (117 s). The noise traces come from TEST (never seen in training) and are scaled, per component, to
the RMS of the earthquake trace before its P arrival. 1,500 never-seen earthquakes: 500 random, 500 at
150 km or more, 500 Mediterranean.

Compared, on the same records, with the analyst picks (correct within 0.5 s):
- single window: the 60 s earthquake trace alone (src/pick_threshold_eval.py peaks, threshold 0.3);
- engine with the app settings (step 5 s and step 1 s, cluster 0.5 s, pick threshold 0.3);
- the engine before the two fixes of 2026-10-17 found by this test: S was searched only up to 30 s after P
  (22.9% of the earthquakes at 150 km or more have S - P above 30 s, so their S could never be timed), and an
  event was dropped when its P was within 1 s of its OWN S (every earthquake within about 8 km, 8% of STEAD);
- engine variant: pick threshold 0.15 inside the vote.
  A first run showed that a wider vote grouping (cluster 1.0 s instead of 0.5 s) changes nothing.
Diagnostic columns per trace: windows containing the true P, those detecting (>= 0.5), and P votes within 0.5 s.

Output: results/metrics/vote_eval.csv (one row per trace and setting), results/metrics/vote_eval_summary.csv

Usage (from the project folder):
    python -m src.vote_eval
"""
import time

import numpy as np
import pandas as pd
from obspy import UTCDateTime

from . import config, monitor
from .data import FastReader

N_PER_GROUP = 500
NOISE_S = 30
CROP_S, CROSSFADE_S = 1.5, 0.5
TOL_S = 0.5
FS = config.SAMPLING_RATE
CROP, XF = int(CROP_S * FS), int(CROSSFADE_S * FS)
RECORD_OFFSET_S = NOISE_S          # the cropped earthquake trace starts 30 s into the record
T0 = UTCDateTime(2000, 1, 1)
SETTINGS = [  # name, step (s), pick threshold inside the vote, longest S - P searched (s)
    ("engine before 2026-10-17 fixes, step 5 s", 5, 0.3, 30),
    ("engine step 5 s (app)", 5, 0.3, 45),
    ("engine step 1 s (app, short records)", 1, 0.3, 45),
    ("engine step 1 s, threshold 0.15", 1, 0.15, 45),
]


_new_drop = monitor._drop_s_as_p


def _old_drop(events):
    """The engine's rule before the 2026-10-17 fix: an event whose P is within 1 s of ANY S, its own included."""
    s_times = [pd.Timestamp(e.s_time) for e in events if e.s_time]
    return [e for e in events if not any(abs((pd.Timestamp(e.p_time) - t).total_seconds()) <= 1.0 for t in s_times)]


def build_record(eq, noise_a, noise_b, p):
    """noise (30 s) + earthquake + noise (30 s), as one continuous record.

    STEAD earthquake traces have tapered edges (amplitude near 0 at both ends, over about 1.2 s): glued as is,
    they would put an artificial dip inside the sliding windows. The first and last CROP_S of the trace are
    cut, and each junction is a CROSSFADE_S linear blend. Noise is scaled, per component, to the RMS of the
    earthquake trace before its P arrival. The earthquake sample k sits at RECORD_OFFSET_S + (k - CROP) / FS.
    """
    body = eq[CROP:-CROP]
    pre = eq[CROP:max(p - 50, CROP + 100)]
    seg = []
    for nz in (noise_a, noise_b):
        nz = nz[:NOISE_S * FS + XF] - nz[:NOISE_S * FS + XF].mean(axis=0)
        seg.append(nz * (pre.std(axis=0) / np.maximum(nz.std(axis=0), 1e-12)) + body.mean(axis=0))
    ramp = np.linspace(0, 1, XF)[:, None]
    a, b = seg
    return np.concatenate([a[:-XF], a[-XF:] * (1 - ramp) + body[:XF] * ramp, body[XF:-XF],
                           body[-XF:] * (1 - ramp) + b[:XF] * ramp, b[XF:]]).astype(np.float32)


def _match(events, true_p, true_s):
    """Event whose P is closest to the true P; its P and S errors (s), and the number of other events."""
    if not events:
        return np.nan, np.nan, 0, 0
    tp = np.array([UTCDateTime(e.p_time) - T0 for e in events])
    k = int(np.argmin(np.abs(tp - true_p)))
    e = events[k]
    ep = tp[k] - true_p
    es = (UTCDateTime(e.s_time) - T0 - true_s) if (e.s_time and true_s is not None) else np.nan
    return ep, es, 1, len(events) - 1


def main():
    pk = pd.read_csv(config.METRICS_DIR / "pick_peaks_v3.csv")
    pk = pk[pk.true_p.notna() & pk.true_s.notna()]
    rng = np.random.default_rng(config.SEED)
    groups = {"random": pk.sample(N_PER_GROUP, random_state=config.SEED),
              ">= 150 km": pk[pk.source_distance_km >= 150].sample(N_PER_GROUP, random_state=config.SEED),
              "Mediterranean": pk[pk.region.str.startswith("Mediterranean")].sample(N_PER_GROUP, random_state=config.SEED)}
    noise = pd.read_csv(config.PROJECT_DIR / "data" / "classification" / "test.csv", usecols=["trace_name", "label", "receiver_type"])
    noise = noise[(noise.label == 0) & (noise.receiver_type != "HN")].trace_name.values   # seismometer noise only

    reader = FastReader()
    det = monitor.Detector()
    det.pick_threshold = min(s[2] for s in SETTINGS)        # keep every peak; higher thresholds filter later
    rows = []
    t_start = time.time()
    total = sum(len(g) for g in groups.values())
    done = 0
    for gname, g in groups.items():
        for r in g.itertuples():
            eq = reader.read(r.trace_name)
            a, b = (reader.read(n) for n in rng.choice(noise, 2, replace=False))
            rec = build_record(eq, a, b, int(r.true_p))
            true_p = RECORD_OFFSET_S + (r.true_p - CROP) / FS
            true_s = RECORD_OFFSET_S + (r.true_s - CROP) / FS
            win1 = det.score(rec, step_s=1)
            base = {"trace_name": r.trace_name, "group": gname, "distance_km": r.source_distance_km,
                    "magnitude": r.source_magnitude}
            # single window: the earthquake trace alone, current threshold 0.3
            sp = (r.p_sample - r.true_p) / FS if r.p_peak >= 0.3 else np.nan
            ss = (r.s_sample - r.true_s) / FS if r.s_peak >= 0.3 else np.nan
            rows.append({**base, "setting": "single window (60 s trace)", "p_err": sp, "s_err": ss, "extra_events": 0})
            for name, step, thr, max_sp in SETTINGS:
                w = win1[np.isclose(win1.offset_s % step, 0)] if step > 1 else win1
                w = w.assign(p_peaks=[[v for v in x if v[1] >= thr] for x in w.p_peaks],
                             s_peaks=[[v for v in x if v[1] >= thr] for x in w.s_peaks])
                monitor.MAX_S_MINUS_P_S = max_sp
                monitor._drop_s_as_p = _old_drop if max_sp == 30 else _new_drop
                ev = det.events(w, T0)
                ep, es, _, extra = _match(ev, true_p, true_s)
                cont = w[(w.offset_s <= true_p) & (w.offset_s + 60 > true_p)]
                detc = cont[cont.probability >= det.threshold]
                votes = sum(any(abs(t - true_p) <= TOL_S for t, _ in pk_) for pk_ in detc.p_peaks)
                rows.append({**base, "setting": name, "p_err": ep, "s_err": es, "extra_events": extra,
                             "windows_with_p": len(cont), "windows_detecting": len(detc), "p_votes_near_true": votes})
            monitor.MAX_S_MINUS_P_S, monitor._drop_s_as_p = 45.0, _new_drop
            done += 1
            if done % 100 == 0 or done == total:
                el = time.time() - t_start
                print(f"  {done:,}/{total:,}  {el / 60:.1f} min, about {el / done * (total - done) / 60:.1f} min left", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(config.METRICS_DIR / "vote_eval.csv", index=False)
    summ = []
    order = ["single window (60 s trace)"] + [s[0] for s in SETTINGS]
    for (gname, setting), x in d.groupby(["group", "setting"]):
        pe, se = x.p_err.abs(), x.s_err.abs()
        summ.append({"group": gname, "setting": setting, "traces": len(x),
                     "P_correct_0.5s": (pe <= TOL_S).mean(), "P_correct_1s": (pe <= 1).mean(), "P_missing": pe.isna().mean(),
                     "S_correct_0.5s": (se <= TOL_S).mean(), "S_correct_1s": (se <= 1).mean(), "S_missing": se.isna().mean(),
                     "P_median_abs_err_s": pe.median(), "S_median_abs_err_s": se.median(),
                     "extra_events_per_record": x.extra_events.mean(),
                     "P_missing_no_detecting_window": (pe.isna() & (x.windows_detecting == 0)).mean() if "windows_detecting" in x else np.nan,
                     "P_missing_too_few_votes": (pe.isna() & (x.windows_detecting > 0)).mean() if "windows_detecting" in x else np.nan})
    s = pd.DataFrame(summ)
    s["order"] = s.setting.map(order.index)
    s = s.sort_values(["group", "order"]).drop(columns="order").round(4)
    s.to_csv(config.METRICS_DIR / "vote_eval_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
