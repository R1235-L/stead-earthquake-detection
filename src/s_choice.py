"""Which S does the engine keep? Diagnosis of the large S errors and test of other choice rules (Ram, 2026-10-29).

The engine (src/monitor.py) slides the model over a recording; every detecting window votes for the times of its S
peaks; votes are grouped into clusters, and the S kept is the cluster with the MOST votes. With the regional model,
44 of the 53 S errors of 2 s or more on the test sets are LATE (median +3 s): the model often keeps a later, stronger
S energy. Question: in those cases, did an earlier cluster near the analyst's S exist, beaten on votes? If so, a
different choice rule (no retraining) could fix part of the errors; if not, the model must learn (more data).

Honest measurement: every recording is scored once with the app's engine (regional model, window every 1 s, pick
threshold 0.15) and ALL its S clusters after the P are saved. Rules are compared and chosen on the Cyprus train and
val earthquakes only (data/cyprus/{train,val}_meta.csv, never used to choose anything before for this model); the
chosen rule is then applied unchanged to the three test sets of src/cyprus_eval.py, collected in a separate file that
is not read before the choice.

Output: results/metrics/real/s_choice/
    s_clusters_tune.csv, s_clusters_test.csv   one row per recording, clusters as JSON
    s_choice_diagnosis.csv                      what the large errors are (tune set)
    s_choice_rules_tune.csv                     each rule on the tune set, by distance
    s_choice_rules_test.csv                     chosen rule vs current rule on the test sets

Usage (from the project folder):
    python -m src.s_choice --collect       (score the recordings, about 1 h on CPU)
    python -m src.s_choice --tune          (diagnosis and rules on the tune set)
    python -m src.s_choice --figure        (examples of large errors -> results/figures/s_choice_large_errors.png)
    python -m src.s_choice --test "rule"   (the chosen rule on the test sets)
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from obspy import UTCDateTime

from . import config, cyprus_eval, monitor
from .build_cyprus_dataset import waveform_file

RES = config.METRICS_DIR / "real" / "s_choice"
MODEL = "cnn_bilstm_phase_regional.pt"         # the app's model
N, FS = config.N_SAMPLES, config.SAMPLING_RATE
DISTANCES = [-1, 50, 100, 150, 1000]
DISTANCE_LABELS = ["< 50 km", "50-100 km", "100-150 km", ">= 150 km"]


def s_clusters(det, win, tp, next_p):
    """All S vote clusters after the P at tp (s in the record), with the engine's filters: list of dicts."""
    d = win[win.probability >= det.threshold]
    votes = [(t, h, o) for o, peaks in zip(d.offset_s, d.s_peaks) for t, h in peaks]
    cand = [v for v in votes if tp + 0.3 < v[0] <= tp + monitor.MAX_S_MINUS_P_S
            and (v[0] - tp <= monitor.LONG_S_MINUS_P_S or v[0] < next_p)]
    out = []
    for grp in monitor._clusters(cand):
        ts = float(np.median([g[0] for g in grp]))
        containing = int(((d.offset_s <= ts) & (d.offset_s + N / FS > ts)).sum())
        out.append({"t": round(ts, 3), "votes": len(grp), "containing": containing,
                    "passes": bool(len(grp) >= max(monitor.MIN_VOTES, monitor.MIN_VOTE_FRACTION * containing)),
                    "height": round(float(np.median([g[1] for g in grp])), 3)})
    return out


def _recordings(which):
    """(set, file, analyst P, analyst S or None, distance km, crop) for the tune or the test recordings."""
    if which == "test":
        return cyprus_eval.recordings()
    out = []
    for split in ("train", "val"):
        m = pd.read_csv(config.PROJECT_DIR / "data" / "cyprus" / f"{split}_meta.csv")
        for r in m.itertuples():
            out.append((f"Cyprus {split}", waveform_file(r.recording), r.p_time, r.s_time, r.distance_km, False))
    return out


def collect(which):
    det = monitor.Detector(MODEL)
    det.pick_threshold = cyprus_eval.PICK_THRESHOLD
    rows = []
    recs = _recordings(which)
    for k, (name, f, ap, as_, km, crop) in enumerate(recs, 1):
        tp_a = UTCDateTime(ap)
        try:
            A, t0 = cyprus_eval._read(f, tp_a if crop else None)
        except Exception as exc:
            print(f"skipped {f.name}: {exc}")
            continue
        if len(A) < N + 10 * FS:
            continue
        win, evs = det.run(A, t0, step_s=cyprus_eval.STEP_S)
        best = min(evs, key=lambda e: abs(UTCDateTime(e.p_time) - tp_a)) if evs else None
        found = best is not None and abs(UTCDateTime(best.p_time) - tp_a) <= cyprus_eval.MATCH_S
        r = {"set": name, "file": f.name, "distance_km": km, "analyst_p": tp_a - t0,
             "analyst_s": (UTCDateTime(as_) - t0) if isinstance(as_, str) else np.nan, "found": found,
             "model_p": np.nan, "engine_s": np.nan, "next_p": np.nan, "clusters": "[]"}
        if found:
            tp = UTCDateTime(best.p_time) - t0
            later = [UTCDateTime(e.p_time) - t0 for e in evs if UTCDateTime(e.p_time) - t0 > tp + monitor.MERGE_S]
            next_p = min(later) if later else np.inf
            r.update(model_p=tp, next_p=next_p, clusters=json.dumps(s_clusters(det, win, tp, next_p)),
                     engine_s=(UTCDateTime(best.s_time) - t0) if best.s_time else np.nan)
        rows.append(r)
        if k % 100 == 0:
            print(f"{which}: {k}/{len(recs)} recordings", flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / f"s_clusters_{which}.csv", index=False)


# ---- choice rules: clusters (list of dicts, time order) -> chosen S time or None ----
def _passing(c):
    return [x for x in c if x["passes"]]


def most_votes(c):
    p = _passing(c)
    if not p:
        return None
    best = p[0]
    for x in p[1:]:                     # first one wins a tie, as in monitor._s_for
        if x["votes"] > best["votes"]:
            best = x
    return best["t"]


def earliest(c, vote_fraction=0.0, min_height=0.0):
    """Earliest passing cluster with at least vote_fraction x the votes of the best one and min_height."""
    p = _passing(c)
    if not p:
        return None
    top = max(x["votes"] for x in p)
    ok = [x for x in p if x["votes"] >= vote_fraction * top and x["height"] >= min_height]
    return ok[0]["t"] if ok else most_votes(c)


def best_by(c, key):
    p = _passing(c)
    return max(p, key=key)["t"] if p else None


RULES = {"most votes (engine now)": most_votes}
for f in (0.0, 0.25, 0.5, 0.75):
    RULES[f"earliest with >= {f:g} x best votes"] = (lambda c, f=f: earliest(c, vote_fraction=f))
for h in (0.3, 0.5):
    RULES[f"earliest with height >= {h:g}"] = (lambda c, h=h: earliest(c, min_height=h))
RULES["highest peak"] = lambda c: best_by(c, lambda x: x["height"])
RULES["votes x height"] = lambda c: best_by(c, lambda x: x["votes"] * x["height"])


def oracle(d):
    """Upper bounds, NOT usable rules: the cluster closest to the analyst S (passing ones only, then any)."""
    def closest(c, s, passing):
        p = _passing(c) if passing else c
        return min(p, key=lambda x: abs(x["t"] - s))["t"] if p else None
    return {"ceiling: best passing cluster": lambda c, s: closest(c, s, True),
            "ceiling: best cluster, weak ones too": lambda c, s: closest(c, s, False)}


def _with_s(d):
    d = d[d.found & d.analyst_s.notna()].copy()
    d["c"] = [json.loads(x) for x in d.clusters]
    d["distance"] = pd.cut(d.distance_km, DISTANCES, labels=DISTANCE_LABELS)
    return d


def _scores(err):
    n = max(len(err), 1)
    e = err.dropna()
    return {"S analyst": len(err), "S within 0.5 s": round((e.abs() <= 0.5).sum() / n, 3),
            "S within 1 s": round((e.abs() <= 1).sum() / n, 3), "S off by 2 s or more": round((e.abs() >= 2).sum() / n, 3),
            "S missing": round(1 - len(e) / n, 3), "S median signed error (s)": round(e.median(), 3)}


def score_rules(d, rules):
    rows = []
    for name, rule in rules.items():
        err = pd.Series([(rule(c) - s) if rule(c) is not None else np.nan for c, s in zip(d.c, d.analyst_s)], index=d.index)
        groups = [("all sets", "all", d.index == d.index)]
        groups += [("all sets", x, d.distance == x) for x in DISTANCE_LABELS]
        for s in sorted(d.set.unique()):
            groups += [(s, "all", d.set == s)] + [(s, x, (d.set == s) & (d.distance == x)) for x in DISTANCE_LABELS]
        for group, dist, mask in groups:
            if mask.any():
                rows.append({"rule": name, "set": group, "distance": dist, **_scores(err[mask])})
    return pd.DataFrame(rows)


def diagnose(d):
    """For each large S error of the current rule: was there a cluster near the analyst S, and how strong?"""
    rows = []
    for r in d.itertuples():
        t = most_votes(r.c)
        if t is None or abs(t - r.analyst_s) < 2:
            continue
        near = [x for x in r.c if abs(x["t"] - r.analyst_s) <= 1.0]
        top = max(x["votes"] for x in _passing(r.c))
        kind = ("a passing cluster within 1 s of the analyst S" if any(x["passes"] for x in near) else
                "only a weak cluster (too few votes) within 1 s" if near else "no S cluster within 1 s")
        nb = max(near, key=lambda x: x["votes"]) if near else None
        rows.append({"set": r.set, "file": r.file, "distance_km": r.distance_km, "error_s": round(t - r.analyst_s, 2),
                     "kind": kind, "near_votes": nb["votes"] if nb else 0, "chosen_votes": top,
                     "near_vote_ratio": round(nb["votes"] / top, 2) if nb else 0.0,
                     "near_height": nb["height"] if nb else np.nan, "clusters": len(r.c)})
    return pd.DataFrame(rows)


def tune():
    d = _with_s(pd.read_csv(RES / "s_clusters_tune.csv"))
    same = np.isclose(d.engine_s, [most_votes(c) if most_votes(c) is not None else np.nan for c in d.c], equal_nan=True, atol=1e-3)
    print(f"tune set: {len(d)} arrivals with an analyst S; rule 'most votes' = engine for {same.mean():.1%} of them")
    diag = diagnose(d)
    diag.to_csv(RES / "s_choice_diagnosis.csv", index=False)
    print(f"\nlarge S errors (2 s or more) of the current rule: {len(diag)}, late {int((diag.error_s > 0).sum())}")
    print(pd.crosstab(diag.kind, pd.cut(diag.distance_km, DISTANCES, labels=DISTANCE_LABELS), margins=True))
    print("\nvotes of the cluster near the analyst S / votes of the chosen one:",
          diag[diag.near_votes > 0].near_vote_ratio.describe().round(2).to_dict())
    res = score_rules(d, RULES)
    ceil = []
    for name, f in oracle(d).items():
        err = pd.Series([(f(c, s) - s) if f(c, s) is not None else np.nan for c, s in zip(d.c, d.analyst_s)], index=d.index)
        ceil += [{"rule": name, "set": "all sets", "distance": "all", **_scores(err)}]
        ceil += [{"rule": name, "set": "all sets", "distance": x, **_scores(err[d.distance == x])} for x in DISTANCE_LABELS]
    res = pd.concat([res, pd.DataFrame(ceil)], ignore_index=True)
    res.to_csv(RES / "s_choice_rules_tune.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(res[res.set == "all sets"].to_string(index=False))


def figure(n=8):
    """Examples of large S errors (tune set): horizontal waveform, mean S probability, analyst S, engine S, clusters."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from obspy import read
    diag = pd.read_csv(RES / "s_choice_diagnosis.csv")
    tune_d = pd.read_csv(RES / "s_clusters_tune.csv").set_index("file")
    parts = []                          # a few of each kind, spread over distance
    for _, g in diag.sort_values("distance_km").groupby("kind"):
        parts.append(g.iloc[np.unique(np.linspace(0, len(g) - 1, min(len(g), max(1, n // 3))).astype(int))])
    pick = pd.concat(parts)
    det = monitor.Detector(MODEL)
    det.pick_threshold = cyprus_eval.PICK_THRESHOLD
    fig, axes = plt.subplots(len(pick), 1, figsize=(13, 2.6 * len(pick)), squeeze=False)
    for ax, r in zip(axes[:, 0], pick.itertuples()):
        t = tune_d.loc[r.file]
        f = waveform_file(r.file)
        A, t0 = cyprus_eval._read(f)
        curves = np.full((2, len(A)), np.nan)
        det.run(A, t0, step_s=cyprus_eval.STEP_S, mean_curves=curves)
        st = read(str(f)).merge(method=1, fill_value=0)
        tr = [x for x in st if x.stats.channel[-1] in "E2"][0].copy()
        tr.detrend("demean").filter("bandpass", freqmin=1, freqmax=10, zerophase=True)
        x0, x1 = t.model_p - 5, max(t.analyst_s, r.error_s + t.analyst_s) + 10
        tt = tr.times() + (tr.stats.starttime - t0)
        m = (tt >= x0) & (tt <= x1)
        ax.plot(tt[m], tr.data[m] / np.abs(tr.data[m]).max(), color="0.6", lw=0.6, label="horizontal, 1-10 Hz")
        ts = np.arange(len(A)) / FS
        k = (ts >= x0) & (ts <= x1)
        ax.plot(ts[k], curves[1, k], color="tab:blue", lw=1.4, label="mean S probability")
        ax.axvline(t.analyst_s, color="tab:green", lw=2, label="analyst S")
        ax.axvline(t.analyst_s + r.error_s, color="tab:red", lw=2, ls="--", label="engine S (most votes)")
        ax.axvline(t.model_p, color="k", lw=1, ls=":", label="P")
        for c in json.loads(t.clusters):
            if x0 <= c["t"] <= x1 and c["votes"] >= 3:
                ax.annotate(f"{c['votes']}", (c["t"], 1.02), ha="center", fontsize=8,
                            color="tab:red" if c["passes"] else "0.4")
        ax.set_xlim(x0, x1)
        ax.set_ylim(-1.05, 1.15)
        ax.set_title(f"{r.file} | {r.distance_km:.0f} km | engine S {r.error_s:+.1f} s | {r.kind}", fontsize=9)
    axes[0, 0].legend(loc="lower left", fontsize=7, ncol=5)
    axes[-1, 0].set_xlabel("seconds in the recording (numbers: votes of each S cluster, red = enough votes)")
    fig.tight_layout()
    out = config.FIGURES_DIR / "s_choice_large_errors.png"
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


def test(rule):
    d = _with_s(pd.read_csv(RES / "s_clusters_test.csv"))
    res = score_rules(d, {"most votes (engine now)": most_votes, rule: RULES[rule]})
    res.to_csv(RES / "s_choice_rules_test.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(res.to_string(index=False))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    if "--collect" in sys.argv:
        collect("tune")
        collect("test")
    if "--tune" in sys.argv:
        tune()
    if "--figure" in sys.argv:
        figure()
    if "--test" in sys.argv:
        test(sys.argv[sys.argv.index("--test") + 1])
