"""Why do P and S picks fail? Diagnosis of Model 3 v3 picks on the 72,701 never-seen STEAD earthquakes.

Uses the saved predictions of src/unseen_eval.py (no new inference) and the analyst pick quality columns
of merge.csv (p_status / s_status: manual or automatic; p_weight / s_weight: pick quality, 0 to 1).

1. Failure type per case: correct (within 0.5 s), no pick (peak below 0.3), off by 0.5-2 s, off by more than 2 s,
   and the median residual (systematic bias).
2. Is the reference reliable? Correct rate by pick status and weight, at 0.5 s and 1 s tolerance.
3. Region or distance? Mediterranean earthquakes of STEAD are farther away (median 161 km vs 57 km), so the
   region effect is measured inside each distance bin.

Output: results/metrics/picking_diagnosis_{failure_types,reference_quality,region_vs_distance}.csv

Usage (from the project folder):
    python -m src.picking_diagnosis
"""
import numpy as np
import pandas as pd

from . import config

DIST = ([-1, 50, 150, 250, 1000], ["< 50", "50-150", "150-250", ">= 250"])


def _ok(x, ph, tol):
    t, p = x[f"true_{ph}"], x[f"pick_{ph}"]
    has = t >= 0
    return float((((p - t).abs() / config.SAMPLING_RATE <= tol) & (p >= 0) & has).sum() / max(has.sum(), 1))


def _failure(x, ph):
    t, p = x[f"true_{ph}"], x[f"pick_{ph}"]
    x = x[t >= 0]
    t, p = x[f"true_{ph}"], x[f"pick_{ph}"]
    r = (p - t).abs() / config.SAMPLING_RATE
    none = p < 0
    return {"traces": len(x), "correct_0.5s": (~none & (r <= 0.5)).mean(), "no_pick": none.mean(),
            "off_0.5_to_2s": (~none & (r > 0.5) & (r <= 2)).mean(), "off_over_2s": (~none & (r > 2)).mean(),
            "median_residual_s": ((p - t)[~none] / config.SAMPLING_RATE).median()}


def main():
    m = pd.read_csv(config.CSV_PATH, low_memory=False, usecols=["trace_name", "p_status", "p_weight", "s_status", "s_weight"])
    d = pd.read_csv(config.METRICS_DIR / "unseen_v3_predictions.csv").merge(m, on="trace_name", how="left")
    d["true_p"], d["true_s"] = d.true_p.fillna(-1), d.true_s.fillna(-1)
    d["distance"] = pd.cut(d.source_distance_km, DIST[0], labels=DIST[1])
    d["mediterranean"] = d.region.str.startswith("Mediterranean")

    rows = []
    for ph in ["p", "s"]:
        cases = [("all", d)] + [(f"distance {k}", g) for k, g in d.groupby("distance", observed=True)] + \
                [("Mediterranean", d[d.mediterranean]), ("M >= 5", d[d.source_magnitude >= 5])]
        rows += [{"phase": ph.upper(), "case": k, **_failure(g, ph)} for k, g in cases]
    fail = pd.DataFrame(rows).round(4)

    rows = []
    for ph in ["p", "s"]:
        status = d[f"{ph}_status"].replace("automatic", "autopicker")
        weight = pd.cut(d[f"{ph}_weight"], [-0.01, 0.5, 0.7, 0.9, 1.0], labels=["<= 0.5", "0.5-0.7", "0.7-0.9", "> 0.9"])
        for by, key in [("status", status), ("weight", weight)]:
            for k, g in d.groupby(key, observed=True):
                rows.append({"phase": ph.upper(), "by": by, "group": str(k), "traces": len(g),
                             "correct_0.5s": _ok(g, ph, 0.5), "correct_1s": _ok(g, ph, 1.0)})
    ref = pd.DataFrame(rows).round(4)

    rows = []
    for (dist, med), g in d.groupby(["distance", "mediterranean"], observed=True):
        rows.append({"distance_km": str(dist), "region": "Mediterranean" if med else "elsewhere", "traces": len(g),
                     **{f"{ph.upper()}_correct_{tol}s": _ok(g, ph, tol) for ph in ["p", "s"] for tol in (0.5, 1.0)}})
    reg = pd.DataFrame(rows).round(4)

    for name, df in [("failure_types", fail), ("reference_quality", ref), ("region_vs_distance", reg)]:
        df.to_csv(config.METRICS_DIR / f"picking_diagnosis_{name}.csv", index=False)
        print(df.to_string(index=False), "\n")
    print("median distance (km): Mediterranean", round(d[d.mediterranean].source_distance_km.median(), 1),
          "elsewhere", round(d[~d.mediterranean].source_distance_km.median(), 1))


if __name__ == "__main__":
    main()
