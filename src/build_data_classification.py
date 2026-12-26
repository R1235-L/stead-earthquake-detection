"""Classify every STEAD trace (1,265,657) by its role for the models, one CSV per group plus an Excel summary.

Groups (each trace in exactly one):
- TRAIN: used to train the models (split_v3, split = train).
- VALIDATION: used during training to stop it at the best epoch (split_v3, split = validation): not learned
  from, but it influenced the model.
- TEST: never seen in training; the official evaluation set (split_v3, split = test).
- UNSEEN: clean traces left out of split_v3 (the 50/50 balance kept only 214,443 of the 1,029,449 clean
  earthquakes); never used at all; available for extra tests.
- EXCLUDED: defective traces removed by the quality audit (trace_audit.csv), never used.

Column label: the target of the binary classification, built from trace_category with the same rule as
config.LABEL_MAP (earthquake_local -> 1, noise -> 0).

Extra column event_seen_in_training: True when the trace's earthquake (source_id) also has a recording, at
another station, in TRAIN or VALIDATION. For a strictly new test, keep the rows where it is False.

Output: data/classification/{train,validation,test,unseen,excluded}.csv (each opens in Excel) and
data/classification/STEAD_data_classification.xlsx (summary).

Usage (from the project folder):
    python -m src.build_data_classification
"""
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import config

OUT = config.PROJECT_DIR / "data" / "classification"
GROUPS = [("TRAIN", "train", "Used to train the models", "2563EB"),
          ("VALIDATION", "validation", "Used during training to choose when to stop (seen indirectly)", "7C3AED"),
          ("TEST", "test", "Never seen in training: official evaluation of the models", "16A34A"),
          ("UNSEEN", "unseen", "Clean, never used at all: available for extra tests", "0D9488"),
          ("EXCLUDED", "excluded", "Defective, removed by the quality audit, never used", "DC2626")]
COLS = ["trace_name", "group", "trace_category", "label", "event_seen_in_training", "defect", "source_id",
        "source_magnitude", "source_distance_km", "source_depth_km", "snr_db_mean", "p_arrival_sample",
        "s_arrival_sample", "network_code", "receiver_code", "receiver_type", "trace_start_time"]


def _snr_mean(s):
    """snr_db is stored as text like '[56.8 55.4 57.1]' (one value per component); empty for noise."""
    try:
        v = [float(x) for x in str(s).strip("[]").split()]
        return round(float(np.mean(v)), 1) if v else np.nan
    except ValueError:
        return np.nan


def main():
    meta = pd.read_csv(config.CSV_PATH, low_memory=False, usecols=[
        "trace_name", "trace_category", "source_id", "source_magnitude", "source_distance_km", "source_depth_km",
        "snr_db", "p_arrival_sample", "s_arrival_sample", "network_code", "receiver_code", "receiver_type", "trace_start_time"])
    audit = pd.read_csv(config.PROJECT_DIR / "data" / "STEAD" / "trace_audit.csv",
                        usecols=["trace_name", "flag_nonfinite", "flag_all_zero", "flag_dead_component", "flag_identical"])
    split = pd.read_csv(config.SPLIT_PATH, usecols=["trace_name", "split"])

    # One row per trace of merge.csv, with its audit flags and its split set (empty when not in split_v3)
    df = meta.merge(audit, on="trace_name", how="left").merge(split, on="trace_name", how="left")

    # Label rule: the output column trace_category becomes the target of the binary classification,
    # earthquake_local -> 1, noise -> 0. It is the same rule as config.LABEL_MAP, which src/data.py
    # (build_split) applies with .map to create the label column of split_v3.csv. Here it is written as
    # a test: (trace_category == "earthquake_local") is True for an earthquake and False for noise,
    # and .astype(int) turns True into 1 and False into 0.
    df["label"] = (df.trace_category == "earthquake_local").astype(int)

    # Defect found by the quality audit, as text; empty for a clean trace
    df["defect"] = np.select([df.flag_nonfinite, df.flag_all_zero, df.flag_dead_component, df.flag_identical],
                             ["non-finite values", "all zero", "dead component", "identical components"], default="")
    bad = df.defect != ""
    # Group: EXCLUDED if defective, else the split_v3 set (TRAIN, VALIDATION, TEST), else UNSEEN
    df["group"] = np.where(bad, "EXCLUDED", np.where(df.split.notna(), df.split.str.upper(), "UNSEEN"))
    # Earthquakes (source_id) that have at least one recording in TRAIN or VALIDATION
    seen = set(df.loc[df.group.isin(["TRAIN", "VALIDATION"]) & (df.label == 1), "source_id"].dropna())
    df["event_seen_in_training"] = np.where(df.label == 1, df.source_id.isin(seen), False)
    df["snr_db_mean"] = df.snr_db.map(_snr_mean)
    # Every trace is in exactly one group, and none is lost
    assert df.group.isin([g for g, *_ in GROUPS]).all() and len(df) == len(meta)

    OUT.mkdir(parents=True, exist_ok=True)
    for g, fname, *_ in GROUPS:
        df.loc[df.group == g, COLS].to_csv(OUT / f"{fname}.csv", index=False)

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = "STEAD: every trace classified by its role for the models"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = f"{len(df):,} traces in merge.csv / merge.hdf5. Each trace is in exactly one group. One CSV per group in data/classification/."
    head = ["Group", "Meaning", "Traces", "Earthquakes (label 1)", "Noise (label 0)", "Earthquakes from an event seen in training", "File"]
    for j, h in enumerate(head, 1):
        c = ws.cell(row=4, column=j, value=h)
        c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F2937")
        c.alignment = Alignment(wrap_text=True, vertical="center")
    r = 5
    for g, fname, meaning, color in GROUPS:
        sub = df[df.group == g]
        eq = sub[sub.label == 1]
        vals = [g, meaning, len(sub), len(eq), int((sub.label == 0).sum()),
                int(eq.event_seen_in_training.sum()) if g in ("TEST", "UNSEEN") else "-", f"data/classification/{fname}.csv"]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=r, column=j, value=v)
            if j == 1:
                c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor=color)
        r += 1
    ws.cell(row=r, column=1, value="TOTAL").font = Font(bold=True)
    ws.cell(row=r, column=3, value=len(df)).font = Font(bold=True)
    ws.cell(row=r, column=4, value=int(df.label.sum())).font = Font(bold=True)
    ws.cell(row=r, column=5, value=int((df.label == 0).sum())).font = Font(bold=True)
    r += 2
    ex = df[df.group == "EXCLUDED"]
    ws.cell(row=r, column=1, value="Why traces were excluded").font = Font(bold=True)
    for d, n in ex.defect.value_counts().items():
        r += 1
        ws.cell(row=r, column=1, value=d)
        ws.cell(row=r, column=3, value=int(n))
    r += 2
    notes = [
        "Data the models learned from: TRAIN (and VALIDATION, used to decide when to stop training).",
        "Data the models never saw: TEST (official evaluation, balanced earthquakes / noise) and UNSEEN (earthquakes only).",
        "For a strictly new test, take TEST or UNSEEN rows where event_seen_in_training is False: the earthquake itself was never seen.",
        "UNSEEN has no noise: all clean noise traces were used in TRAIN, VALIDATION and TEST.",
        "The waveform (input, 6,000 x 3 values) of any trace: merge.hdf5 under its trace_name; python -m src.export_trace <trace_name>.",
    ]
    ws.cell(row=r, column=1, value="How to use").font = Font(bold=True)
    for t in notes:
        r += 1
        ws.cell(row=r, column=1, value=t)
    for j, w in enumerate([14, 58, 12, 20, 16, 26, 34], 1):
        ws.column_dimensions[get_column_letter(j)].width = w

    ws = wb.create_sheet("By_magnitude_distance")
    ws["A1"] = "Earthquakes per group, by magnitude and distance"
    ws["A1"].font = Font(bold=True, size=13)
    eqs = df[df.label == 1].copy()
    eqs["magnitude"] = pd.cut(eqs.source_magnitude, [-10, 1, 2, 3, 4, 5, 10], labels=["< 1", "1-2", "2-3", "3-4", "4-5", ">= 5"])
    eqs["distance"] = pd.cut(eqs.source_distance_km, [-1, 50, 100, 150, 250, 1000], labels=["< 50 km", "50-100", "100-150", "150-250", ">= 250"])
    row = 3
    for col in ["magnitude", "distance"]:
        t = pd.crosstab(eqs[col], eqs.group).reindex(columns=[g for g, *_ in GROUPS], fill_value=0)
        ws.cell(row=row, column=1, value=col).font = Font(bold=True)
        for j, g in enumerate(t.columns, 2):
            ws.cell(row=row, column=j, value=g).font = Font(bold=True)
        for idx, vals in t.iterrows():
            row += 1
            ws.cell(row=row, column=1, value=str(idx))
            for j, v in enumerate(vals, 2):
                ws.cell(row=row, column=j, value=int(v))
        row += 2
    for j, w in enumerate([14, 12, 12, 12, 12, 12], 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    wb.save(OUT / "STEAD_data_classification.xlsx")

    print(df.group.value_counts().reindex([g for g, *_ in GROUPS]).to_string())
    print("TEST earthquakes from an event seen in training:", int(df[(df.group == "TEST") & (df.label == 1)].event_seen_in_training.sum()))
    print("UNSEEN earthquakes from an event seen in training:", int(df[df.group == "UNSEEN"].event_seen_in_training.sum()),
          "of", int((df.group == "UNSEEN").sum()))
    print("saved", OUT)


if __name__ == "__main__":
    main()
