"""Create the train/validation/test split file used by all three models.

Steps:
1. Remove the traces flagged as defective by the quality audit (trace_audit.csv):
   identical components (E = N = Z), dead components, all-zero or non-finite values
2. Draw a balanced subset of 100,000 earthquakes and 100,000 noise traces
3. Split it 80/10/10, grouped by earthquake (source_id)

The output file is the single source of truth for the split. It is small (a few MB),
so it can be uploaded to Kaggle alongside the notebooks.

Usage (from the project folder, after `python -m src.audit_traces`):
    python -m src.make_split
"""
import pandas as pd

from . import config
from .data import build_split, load_metadata

KEEP = [
    "trace_name", "label", "split", "trace_category", "source_id",
    "source_magnitude", "source_distance_km", "source_depth_km",
    "p_arrival_sample", "s_arrival_sample", "receiver_type", "network_code",
]
DEFECT_FLAGS = ["flag_nonfinite", "flag_all_zero", "flag_dead_component", "flag_identical"]


def main():
    df = load_metadata()
    audit = pd.read_csv(config.AUDIT_PATH, usecols=["trace_name"] + DEFECT_FLAGS)
    defective = set(audit.loc[audit[DEFECT_FLAGS].any(axis=1), "trace_name"])

    clean = df[~df["trace_name"].isin(defective)]
    summary = pd.DataFrame({
        "before cleaning": df[config.LABEL_COLUMN].value_counts(),
        "removed": df.loc[df["trace_name"].isin(defective), config.LABEL_COLUMN].value_counts(),
        "after cleaning": clean[config.LABEL_COLUMN].value_counts(),
    }).fillna(0).astype(int)
    summary.loc["total"] = summary.sum()
    print("Data cleaning:\n", summary, "\n")
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.METRICS_DIR / "data_cleaning_summary.csv")

    split = build_split(clean)[KEEP]
    assert not split["trace_name"].isin(defective).any()
    config.SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(config.SPLIT_PATH, index=False)

    print(f"Saved {len(split):,} traces to {config.SPLIT_PATH}")
    print(split.groupby("split")["label"].agg(traces="size", earthquakes="sum")
          .assign(noise=lambda t: t.traces - t.earthquakes,
                  ratio=lambda t: (t.traces / len(split) * 100).round(1))
          .reindex(["train", "validation", "test"]))
    events = {s: set(g["source_id"].dropna()) for s, g in split.groupby("split")}
    shared = (len(events["train"] & events["test"]) + len(events["train"] & events["validation"])
              + len(events["validation"] & events["test"]))
    print(f"Earthquakes shared between sets: {shared}")
    print(f"Defective traces in the split: 0 (checked)")


if __name__ == "__main__":
    main()
