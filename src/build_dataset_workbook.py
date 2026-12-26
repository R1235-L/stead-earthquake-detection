"""Build an Excel workbook that documents the STEAD dataset.

Excel cannot open merge.csv directly: it has 1,265,657 rows and Excel stops at 1,048,576.
This script produces a readable summary instead: data dictionary, model input/output,
class balance, split plan and a random sample of rows.

Usage (from the project folder):
    python -m src.build_dataset_workbook
"""
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import config
from .data import load_metadata, load_split

OUT_PATH = config.PROJECT_DIR / "docs" / "STEAD_dataset_overview.xlsx"
SEED = config.SEED
N_PER_CLASS = config.N_PER_CLASS
SPLIT = config.SPLIT_RATIOS

# (group, description, role)
COLUMNS = {
    "network_code": ("Station", "Seismic network code (e.g. TA, CI)", "Not used"),
    "receiver_code": ("Station", "Station code", "Not used"),
    "receiver_type": ("Station", "Instrument / channel type (e.g. HH, BH, EH)", "Not used"),
    "receiver_latitude": ("Station", "Station latitude (degrees)", "Not used"),
    "receiver_longitude": ("Station", "Station longitude (degrees)", "Not used"),
    "receiver_elevation_m": ("Station", "Station elevation (m)", "Not used"),
    "p_arrival_sample": ("Phase", "Sample index (0-5999) of the P-wave arrival", "LEAKAGE - never an input"),
    "p_status": ("Phase", "How the P arrival was picked: manual, autopicker, automatic", "LEAKAGE - never an input"),
    "p_weight": ("Phase", "Confidence weight of the P pick", "LEAKAGE - never an input"),
    "p_travel_sec": ("Phase", "P-wave travel time from source to station (s)", "LEAKAGE - never an input"),
    "s_arrival_sample": ("Phase", "Sample index (0-5999) of the S-wave arrival", "LEAKAGE - never an input"),
    "s_status": ("Phase", "How the S arrival was picked", "LEAKAGE - never an input"),
    "s_weight": ("Phase", "Confidence weight of the S pick", "LEAKAGE - never an input"),
    "source_id": ("Source", "Earthquake identifier, shared by all traces of the same event", "Split grouping key"),
    "source_origin_time": ("Source", "Earthquake origin time (UTC)", "LEAKAGE - never an input"),
    "source_origin_uncertainty_sec": ("Source", "Uncertainty on origin time (s)", "LEAKAGE - never an input"),
    "source_latitude": ("Source", "Epicenter latitude (degrees)", "LEAKAGE - never an input"),
    "source_longitude": ("Source", "Epicenter longitude (degrees)", "LEAKAGE - never an input"),
    "source_error_sec": ("Source", "Location residual error (s)", "LEAKAGE - never an input"),
    "source_gap_deg": ("Source", "Azimuthal gap of the station network (degrees)", "LEAKAGE - never an input"),
    "source_horizontal_uncertainty_km": ("Source", "Horizontal location uncertainty (km)", "LEAKAGE - never an input"),
    "source_depth_km": ("Source", "Hypocenter depth (km)", "LEAKAGE - never an input"),
    "source_depth_uncertainty_km": ("Source", "Depth uncertainty (km)", "LEAKAGE - never an input"),
    "source_magnitude": ("Source", "Earthquake magnitude", "LEAKAGE - never an input"),
    "source_magnitude_type": ("Source", "Magnitude scale: ml, md, mb, mw...", "LEAKAGE - never an input"),
    "source_magnitude_author": ("Source", "Agency that computed the magnitude", "LEAKAGE - never an input"),
    "source_mechanism_strike_dip_rake": ("Source", "Focal mechanism (strike, dip, rake)", "LEAKAGE - never an input"),
    "source_distance_deg": ("Path", "Epicentral distance (degrees)", "LEAKAGE - never an input"),
    "source_distance_km": ("Path", "Epicentral distance (km)", "LEAKAGE - never an input"),
    "back_azimuth_deg": ("Path", "Direction from station to source (degrees); some values are known to be wrong", "LEAKAGE - never an input"),
    "snr_db": ("Quality", "Signal-to-noise ratio per component E, N, Z (dB), stored as text", "LEAKAGE - never an input"),
    "coda_end_sample": ("Phase", "Sample index where the earthquake signal ends, stored as text [[x]]", "LEAKAGE - never an input"),
    "trace_start_time": ("Trace", "Start time of the 60 s window (UTC)", "Not used"),
    "trace_category": ("Trace", "earthquake_local or noise", "OUTPUT (label y)"),
    "trace_name": ("Trace", "Unique trace ID, key to read the waveform in merge.hdf5. Ends with _EV (earthquake) or _NO (noise)", "Key to the INPUT - suffix leaks the label"),
}


def style_sheet(ws, widths=None):
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    for i, col in enumerate(ws.columns, start=1):
        letter = get_column_letter(i)
        if widths and i - 1 < len(widths):
            ws.column_dimensions[letter].width = widths[i - 1]
        else:
            longest = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[letter].width = min(max(12, longest + 2), 60)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)


def color_roles(ws, role_col):
    fills = {
        "OUTPUT": "C6EFCE",
        "LEAKAGE": "FFC7CE",
        "Key": "FFEB9C",
        "Split": "DDEBF7",
    }
    for row in ws.iter_rows(min_row=2):
        role = str(row[role_col].value)
        for prefix, color in fills.items():
            if role.startswith(prefix):
                for cell in row:
                    cell.fill = PatternFill("solid", fgColor=color)


def main():
    df = load_metadata()
    eq = df[df["trace_category"] == "earthquake_local"]
    noise = df[df["trace_category"] == "noise"]

    # Data dictionary
    rows = []
    for col in df.columns:
        group, desc, role = COLUMNS[col]
        example = eq[col].dropna().iloc[0] if eq[col].notna().any() else ""
        rows.append({
            "Column": col,
            "Group": group,
            "Description": desc,
            "Type": str(df[col].dtype),
            "Example (earthquake)": str(example),
            "% missing (earthquake)": round(eq[col].isna().mean() * 100, 1),
            "% missing (noise)": round(noise[col].isna().mean() * 100, 1),
            "Role in the model": role,
        })
    dictionary = pd.DataFrame(rows)

    # Model input / output
    io = pd.DataFrame([
        ("Task", "Binary classification: does this 60 s window contain an earthquake signal?"),
        ("Input (X)", "Waveform read from merge.hdf5 using trace_name. Shape (6000, 3): 60 s x 100 Hz, components E, N, Z. Normalized per trace."),
        ("Input source column", "trace_name (key only, the waveform itself is in the HDF5 file, not in the CSV)"),
        ("Output (y)", "Probability between 0 and 1 that the window contains an earthquake"),
        ("Output source column", "trace_category"),
        ("Label encoding", "earthquake_local -> 1, noise -> 0"),
        ("Decision threshold", "0.5 by default (tuned later on the validation set)"),
        ("Remark if probability >= threshold", "High probability of earthquake occurrence"),
        ("Remark if probability < threshold", "Low probability of earthquake occurrence"),
        ("Why metadata is never an input", "For noise traces, every source_*, p_*, s_*, snr_db and coda_end_sample value is 100% missing. "
                                          "Using any of them would let the model read the answer from the missing values instead of the waveform. "
                                          "The trace_name suffix (_EV / _NO) leaks the label the same way."),
        ("Why accuracy alone is misleading", "The full dataset is 81.4% earthquakes: a model that always answers 'earthquake' gets 81.4% accuracy. "
                                            "We therefore balance the classes and report precision, recall, F1, ROC-AUC and PR-AUC."),
    ], columns=["Item", "Value"])

    # Class balance
    counts = df["trace_category"].value_counts()
    balance = pd.DataFrame({
        "Class": counts.index,
        "Label": [1 if c == "earthquake_local" else 0 for c in counts.index],
        "Traces": counts.values,
        "Share (%)": (counts.values / len(df) * 100).round(2),
    })
    balance.loc[len(balance)] = ["TOTAL", "", len(df), 100.0]

    # Split plan: balanced subset, split by earthquake so one event never spans two sets
    sub = load_split()
    parts = {name: sub[sub["split"] == name] for name in ["train", "validation", "test"]}

    split_rows = []
    for name, part in parts.items():
        n_eq = (part["trace_category"] == "earthquake_local").sum()
        split_rows.append({
            "Set": name,
            "Target ratio": f"{SPLIT[name]:.0%}",
            "Actual ratio": f"{len(part) / len(sub):.1%}",
            "Traces": len(part),
            "Earthquakes (1)": n_eq,
            "Noise (0)": len(part) - n_eq,
            "% earthquakes": round(n_eq / len(part) * 100, 1),
            "Role": {"train": "The model learns from it",
                     "validation": "Tune the model and the threshold, early stopping",
                     "test": "Final evaluation, used once"}[name],
        })
    split_rows.append({"Set": "TOTAL", "Target ratio": "100%", "Actual ratio": "100%",
                       "Traces": len(sub), "Earthquakes (1)": N_PER_CLASS, "Noise (0)": N_PER_CLASS,
                       "% earthquakes": 50.0, "Role": "Balanced subset of the full dataset"})
    split_plan = pd.DataFrame(split_rows)

    ev = {k: set(v["source_id"].dropna()) for k, v in parts.items()}
    leak = len(ev["train"] & ev["test"]) + len(ev["train"] & ev["validation"]) + len(ev["validation"] & ev["test"])
    split_notes = pd.DataFrame([
        ("Data cleaning", "21,765 defective traces removed before sampling (20,983 noise, 782 earthquakes): "
                          "identical components E = N = Z, or one or more dead (flat) components. See src/audit_traces.py"),
        ("Subset", f"{N_PER_CLASS:,} earthquake traces + {N_PER_CLASS:,} noise traces, drawn at random from the clean traces (seed {SEED})"),
        ("Split file", config.SPLIT_PATH.name),
        ("Split method", "GroupShuffleSplit grouped by source_id: all traces of one earthquake go to the same set"),
        ("Earthquakes shared between sets", f"{leak} (must be 0)"),
        ("Why not the full dataset", "1.27 million traces would make each training run very long on Kaggle. "
                                     "200,000 balanced traces are enough for binary detection and keep 20,000 traces for validation and 20,000 for test."),
        ("Reference split in the literature", "EQTransformer (Mousavi et al., 2020) uses 85% / 5% / 10% on the full STEAD dataset"),
    ], columns=["Item", "Value"])

    # Random sample of rows, half earthquakes half noise
    sample = pd.concat([eq.sample(500, random_state=SEED), noise.sample(500, random_state=SEED)]).sample(frac=1, random_state=SEED)

    readme = pd.DataFrame([
        ("Dataset", "STEAD, STanford EArthquake Dataset (Mousavi et al., 2019, IEEE Access, DOI 10.1109/ACCESS.2019.2947848)"),
        ("Source file", "merge.csv (metadata, 370 MB) + merge.hdf5 (waveforms, 97.8 GB), Kaggle isevilla/stanford-earthquake-dataset-stead"),
        ("Why this workbook", f"merge.csv has {len(df):,} rows; Excel is limited to 1,048,576 rows and would silently cut the file"),
        ("Sheet: Model_IO", "What goes into the model, what comes out, and which column defines the output"),
        ("Sheet: Data_dictionary", "All 35 columns with description, missing values and role. Red = never use as input, green = output"),
        ("Sheet: Class_balance", "Number of earthquake and noise traces"),
        ("Sheet: Split_plan", "Train / validation / test sizes and ratios"),
        ("Sheet: Sample_1000_rows", "500 earthquake + 500 noise rows drawn at random, to browse the raw data"),
    ], columns=["Item", "Value"])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        io.to_excel(xw, sheet_name="Model_IO", index=False)
        dictionary.to_excel(xw, sheet_name="Data_dictionary", index=False)
        balance.to_excel(xw, sheet_name="Class_balance", index=False)
        split_plan.to_excel(xw, sheet_name="Split_plan", index=False)
        split_notes.to_excel(xw, sheet_name="Split_plan", index=False, startrow=len(split_plan) + 3)
        sample.to_excel(xw, sheet_name="Sample_1000_rows", index=False)

        style_sheet(xw.sheets["README"], [28, 110])
        style_sheet(xw.sheets["Model_IO"], [36, 110])
        style_sheet(xw.sheets["Data_dictionary"], [32, 10, 60, 10, 30, 14, 14, 34])
        color_roles(xw.sheets["Data_dictionary"], role_col=7)
        style_sheet(xw.sheets["Class_balance"])
        style_sheet(xw.sheets["Split_plan"], [34, 14, 14, 10, 16, 12, 14, 50])
        style_sheet(xw.sheets["Sample_1000_rows"])

    print(f"Saved: {OUT_PATH}")
    print(split_plan.to_string(index=False))
    print(f"Earthquakes shared between sets: {leak}")


if __name__ == "__main__":
    main()
