"""The complete split_v3 (all 428,886 traces) as an Excel workbook, columns coloured by role.

Sheets:
- README: what is input, what is output, how many, and the colour legend.
- split_v3: every row of data/splits/split_v3.csv, columns grouped and coloured by role
  (blue = input, orange = output / target, purple = set, grey = information not given to the model),
  with a filter on each column (e.g. show only the validation set).
- Metrics: validation and test metrics of the five trained models.

Usage (from the project folder):
    python -m src.build_split_workbook
"""
import json

import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import config
from .data import load_split

OUT = config.PROJECT_DIR / "docs" / "split_v3_input_output.xlsx"
COLORS = {"input": ("1D4ED8", "DBEAFE"), "output": ("C2410C", "FFEDD5"), "set": ("6D28D9", "EDE9FE"),
          "info": ("4B5563", "F3F4F6")}       # (header, cells)
# column, role, meaning (README)
COLUMNS = [
    ("trace_name", "input", "Name of the recording. The INPUT itself is the waveform stored under this name in merge.hdf5: "
                            "6,000 samples x 3 components (E, N, Z) = 18,000 numbers, too many for a spreadsheet (Excel has 16,384 columns)."),
    ("label", "output", "TARGET of the binary classification: 1 = earthquake, 0 = noise."),
    ("trace_category", "output", "The same target in words: earthquake_local or noise."),
    ("p_arrival_sample", "output", "Extra target of Model 3 v3: sample (0 to 5,999) of the P arrival, picked by an analyst; empty for noise."),
    ("s_arrival_sample", "output", "Extra target of Model 3 v3: sample of the S arrival; empty for noise."),
    ("split", "set", "Set of the row: train (the model learns), validation (stopping and checks), test (final scores, used once)."),
    ("source_id", "info", "Earthquake identifier: used to keep all recordings of one earthquake in the same set. Not given to the model."),
    ("source_magnitude", "info", "Magnitude. Not given to the model (unknown in real use); used to analyse results."),
    ("source_distance_km", "info", "Epicentral distance (km). Not given to the model."),
    ("source_depth_km", "info", "Depth (km). Not given to the model."),
    ("receiver_type", "info", "Instrument band (HH, BH, EH...). Not given to the model."),
    ("network_code", "info", "Seismic network. Not given to the model."),
]


def _fill(hex_):
    return PatternFill("solid", fgColor=hex_)


def _readme(wb, split):
    ws = wb.active
    ws.title = "README"
    ws["A1"] = "split_v3: inputs and outputs"
    ws["A1"].font = Font(bold=True, size=15)
    counts = split.split.value_counts()
    lines = [
        ("Rows (examples)", f"{len(split):,} traces of 60 s: train {counts['train']:,} (80%), validation {counts['validation']:,} (10%), "
                            f"test {counts['test']:,} (10%). Balanced: {int((split.label == 1).sum()):,} earthquakes, {int((split.label == 0).sum()):,} noise. "
                            "Split by earthquake: one earthquake never sits in two sets."),
        ("Number of INPUTS per example", "Deep models (CNN 1D, CNN + BiLSTM v1, v2, v3): 18,000 values = 6,000 samples (60 s at 100 Hz) x 3 components (E, N, Z), "
                                         "read from merge.hdf5 with trace_name. Random Forest: 45 features computed from those 18,000 values."),
        ("Number of OUTPUTS per example", "Binary classification: 1 (label, earthquake or noise). The model gives a probability, the prediction "
                                          "(Earthquake if >= 0.5) and the remark. Model 3 v3 (selected): 1 + 2 = label, plus the P and S arrival times."),
        ("Not input, not output", "source_id, magnitude, distance, depth, instrument, network: kept to analyse results and to build the split."),
    ]
    for i, (k, v) in enumerate(lines, 3):
        ws.cell(row=i, column=1, value=k).font = Font(bold=True)
        ws.cell(row=i, column=2, value=v).alignment = Alignment(wrap_text=True, vertical="top")
    r = 3 + len(lines) + 1
    ws.cell(row=r, column=1, value="Column").font = Font(bold=True)
    ws.cell(row=r, column=2, value="Role and meaning").font = Font(bold=True)
    for k, (col, role, text) in enumerate(COLUMNS, r + 1):
        head, cell = COLORS[role]
        a = ws.cell(row=k, column=1, value=col)
        a.fill, a.font = _fill(head), Font(bold=True, color="FFFFFF")
        b = ws.cell(row=k, column=2, value=f"{role.upper()}: {text}")
        b.fill, b.alignment = _fill(cell), Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 140


def _data(wb, split):
    ws = wb.create_sheet("split_v3")
    names = [c for c, _, _ in COLUMNS]
    df = split[names]
    n = len(df) + 1
    for j, (col, role, _) in enumerate(COLUMNS, 1):
        head, cell = COLORS[role]
        c = ws.cell(row=1, column=j, value=f"{col}\n[{role.upper()}]")
        c.fill, c.font = _fill(head), Font(bold=True, color="FFFFFF")
        c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        letter = get_column_letter(j)
        # colour the whole column with one rule instead of 428,886 styled cells (keeps the file small and fast)
        ws.conditional_formatting.add(f"{letter}2:{letter}{n}", FormulaRule(formula=["TRUE"], fill=_fill(cell)))
        ws.column_dimensions[letter].width = max(14, len(col) + 4)
    ws.column_dimensions["A"].width = 34
    for row in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in row])
    ws.row_dimensions[1].height = 34
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(names))}{n}"


def _metrics(wb):
    ws = wb.create_sheet("Metrics")
    ws["A1"] = "Validation and test metrics of the five trained models (threshold 0.5)"
    ws["A1"].font = Font(bold=True, size=13)
    models = [("random_forest", "Model 1: Random Forest"), ("cnn1d", "Model 2: CNN 1D"), ("cnn_bilstm", "Model 3 v1: CNN + BiLSTM"),
              ("cnn_bilstm_v2", "Model 3 v2: CNN + BiLSTM, realistic shifts"), ("cnn_bilstm_phase", "Model 3 v3: CNN + BiLSTM + P/S picking (SELECTED)")]
    keys = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "TP", "TN", "FP", "FN"]
    head = ["Set", "Model", "Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC-AUC",
            "True positives", "True negatives", "False positives (false alarms)", "False negatives (missed)"]
    r = 3
    for set_name in ["validation", "test"]:
        for j, h in enumerate(head, 1):
            c = ws.cell(row=r, column=j, value=h)
            c.font, c.fill = Font(bold=True, color="FFFFFF"), _fill("1F2937")
            c.alignment = Alignment(wrap_text=True, vertical="center")
        r += 1
        for key, label in models:
            m = pd.read_csv(config.METRICS_DIR / f"{key}_metrics.csv", index_col=0)
            vals = [float(m.loc[k, set_name]) for k in keys]
            ws.append([set_name, label, *[round(v, 4) for v in vals[:5]], round(vals[5], 5), *[int(v) for v in vals[6:]]])
            if "SELECTED" in label:
                for c in ws[ws.max_row]:
                    c.font = Font(bold=True)
                    c.fill = _fill("BBF7D0")
            r += 1
        r += 1
        ws.cell(row=r - 1, column=1, value=None)
    pk = pd.read_csv(config.METRICS_DIR / "cnn_bilstm_phase_picking_metrics.csv", index_col=0)
    r += 1
    ws.cell(row=r, column=1, value="Model 3 v3: P and S picking (pick correct within 0.5 s of the analyst)").font = Font(bold=True)
    r += 1
    for j, h in enumerate(["Set", "Phase", "Precision", "Recall", "F1", "Mean absolute error (s)"], 1):
        c = ws.cell(row=r, column=j, value=h)
        c.font, c.fill = Font(bold=True, color="FFFFFF"), _fill("1F2937")
    for col in pk.columns:
        phase_name, set_name = col.split(" (")
        r += 1
        for j, v in enumerate([set_name.rstrip(")"), phase_name, round(pk.loc["precision", col], 4), round(pk.loc["recall", col], 4),
                               round(pk.loc["f1", col], 4), round(pk.loc["mae_s", col], 3)], 1):
            ws.cell(row=r, column=j, value=v)
    r += 2
    notes = ["Accuracy: share of correct answers. Precision: when the model says earthquake, how often it is right.",
             "Recall: share of the real earthquakes found. Specificity: share of the noise traces correctly rejected.",
             "F1: balance of precision and recall. ROC-AUC: how well the probability separates the two classes, whatever the threshold."]
    for t in notes:
        ws.cell(row=r, column=1, value=t)
        r += 1
    widths = [12, 48, 10, 10, 10, 11, 10, 10, 13, 13, 16, 16]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w


def main():
    split = load_split()
    wb = Workbook()
    _readme(wb, split)
    _data(wb, split)
    _metrics(wb)
    wb.save(OUT)
    print("saved", OUT, len(split), "rows")


if __name__ == "__main__":
    main()
