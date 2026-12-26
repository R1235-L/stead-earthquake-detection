"""Excel workbook that shows, with real numbers, what goes into the model and what comes out.

Sheets:
- README: how to read the workbook.
- 1_Earthquake_input_output: one STEAD test earthquake, sample by sample (6,000 rows): the raw input
  (E, N, Z), the input as given to the model (after preprocessing), and the model's output curves
  (P and S probability), with the analyst P and S marked; charts of the input and of the output.
- 2_Noise_input_output: the same for one noise trace.
- 3_Target_columns: the merge.csv row of these two traces: the target column (trace_category -> label),
  the P and S columns used by Model 3 v3, and metadata columns that are NOT given to the model.
- 4_Model_output_40_traces: 20 earthquakes and 20 noise traces of the test set: true label, probability,
  prediction, remark, and P / S picked by the model against the analyst picks.
- 5_Split: the split used for training (split_v3).

Colours: blue headers = input, orange = target (what the model must learn), green = model output,
grey = information not given to the model.

Usage (from the project folder):
    python -m src.build_io_workbook
"""
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import config, monitor, phase
from .data import FastReader, load_split, preprocess
from .predict import remark_for

OUT = config.PROJECT_DIR / "docs" / "STEAD_input_output.xlsx"
FILL = {"input": "DBEAFE", "target": "FED7AA", "output": "BBF7D0", "info": "E5E7EB", "title": "1F2937"}
SEED = 7


def _header(ws, row, cols, kinds):
    for j, (name, kind) in enumerate(zip(cols, kinds), 1):
        c = ws.cell(row=row, column=j, value=name)
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor=FILL[kind])
        c.alignment = Alignment(wrap_text=True, vertical="center")


def _title(ws, text, sub):
    ws["A1"] = text
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = sub
    ws["A2"].font = Font(italic=True, color="4B5563")


def _widths(ws, widths):
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w


def _trace_sheet(ws, name, raw, row, det, curves):
    eq = row.label == 1
    x = preprocess(raw, taper=True)
    _title(ws, f"{name}: {'earthquake' if eq else 'noise'} (test set, never seen in training)",
           f"Model output for this window: probability {det:.4f} -> {'Earthquake' if det >= 0.5 else 'Noise'}, "
           f"\"{remark_for(det)}\". One row = one instant (100 per second, 6,000 rows = 60 s).")
    cols = ["sample", "time (s)", "E raw", "N raw", "Z raw", "E (to model)", "N (to model)", "Z (to model)",
            "P probability", "S probability", "analyst pick"]
    kinds = ["info", "info", "input", "input", "input", "input", "input", "input", "output", "output", "target"]
    _header(ws, 4, cols, kinds)
    p = int(round(row.p_arrival_sample)) if eq else -1
    s = int(round(row.s_arrival_sample)) if eq else -1
    mark = PatternFill("solid", fgColor="FCA5A5")
    for i in range(config.N_SAMPLES):
        pick = "P arrival" if i == p else "S arrival" if i == s else None
        ws.append([i, round(i / config.SAMPLING_RATE, 2), *[float(v) for v in raw[i]], *[round(float(v), 5) for v in x[i]],
                   round(float(curves[0, i]), 4), round(float(curves[1, i]), 4), pick])
        if pick:
            for j in range(1, len(cols) + 1):
                ws.cell(row=ws.max_row, column=j).fill = mark
    ws.freeze_panes = "C5"
    _widths(ws, [8, 9, 12, 12, 12, 13, 13, 13, 13, 13, 13])
    n0, n1 = 5, 4 + config.N_SAMPLES
    for title, col_range, anchor, y_title in [
        ("INPUT: vertical component Z as given to the model", (8, 8), "M4", "scaled ground motion"),
        ("OUTPUT: P and S probability over the 60 s", (9, 10), "M24", "probability")]:
        ch = LineChart()
        ch.title, ch.height, ch.width = title, 9, 22
        ch.y_axis.title, ch.x_axis.title = y_title, "sample (100 per second)"
        ch.add_data(Reference(ws, min_col=col_range[0], max_col=col_range[1], min_row=4, max_row=n1), titles_from_data=True)
        ch.set_categories(Reference(ws, min_col=1, min_row=n0, max_row=n1))
        ch.x_axis.tickLblSkip, ch.x_axis.tickMarkSkip = 1000, 1000
        for sr in ch.series:
            sr.graphicalProperties.line.width = 9000
            sr.smooth = False
        ws.add_chart(ch, anchor)


def main():
    split = load_split()
    test = split[split.split == "test"]
    rng = np.random.default_rng(SEED)
    good = test[(test.label == 1) & test.source_magnitude.between(2.0, 3.0) & test.source_distance_km.between(20, 60)]
    eq = good.iloc[int(rng.integers(len(good)))]
    noise = test[test.label == 0].iloc[int(rng.integers((test.label == 0).sum()))]
    sample = pd.concat([test[test.label == 1].sample(20, random_state=SEED), test[test.label == 0].sample(20, random_state=SEED)])

    reader = FastReader()
    det = monitor.Detector()

    def run(names):
        raws = np.stack([reader.read(n) for n in names])
        x = np.stack([preprocess(r, taper=True) for r in raws])
        d, c = phase.predict(det.net, x)
        return raws, d, c

    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    rows = [
        ("What this workbook shows", "Real STEAD numbers: what goes into the model (input), what it must learn (target), and what it gives back (output)."),
        ("Model", "Model 3 v3: CNN + BiLSTM + P/S picking (models/cnn_bilstm_phase.pt), the selected model."),
        ("INPUT (blue)", "One 60 s recording, 3 components E, N, Z, 100 samples per second: a table of 6,000 rows x 3 columns, read from merge.hdf5. "
                         "Before the model: mean removed, band-pass 1-45 Hz, scaled to [-1, 1], 3 s taper on both edges (columns 'to model')."),
        ("TARGET (orange)", "From merge.csv: trace_category (earthquake_local -> label 1, noise -> label 0). Model 3 v3 also learns p_arrival_sample and "
                            "s_arrival_sample (sample number of the P and S waves, marked in red in sheets 1 and 2)."),
        ("OUTPUT (green)", "A probability of earthquake (0 to 1), the prediction (Earthquake if >= 0.5) and the remark "
                           "('High / Low probability of earthquake occurrence'); for v3 also, for each of the 6,000 samples, the probability of a P and of an S arrival. "
                           "Their peaks give the P and S times."),
        ("NOT INPUT (grey)", "Magnitude, distance, depth, station...: kept in merge.csv to analyse the results, never given to the model "
                             "(in real use they are unknown in advance)."),
        ("Sheet 1", "One earthquake of the test set, sample by sample, with charts of the input and of the output."),
        ("Sheet 2", "One noise trace, same layout: the P and S curves stay near 0."),
        ("Sheet 3", "The merge.csv columns of these two traces: target columns and information columns."),
        ("Sheet 4", "Input -> output for 40 test traces (20 earthquakes, 20 noise)."),
        ("Sheet 5", "The split used to train and test the model."),
    ]
    ws.append(["Item", "Explanation"])
    _header(ws, 1, ["Item", "Explanation"], ["title", "title"])
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
    for r in rows:
        ws.append(r)
    for i, kind in [(4, "input"), (5, "target"), (6, "output"), (7, "info")]:
        ws.cell(row=i, column=1).fill = PatternFill("solid", fgColor=FILL[kind])
    for r in ws.iter_rows(min_row=2):
        r[1].alignment = Alignment(wrap_text=True, vertical="top")
    _widths(ws, [24, 130])

    for title, tr in [("1_Earthquake_input_output", eq), ("2_Noise_input_output", noise)]:
        raws, d, c = run([tr.trace_name])
        _trace_sheet(wb.create_sheet(title), tr.trace_name, raws[0], tr, float(d[0]), c[0])

    ws = wb.create_sheet("3_Target_columns")
    _title(ws, "The merge.csv row of the two traces of sheets 1 and 2", "Orange = what the model learns; grey = information, not given to the model.")
    cols = ["trace_name", "trace_category", "label (target)", "p_arrival_sample", "s_arrival_sample",
            "source_magnitude", "source_distance_km", "source_depth_km", "network_code", "receiver_type", "split"]
    kinds = ["info", "target", "target", "target", "target", "info", "info", "info", "info", "info", "info"]
    _header(ws, 4, cols, kinds)
    for tr in (eq, noise):
        ws.append([tr.trace_name, tr.trace_category, int(tr.label),
                   *[None if pd.isna(v) else float(v) for v in (tr.p_arrival_sample, tr.s_arrival_sample, tr.source_magnitude,
                                                                tr.source_distance_km, tr.source_depth_km)],
                   tr.network_code, tr.receiver_type, tr.split])
    _widths(ws, [32, 18, 14, 16, 16, 16, 18, 16, 13, 13, 8])

    ws = wb.create_sheet("4_Model_output_40_traces")
    _title(ws, "Input -> output for 40 test traces (20 earthquakes, 20 noise)",
           "Each row: one 60 s input of 6,000 x 3 values (not shown, see sheet 1), the target, and what the model gives back.")
    cols = ["trace_name", "magnitude", "distance (km)", "true class", "true label", "probability", "prediction", "remark",
            "correct?", "analyst P (s)", "model P (s)", "analyst S (s)", "model S (s)"]
    kinds = ["info", "info", "info", "target", "target", "output", "output", "output", "output", "target", "output", "target", "output"]
    _header(ws, 4, cols, kinds)
    raws, d, c = run(sample.trace_name.tolist())
    pp, ps = phase.picks(c[:, 0]), phase.picks(c[:, 1])
    for k, tr in enumerate(sample.itertuples()):
        prob = float(d[k])
        pred = "Earthquake" if prob >= 0.5 else "Noise"
        eqk = tr.label == 1
        ws.append([tr.trace_name, round(tr.source_magnitude, 2) if eqk else None, round(tr.source_distance_km, 1) if eqk else None,
                   "Earthquake" if eqk else "Noise", int(tr.label), round(prob, 4), pred, remark_for(prob),
                   "yes" if (pred == "Earthquake") == eqk else "NO",
                   round(tr.p_arrival_sample / 100, 2) if eqk else None, round(pp[k] / 100, 2) if pp[k] >= 0 else None,
                   round(tr.s_arrival_sample / 100, 2) if eqk else None, round(ps[k] / 100, 2) if ps[k] >= 0 else None])
    ws.freeze_panes = "B5"
    _widths(ws, [32, 11, 13, 12, 10, 12, 12, 38, 10, 12, 12, 12, 12])

    ws = wb.create_sheet("5_Split")
    _title(ws, "Split used for training and testing (split_v3)", "Balanced 50/50, grouped by earthquake: one earthquake never sits in two sets.")
    _header(ws, 4, ["set", "traces", "share", "earthquakes (label 1)", "noise (label 0)", "role"], ["info"] * 6)
    roles = {"train": "the model learns from it", "validation": "early stopping, threshold check", "test": "final scores, used once"}
    for name in ["train", "validation", "test"]:
        sub = split[split.split == name]
        ws.append([name, len(sub), f"{len(sub) / len(split):.0%}", int((sub.label == 1).sum()), int((sub.label == 0).sum()), roles[name]])
    ws.append(["total", len(split), "100%", int((split.label == 1).sum()), int((split.label == 0).sum()), ""])
    _widths(ws, [12, 12, 8, 20, 16, 34])

    wb.save(OUT)
    print("saved", OUT, "| earthquake", eq.trace_name, "| noise", noise.trace_name)


if __name__ == "__main__":
    main()
