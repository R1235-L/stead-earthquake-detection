"""The interface's answer for every window of data/gsd_windows/ (src/build_gsd_windows.py), before a live demo.

Each CSV goes through the interface's own code (app.read_table, then app.analyse), so the probability, the remark
and the P and S times written here are the ones the page shows for that file.

Correct: earthquake window -> probability >= 0.5 ("High probability of earthquake occurrence");
noise window -> probability below 0.5 ("Low probability ...").

Output: the columns model_* added to data/gsd_windows/windows_list.csv; summary printed.

Usage (from the project folder):
    python -m src.gsd_windows_eval
"""
import sys
import warnings

import pandas as pd

from . import config

sys.path.insert(0, str(config.PROJECT_DIR / "app"))
import app as interface   # noqa: E402  (app/app.py: the Flask interface, its model is loaded once)

OUT = config.PROJECT_DIR / "data" / "gsd_windows"


def main():
    warnings.filterwarnings("ignore")
    lst = pd.read_csv(OUT / "windows_list.csv")
    cols = ["model_probability", "model_remark", "model_verdict", "model_correct", "model_p_error_s", "model_s_error_s"]
    for c in cols:
        lst[c] = None
    for i, row in lst.iterrows():
        path = OUT / row.file
        st, meta = interface.read_table(path.read_text(), path.name)
        r = interface.analyse(meta["trace_name"], st)
        if isinstance(r, str):
            lst.at[i, "model_remark"] = r
            continue
        p = r["probability"]
        lst.at[i, "model_probability"] = round(p, 4)
        lst.at[i, "model_remark"] = r["remark"]
        lst.at[i, "model_verdict"] = {"quake": "earthquake, P timed", "maybe": "earthquake signal, P not timed",
                                      "noise": "noise"}[r["verdict"]]
        lst.at[i, "model_correct"] = "yes" if (p >= interface.MODEL.threshold) == (row.true_value == 1) else "no"
        if row.label == "earthquake" and r["events"]:
            e = min(r["events"], key=lambda e: abs(e["p_s"] - row.p_in_window_s))
            lst.at[i, "model_p_error_s"] = round(e["p_s"] - row.p_in_window_s, 2)
            if pd.notna(row.s_in_window_s) and e["s_s"] is not None:
                lst.at[i, "model_s_error_s"] = round(e["s_s"] - row.s_in_window_s, 2)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(lst)}", flush=True)
    lst.to_csv(OUT / "windows_list.csv", index=False)
    s = lst.groupby(["label", "instrument"]).agg(windows=("file", "size"),
                                                 correct=("model_correct", lambda x: (x == "yes").mean()))
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
