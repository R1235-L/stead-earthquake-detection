# Data

```
data/
├── STEAD/
│   ├── merge.csv        # Metadata, 370 MB, one row per trace (1,265,657 rows)
│   ├── merge.hdf5       # Waveforms, 97.8 GB, one 6000 x 3 matrix per trace
│   └── _download/       # Download watchdog, unzip/verification script and their logs
└── splits/
    ├── split_v1.csv     # First split, before the quality audit (kept for reference)
    ├── split_v2.csv     # Second split (200,000 traces, kept for reference)
    └── split_v3.csv     # Cleaned, balanced split used by all models (428,886 traces)
```

- **Source:** Kaggle `isevilla/stanford-earthquake-dataset-stead` (CC BY 4.0), downloaded on 2026-10-13
- **Verification (2026-10-13):** zip CRC OK, 1,265,657 traces in both CSV and HDF5, 0 missing names out of 2,000 random checks, all traces of shape (6000, 3)
- **Index and audit:** `trace_index.csv` (byte position of each trace, `python -m src.build_index`) and `trace_audit.csv` (quality checks of every waveform, `python -m src.audit_traces`)
- **Cleaning:** 21,765 defective traces removed (identical components E = N = Z or dead components)
- **Split file:** `split_v3.csv` (428,886 traces: all clean noise + the same number of earthquakes, 80/10/10 grouped by earthquake), created by `python -m src.make_split` (seed 42) from the clean traces. Single source of truth for all models.
- **Classification of every trace:** `data/classification/` (`python -m src.build_data_classification`): one CSV per group,
  TRAIN 343,228 / VALIDATION 42,854 / TEST 42,804 (never seen, official evaluation) / UNSEEN 815,006 (clean earthquakes
  never used, 509,807 of them from earthquakes never seen in training) / EXCLUDED 21,765 (defective), plus
  `STEAD_data_classification.xlsx` (summary).
- **Read one waveform:** `python -m src.export_trace <trace_name>` writes it to `exports/` as a CSV (opens in Excel) and a picture.

Paths are defined once in `src/config.py`. On Kaggle, the same files are found automatically under `/kaggle/input/`.

VS Code is told not to watch or index this folder (`.vscode/settings.json` at the workspace root), so the 98 GB file does not slow the editor down.
