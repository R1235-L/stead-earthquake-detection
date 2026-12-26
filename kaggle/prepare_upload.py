"""Prepare the folders uploaded to Kaggle.

1. A private Kaggle *dataset* with our code and small data files:
   src/*.py, data/splits/split_v2.csv, data/STEAD/trace_index.csv
2. One Kaggle *notebook* (kernel) folder per training notebook, with its metadata:
   it uses the public STEAD dataset and our code dataset as inputs.

Usage (from the project folder):
    python kaggle/prepare_upload.py <kaggle_username>
Then:
    kaggle datasets create -p kaggle/_upload/code --dir-mode zip     (first time)
    kaggle datasets version -p kaggle/_upload/code --dir-mode zip -m "message"   (updates)
    kaggle kernels push -p kaggle/_upload/03_random_forest
    kaggle datasets create -p data/regional        (regional fine-tuning data, first time)
    kaggle datasets create -p data/cyprus --dir-mode zip   (Cyprus analyst data, src/build_cyprus_dataset.py, first time)
"""
import json
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
UPLOAD = PROJECT / "kaggle" / "_upload"
CODE_SLUG = "stead-internship-code"
STEAD = "isevilla/stanford-earthquake-dataset-stead"

COMPACT_KERNEL = "stead-04-compact-dataset"
REGIONAL_SLUG = "stead-regional-mediterranean"   # data/regional (src/build_regional.py), private dataset
CYPRUS_SLUG = "stead-cyprus-analyst"             # data/cyprus (src/build_cyprus_dataset.py), private dataset

# notebook file -> (kernel slug, title, needs GPU, inputs)
# inputs: "stead" = the full 91 GB STEAD dataset, "compact" = output of the compact-dataset notebook,
#         "regional" = the Mediterranean fine-tuning dataset (data/regional)
#         "cyprus" = real Cyprus recordings with analyst picks (data/cyprus)
KERNELS = {
    "03_random_forest.ipynb": ("stead-03-random-forest", "STEAD 03 Random Forest", False, ["compact"]),
    "04_build_compact_dataset.ipynb": (COMPACT_KERNEL, "STEAD 04 Compact Dataset", False, ["stead"]),
    "05_cnn1d.ipynb": ("stead-05-cnn-1d", "STEAD 05 CNN 1D", True, ["compact"]),
    "06_cnn_bilstm.ipynb": ("stead-06-cnn-bilstm", "STEAD 06 CNN BiLSTM", True, ["compact"]),
    "07_cnn_bilstm_v2.ipynb": ("stead-07-cnn-bilstm-v2", "STEAD 07 CNN BiLSTM v2", True, ["compact"]),
    "08_cnn_bilstm_phase.ipynb": ("stead-08-cnn-bilstm-phase", "STEAD 08 CNN BiLSTM Phase", True, ["compact"]),
    "09_cnn_bilstm_phase_regional.ipynb": ("stead-09-cnn-bilstm-phase-regional", "STEAD 09 CNN BiLSTM Phase Regional", True,
                                           ["compact", "regional"]),
    "10_cnn_bilstm_phase_cyprus.ipynb": ("stead-10-cnn-bilstm-phase-cyprus", "STEAD 10 CNN BiLSTM Phase Cyprus", True,
                                         ["compact", "regional", "cyprus"]),
}


def main(user):
    code = UPLOAD / "code"
    shutil.rmtree(code, ignore_errors=True)
    (code / "src").mkdir(parents=True)
    for f in (PROJECT / "src").glob("*.py"):
        shutil.copy2(f, code / "src" / f.name)
    for rel in ["data/splits/split_v3.csv", "data/STEAD/trace_index.csv"]:
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT / rel, code / rel)
    json.dump({"title": "STEAD internship code", "id": f"{user}/{CODE_SLUG}",
               "licenses": [{"name": "CC-BY-4.0"}]}, open(code / "dataset-metadata.json", "w"), indent=2)

    for nb, (slug, title, gpu, inputs) in KERNELS.items():
        if not (PROJECT / "notebooks" / nb).exists():
            continue
        k = UPLOAD / nb.removesuffix(".ipynb")
        shutil.rmtree(k, ignore_errors=True)
        k.mkdir(parents=True)
        shutil.copy2(PROJECT / "notebooks" / nb, k / nb)
        json.dump({
            "id": f"{user}/{slug}", "title": title, "code_file": nb,
            "language": "python", "kernel_type": "notebook", "is_private": True,
            # GPU off at upload: the automatic run only stops at START = False, so it must not use GPU hours.
            # Ram turns the GPU on in the editor (Session options) when he trains.
            "enable_gpu": False, "enable_internet": False,
            "dataset_sources": ([STEAD] if "stead" in inputs else []) + [f"{user}/{CODE_SLUG}"]
                               + ([f"{user}/{REGIONAL_SLUG}"] if "regional" in inputs else [])
                               + ([f"{user}/{CYPRUS_SLUG}"] if "cyprus" in inputs else []),
            "competition_sources": [],
            "kernel_sources": [f"{user}/{COMPACT_KERNEL}"] if "compact" in inputs else [],
        }, open(k / "kernel-metadata.json", "w"), indent=2)
    # regional dataset: only its metadata file is written here; the data stay in data/regional (uploaded from there)
    json.dump({"title": "STEAD regional Mediterranean", "id": f"{user}/{REGIONAL_SLUG}",
               "licenses": [{"name": "CC-BY-4.0"}]}, open(PROJECT / "data" / "regional" / "dataset-metadata.json", "w"), indent=2)
    print(f"Prepared {UPLOAD}")
    for p in sorted(UPLOAD.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(UPLOAD)}  ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1])
