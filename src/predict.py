"""Turn a model probability into the output format requested by the supervisor:
a number (the probability) plus a remark that depends on the decision threshold.

`predict_trace` works with any of the three models: it only needs a function that
maps a batch of preprocessed traces (n, 6000, 3) to probabilities (n,).
"""
import h5py

from . import config
from .data import preprocess, read_waveform


def remark_for(probability, threshold=config.THRESHOLD):
    """Remark attached to a probability: high if at or above the threshold, low otherwise."""
    return config.REMARK_HIGH if probability >= threshold else config.REMARK_LOW


def format_result(probability, threshold=config.THRESHOLD, trace_name=None, true_label=None):
    result = {
        "trace_name": trace_name,
        "probability": round(float(probability), 4),
        "prediction": "Earthquake" if probability >= threshold else "Noise",
        "remark": remark_for(probability, threshold),
    }
    if true_label is not None:
        result["true_class"] = "Earthquake" if true_label == 1 else "Noise"
        result["correct"] = (result["prediction"] == result["true_class"])
    return result


def predict_trace(predict_proba, trace_name, threshold=config.THRESHOLD, h5=None):
    """Predict one trace of STEAD by its name.

    predict_proba: callable taking an array (n, 6000, 3) and returning n probabilities
    trace_name: any of the 1,265,657 trace names of merge.csv
    """
    close = h5 is None
    h5 = h5 or h5py.File(config.HDF5_PATH, "r")
    try:
        x = preprocess(read_waveform(h5, trace_name))[None, ...]
        true_label = config.LABEL_MAP[h5["data"][trace_name].attrs["trace_category"]]
    finally:
        if close:
            h5.close()
    prob = float(predict_proba(x)[0])
    return format_result(prob, threshold, trace_name, true_label)


def print_result(result):
    print(f"Trace      : {result['trace_name']}")
    print(f"Probability: {result['probability']:.4f}")
    print(f"Prediction : {result['prediction']}")
    print(f"Remark     : {result['remark']}")
    if "true_class" in result:
        print(f"True class : {result['true_class']}  ->  {'correct' if result['correct'] else 'WRONG'}")
