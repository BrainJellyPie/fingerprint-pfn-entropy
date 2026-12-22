"""Shared inputs of the robustness summaries: trained models, per-sample predictions and helpers."""

import pathlib, pickle, sys
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS
import core, model as pfn, evalsets
import evaluate, analysis

base = core.base
PROPOSED = evaluate.PROPOSED
main_models = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))
known_k_models = pickle.load(open(MODELS + "/fingerprint_pfn_k.pkl", "rb"))


def load_eval(name):
    z = np.load(f"{WORK}/eval_{name}.npz")
    M = pd.read_pickle(f"{WORK}/eval_{name}_meta.pkl")
    return z, M


def known_k_inputs(F, K):
    K = np.asarray(K, float)
    return np.c_[np.log(K), np.log(K) - F[:, 0], np.exp(F[:, 1]) / K]


def predict_known_k(F_, E_, K_):
    return np.mean([m.predict(np.c_[F_, known_k_inputs(F_, K_)], E_) for m in known_k_models["known_k"]], 0)


def rmse(e):
    e = np.asarray(e, float)
    return float(np.sqrt(np.mean(e**2)))


def predictions():
    """Development and test predictions written by code/evaluate.py."""
    return pd.read_pickle(WORK + "/predictions.pkl")


def confirmation_predictions():
    """Confirmation set: classical estimates, NSB given the true or the alphabet K, and Fingerprint-PFN without and with the alphabet size."""
    z, M = load_eval("confirmation")
    R = M.copy()
    E = pfn.fill_missing(z["E"])
    for i, k in enumerate(pfn.ESTIMATORS):
        R[analysis.LABELS[k]] = z["E"][:, i]
    R["PYM"] = analysis.pym_estimates("confirmation", z["E"][:, pfn.ESTIMATOR_INDEX["PYM"]])
    R["NSB (true K)"] = z["nsb_true_k"]
    R["NSB (alphabet K)"] = z["nsb_alphabet_k"]
    R[PROPOSED] = main_models["iid"].predict(z["F"], E)
    R[PROPOSED + "+K"] = predict_known_k(z["F"], E, R["A"].values)
    return R


def word_list_predictions():
    """Word-frequency lists of 23 languages: Fingerprint-PFN in i.i.d. mode and the estimators of Supplementary Table 39."""
    z, M = load_eval("lang")
    R = M.copy().reset_index(drop=True)
    R[PROPOSED] = main_models["iid"].predict(z["F"], pfn.fill_missing(z["E"]))
    for b, nm in (("Unseen", "Unseen"), ("Chao-Wang-Jost", "CWJ"), ("PYM", "PYM"), ("Chao-Shen", "Chao-Shen")):
        R[nm] = z["E"][:, pfn.ESTIMATOR_INDEX[b]]
    R["PYM"] = analysis.pym_estimates("lang", z["E"][:, pfn.ESTIMATOR_INDEX["PYM"]])
    R["NSB"] = z["nsb_true_k"]
    R["rep"] = R.groupby(["data", "n"]).cumcount()
    return R
