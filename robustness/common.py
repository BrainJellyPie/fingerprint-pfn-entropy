"""Shared inputs of the robustness summaries: trained models, per-sample predictions and helpers."""
import os, sys, pickle, numpy as np, pandas as pd
import pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import DATA, WORK, MODELS, RESULTS, THIRD_PARTY, CODE
import core, model as MD, evalsets as ED
import evaluate as FE, analysis as AN
ENT = core.base
OURS = FE.OURS
FM = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))
FK = pickle.load(open(MODELS + "/fingerprint_pfn_k.pkl", "rb"))


def load_eval(name):
    z = np.load(f"{WORK}/eval_{name}.npz"); M = pd.read_pickle(f"{WORK}/eval_{name}_meta.pkl")
    return z, M


def kfeat(F, K):
    K = np.asarray(K, float); return np.c_[np.log(K), np.log(K) - F[:, 0], np.exp(F[:, 1]) / K]


def predK(F_, E_, K_):
    return np.mean([m.predict(np.c_[F_, kfeat(F_, K_)], E_) for m in FK["EXCHK"]], 0)


def rmse(e):
    e = np.asarray(e, float); return float(np.sqrt(np.mean(e ** 2)))


def predictions():
    """Development and test predictions written by code/evaluate.py."""
    return pd.read_pickle(WORK + "/predictions.pkl")


def confirmation_predictions():
    """Confirmation set: classical estimates, NSB given the true or the alphabet K, and Fingerprint-PFN without and with the alphabet size."""
    z, M = load_eval("confirmation"); R = M.copy(); E = MD.clean_E(z["E"])
    for i, k in enumerate(MD.BANK): R[AN.BASEL[k]] = z["E"][:, i]
    R["NSB (oracle K)"] = z["NSBO"]; R["NSB (alphabet K)"] = z["NSBA"]
    R[OURS] = FM["EXCH"].predict(z["F"], E); R[OURS + "+K"] = predK(z["F"], E, R["A"].values)
    return R


def language_predictions():
    """Word-frequency lists of 23 languages: Fingerprint-PFN in i.i.d. mode and the estimators of Supplementary Table 39."""
    z, M = load_eval("lang"); R = M.copy().reset_index(drop=True)
    R[OURS] = FM["EXCH"].predict(z["F"], MD.clean_E(z["E"]))
    for b, nm in (("VV unseen", "Unseen"), ("Chao-Wang-Jost", "CWJ"), ("PYM", "PYM"), ("Chao-Shen", "Chao-Shen")): R[nm] = z["E"][:, MD.IB[b]]
    R["NSB"] = z["NSBO"]; R["rep"] = R.groupby(["data", "n"]).cumcount()
    return R
