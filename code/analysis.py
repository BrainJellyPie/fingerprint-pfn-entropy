"""Summaries, RMSE by data set and sample size, and the bootstrap over data sets used for the tables."""

import os
import numpy as np
import pandas as pd
from paths import WORK
import model as pfn

LABELS = {
    "Plug-in": "Plug-in",
    "Miller-Madow": "Miller–Madow",
    "Jackknife": "Jackknife",
    "Chao-Shen": "Chao–Shen",
    "Grassberger": "Grassberger",
    "James-Stein": "James–Stein",
    "Zhang": "Zhang",
    "Chao-Wang-Jost": "CWJ",
    "NSB (Chao1 K)": "NSB (Chao1 K)",
    "PYM": "PYM",
    "JVHW": "JVHW",
    "Unseen": "Unseen",
}
BASELINES = list(LABELS.values()) + ["NSB (true K)"]


def pym_estimates(st, stored_values):
    """PYM estimates of additional/pym_estimates.py, which integrate with the analytic curvature of the posterior.
    The PYM value among the inputs of the model uses a finite-difference curvature, which is less accurate for some large samples.
    """
    p = f"{WORK}/pym_{st}.npy"
    if not os.path.exists(p):
        print(
            f"{p} not found: run additional/pym_estimates.py {st} first; the PYM values among the model inputs are used instead"
        )
        return stored_values
    h = np.load(p)
    assert len(h) == len(stored_values)
    return h


def load_eval(st):
    z = np.load(f"{WORK}/eval_{st}.npz")
    meta = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl")
    E_raw = z["E"]
    E = pfn.fill_missing(E_raw)
    R = meta.copy()
    for i, k in enumerate(pfn.ESTIMATORS):
        R[LABELS[k]] = E_raw[:, i]
    R["PYM"] = pym_estimates(st, E_raw[:, pfn.ESTIMATOR_INDEX["PYM"]])
    R["Unseen"] = np.where(
        np.isfinite(E_raw[:, pfn.ESTIMATOR_INDEX["Unseen"]]), E_raw[:, pfn.ESTIMATOR_INDEX["Unseen"]], np.nan
    )
    R["NSB (true K)"] = z["nsb_true_k"]
    R["ratio"] = R["n"] / np.exp(R["H"])
    return R, z["F"], E, z["segments"]


def summary(R, cols, by=None, ref=None):
    e = R[cols].sub(R["H"], axis=0)
    out = pd.DataFrame(
        {"RMSE": e.pow(2).mean().pow(0.5), "bias": e.mean(), "MAE": e.abs().mean(), "rank": e.abs().rank(axis=1).mean()}
    )
    if by is not None:
        out = pd.concat([out, e.pow(2).groupby(R[by]).mean().pow(0.5).T], axis=1)
    return out.sort_values("RMSE")


def rmse_by_setting(R, cols, keys=("data", "mode", "n")):
    e = R[cols].sub(R["H"], axis=0)
    return e.pow(2).groupby([R[k] for k in keys]).mean().pow(0.5)


def bootstrap_ratio(R, proposed, base, cluster="data", B=4000, seed=0, keys=("data", "mode", "n")):
    """RMSE of Fingerprint-PFN divided by the RMSE of another estimator, with a 95% interval from a bootstrap over data sets or other clusters."""
    rng = np.random.default_rng(seed)
    e2 = R[[proposed, base]].sub(R["H"], axis=0).pow(2)
    g = e2.groupby(R[cluster]).agg(["sum", "count"])
    cl = g.index.values
    so, sb, cnt = g[(proposed, "sum")].values, g[(base, "sum")].values, g[(proposed, "count")].values
    r0 = np.sqrt(so.sum() / cnt.sum()) / np.sqrt(sb.sum() / cnt.sum())
    rs = []
    for _ in range(B):
        k = rng.integers(0, len(cl), len(cl))
        rs.append(np.sqrt(so[k].sum() / cnt[k].sum()) / np.sqrt(sb[k].sum() / cnt[k].sum()))
    return r0, np.percentile(rs, 2.5), np.percentile(rs, 97.5)
