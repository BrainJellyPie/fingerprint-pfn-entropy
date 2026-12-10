"""Summaries, cell-wise RMSE and the cluster bootstrap used for all tables."""
import os, sys, pickle, numpy as np, pandas as pd
from paths import DATA, WORK, MODELS, RESULTS, THIRD_PARTY, CODE
import core, model as MD
BASEL = {"Plug-in": "Plug-in", "Miller-Madow": "Miller–Madow", "Jackknife": "Jackknife", "Chao-Shen": "Chao–Shen", "Grassberger": "Grassberger", "James-Stein": "James–Stein",
         "Zhang": "Zhang", "Chao-Wang-Jost": "CWJ", "NSB (Chao1 K)": "NSB (Chao1 K)", "PYM": "PYM", "JVHW": "JVHW", "VV unseen": "Unseen (VV)"}
BASELINES = list(BASEL.values()) + ["NSB (oracle K)"]
def load_eval(st):
    z = np.load(f"{WORK}/eval_{st}.npz"); meta = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl")
    E_raw = z["E"]; E = MD.clean_E(E_raw)
    R = meta.copy()
    for i, k in enumerate(MD.BANK): R[BASEL[k]] = E_raw[:, i]
    R["PYM"] = E_raw[:, MD.IB["PYM"]]          # PYM's log n stand-in (no coincidences) is already in the bank values
    R["Unseen (VV)"] = np.where(np.isfinite(E_raw[:, MD.IB["VV unseen"]]), E_raw[:, MD.IB["VV unseen"]], np.nan)
    R["NSB (oracle K)"] = z["NSBO"]; R["ratio"] = R["n"] / np.exp(R["H"])
    return R, z["F"], E, z["BF"]
def summ(R, cols, by=None, ref=None):
    e = R[cols].sub(R["H"], axis=0)
    out = pd.DataFrame({"RMSE": e.pow(2).mean().pow(0.5), "bias": e.mean(), "MAE": e.abs().mean(), "rank": e.abs().rank(axis=1).mean()})
    if by is not None: out = pd.concat([out, e.pow(2).groupby(R[by]).mean().pow(0.5).T], axis=1)
    return out.sort_values("RMSE")
def cell_rmse(R, cols, keys=("data", "mode", "n")):
    e = R[cols].sub(R["H"], axis=0); return e.pow(2).groupby([R[k] for k in keys]).mean().pow(0.5)
def boot_ratio(R, ours, base, cluster="data", B=4000, seed=0, keys=("data", "mode", "n")):
    """cluster bootstrap of RMSE(ours)/RMSE(base) over clusters (default: datasets); cells are (data, mode, n)."""
    rng = np.random.default_rng(seed); e2 = R[[ours, base]].sub(R["H"], axis=0).pow(2)
    g = e2.groupby(R[cluster]).agg(["sum", "count"]); cl = g.index.values
    so, sb, cnt = g[(ours, "sum")].values, g[(base, "sum")].values, g[(ours, "count")].values
    r0 = np.sqrt(so.sum() / cnt.sum()) / np.sqrt(sb.sum() / cnt.sum()); rs = []
    for _ in range(B):
        k = rng.integers(0, len(cl), len(cl)); rs.append(np.sqrt(so[k].sum() / cnt[k].sum()) / np.sqrt(sb[k].sum() / cnt[k].sum()))
    return r0, np.percentile(rs, 2.5), np.percentile(rs, 97.5)
