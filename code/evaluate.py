"""Predictions of Fingerprint-PFN (i.i.d. and stream modes) on the development and test sets, and the summaries used in the tables."""
import os, sys, pickle, numpy as np, pandas as pd
from paths import DATA, WORK, MODELS, RESULTS, THIRD_PARTY, CODE
import model as MD, analysis as AN
OURS = "Fingerprint-PFN"
BASE = AN.BASELINES  # 12 classical estimators and NSB with the true K


def predict_sets(final):
    EXCH, STRM = final["EXCH"], final["STRM"]
    out = {}
    for st in ("dev_iid", "test_iid", "dev_stream", "test_stream"):
        R, F, E, BF = AN.load_eval(st)
        R["exch"] = EXCH.predict(F, E)
        R["stream"] = STRM.predict(F, E)
        P = np.array([m.predict(F, E) for m in EXCH.members]); R["exch_member_sd"] = P.std(0)
        P = np.array([m.predict(F, E) for m in STRM.members]); R["stream_member_sd"] = P.std(0)
        # declared mode: independent samples (iid sets, random tokens) -> exchangeable; contiguous windows -> stream
        contig = (R["mode"] == "contiguous window").values
        R[OURS] = np.where(contig, R["stream"], R["exch"])
        R["zmax"] = F[:, MD.G_ORD[0] + MD.core.ORDER_NAMES.index("zmax")]
        R["zmean"] = F[:, MD.G_ORD[0] + MD.core.ORDER_NAMES.index("zmean")]
        R["set"] = st
        out[st] = (R, F, E)
    return out


def table(R, cols, by=None):
    return AN.summ(R, cols, by=by)


def win_rate(R, ours, bases, keys=("data", "n")):
    c = AN.cell_rmse(R, [ours] + bases, keys=keys)
    return float((c[ours] <= c[bases].min(axis=1)).mean()), c


def mean_rank(R, cols):
    e = R[cols].sub(R["H"], axis=0).abs()
    return e.rank(axis=1).mean()


def savings(R, ours, base, ns=(100, 300, 1000, 3000, 10000, 30000)):
    """n' / n such that the baseline needs n' samples to match our RMSE at n (log-log interpolation)."""
    c = AN.cell_rmse(R, [ours, base], keys=("data", "n"))
    rows = []
    ln = np.log(np.array(ns, float))
    for d, g in c.groupby(level=0):
        g = g.droplevel(0).reindex(list(ns))
        lb = np.log(g[base].values)
        for n0, r0 in zip(ns, g[ours].values):
            lr = np.log(r0)
            if lr > lb[0]:          # worse than the baseline at the smallest n: factor below the grid
                rows.append(dict(data=d, n=n0, factor=np.nan, censored="below")); continue
            if lr < lb.min():       # better than the baseline anywhere on the grid: factor above the grid
                rows.append(dict(data=d, n=n0, factor=ns[-1] / n0, censored="above")); continue
            k = next(i for i in range(1, len(ns)) if lb[i] <= lr)   # first grid crossing
            x = ln[k - 1] + (lr - lb[k - 1]) * (ln[k] - ln[k - 1]) / (lb[k] - lb[k - 1])
            rows.append(dict(data=d, n=n0, factor=float(np.exp(x) / n0), censored=""))
    return pd.DataFrame(rows)


def interval_coverage(final, sets):
    """Share of samples whose 90% interval contains the true or reference entropy, and the median interval width, by set, input and n."""
    rows = []
    for st, (R, F, E) in sets.items():
        for md in R["mode"].unique():
            g = (R["mode"] == md).values; iv = final["INT_STRM" if md == "contiguous window" else "INT_EXCH"]
            lo, hi = iv.interval(F[g], E[g]); y = R["H"].values[g]; cov = (y >= lo) & (y <= hi); w = hi - lo
            for n in sorted(R["n"].unique()):
                k = R["n"].values[g] == n; rows.append(dict(set=st, mode=md, n=n, coverage=cov[k].mean(), width=np.median(w[k])))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import pickle
    from paths import MODELS, WORK
    final = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))
    out = predict_sets(final)
    pd.concat([R for R, _, _ in out.values()], ignore_index=True).to_pickle(WORK + "/predictions.pkl")
    for st, (R, _, _) in out.items():
        print(st, table(R, [OURS] + [b for b in BASE if b in R]).round(3).head(6), sep="\n")
    if "INT_EXCH" in final:     # 90% intervals from train.py
        sets = dict(out); R, F, E, _ = AN.load_eval("confirmation"); sets["fresh_iid"] = (R, F, E)
        interval_coverage(final, sets).to_csv(WORK + "/conformal_coverage.csv", index=False)
