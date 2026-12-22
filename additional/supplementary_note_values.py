"""Numbers given in the text of the Supplementary Notes: sample-size factors on all sets of independent samples, PYM without its replacement value, calibration of the intervals on related sources,
mode selection by a permutation test, estimates of the known-alphabet variant above log K, related development streams and calibration weights of the stream mode.
Usage: python supplementary_note_values.py   (after collect_tables_55_69.py and collect_tables_70_78.py)"""

import sys, pathlib, pickle, numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import MODELS, RESULTS
import core, model as pfn, analysis
from collect_tables_55_69 import PROPOSED, WINDOW, CLASSICAL

X = pd.read_pickle(f"{RESULTS}/predictions_all_samples.pkl")
U = pd.read_pickle(f"{RESULTS}/natural_units.pkl")
S = pd.read_pickle(f"{RESULTS}/estimates_streams.pkl")
rmse = lambda e: float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))
er = lambda g, c: rmse(g[c] - g["H"])
NS = [100, 300, 1000, 3000, 10000, 30000]


def factor(g, c):
    """Median over the data sets of the sample size at which c reaches the RMSE of Fingerprint-PFN at n, divided by n."""
    out = []
    for n in NS[:-1]:
        v = []
        for _, d in g.groupby("data"):
            t = er(d[d["n"] == n], PROPOSED)
            y = [er(d[d["n"] == m], c) for m in NS]
            if y[0] <= t:
                v.append(-np.inf)
                continue
            k = next((i for i in range(1, len(NS)) if y[i] <= t), None)
            v.append(
                NS[-1] / n
                if k is None
                else np.exp(np.interp(np.log(t), np.log([y[k], y[k - 1]]), np.log([NS[k], NS[k - 1]]))) / n
            )
        out.append(round(float(max(np.median(v), NS[0] / n)), 1))
    return out


def calibration_on_other_sources(kind):
    """Coverage and median width when the conformal correction comes from the other sources of the same kind at the same n."""
    g = U[U["set"] == kind].copy()
    s = np.maximum(g["interval low"] - g["H"], g["H"] - g["interval high"])
    covered, w = [], []
    for (d, n), q in g.groupby(["data", "n"]):
        o = s[(g["n"] == n) & (g["data"] != d)].values
        c = np.quantile(o, min(1.0, np.ceil(0.9 * (len(o) + 1)) / len(o)))
        covered.append(((q["interval low"] - c <= q["H"]) & (q["H"] <= q["interval high"] + c)).mean())
        w.append((n, (q["interval high"] - q["interval low"] + 2 * c).median()))
    pooled = ((g["interval low"] <= g["H"]) & (g["H"] <= g["interval high"])).groupby(g["n"]).mean().round(2).to_dict()
    h = pd.DataFrame({"n": [n for n, _ in w], "covered": covered, "w": [x for _, x in w]}).groupby("n").mean().round(2)
    return pooled, h["covered"].to_dict(), h["w"].to_dict()


if __name__ == "__main__":
    for st in ("test_iid", "confirmation", "second_iid"):
        g = X[X["set"] == st]
        print("sample-size factor", st, "Unseen", factor(g, "Unseen"))
    for st in ("test_iid", "confirmation", "second_iid", "test_stream", "second_stream"):
        for md, g in X[X["set"] == st].groupby("mode"):
            z = g["pairs"] == 0
            m = np.median(g[["Chao–Shen", "CWJ", "Unseen"]].values, 1)
            p = np.where(z, m, g["PYM"])
            o = er(g, PROPOSED)
            b = min(CLASSICAL, key=lambda c: er(g, c))
            q = min([er(g, c) for c in CLASSICAL if c != "PYM"] + [rmse(p - g["H"])])
            print(
                "PYM with the robust center in place of log n for samples without repeats",
                st,
                md,
                "PYM %.3f, best classical %s %.3f, ratio %.2f, ratio with log n %.2f"
                % (rmse(p - g["H"]), b, q, o / q, o / er(g, b)),
            )
    for k in ("languages", "communities", "repertoires"):
        print(
            "coverage by n, pooled and calibrated on the other sources, and width", k, *calibration_on_other_sources(k)
        )
    for st in ("test_stream", "second_stream"):
        g = S[S["set"] == st]
        w = g["mode"] == WINDOW
        r = np.where(g["p"] <= 0.05, g[PROPOSED], g["i.i.d. mode"])
        _, F, _, _ = analysis.load_eval(st)
        z = np.where(F[:, pfn.ORDER_INPUTS[0] + core.ORDER_NAMES.index("zmax")] > 3, g[PROPOSED], g["i.i.d. mode"])
        print(
            "selection",
            st,
            "windows chosen %.0f%%, random order chosen %.1f%%; RMSE on windows: permutation test %.3f, z-score rule %.3f, stream mode %.3f; random order: permutation test %.3f, z-score rule %.3f, i.i.d. mode %.3f"
            % (
                100 * (g["p"][w] <= 0.05).mean(),
                100 * (g["p"][~w] <= 0.05).mean(),
                *[
                    rmse((np.asarray(v) - g["H"].values)[k])
                    for k, vs in ((w.values, (r, z, g[PROPOSED])), (~w.values, (r, z, g["i.i.d. mode"])))
                    for v in vs
                ],
            ),
        )
    interval, tasks = [
        pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))["interval_stream"],
        [pfn.load_tasks((q,)) for q in ("heldout", "multiscale_heldout")],
    ]
    Fh, Eh, Hh = [np.concatenate([q[j] for q in tasks]) for j in range(3)]
    multi = np.r_[np.zeros(len(tasks[0][2]), bool), np.ones(len(tasks[1][2]), bool)]
    k = np.random.default_rng(0).permutation(len(Hh))[: len(Hh) // 2]
    lo, hi = interval.quantiles(Fh[k], Eh[k])
    sc = np.maximum(lo - Hh[k], Hh[k] - hi)
    weight = np.where(multi[k], 0.2 / multi[k].mean(), 0.8 / (~multi[k]).mean())
    o = np.argsort(sc)
    cum = np.cumsum(weight[o]) / weight.sum()
    print(
        "conformal correction of the stream mode %.3f, with the shares of the training tasks %.3f"
        % (interval.correction, sc[o][np.searchsorted(cum, 0.9)])
    )
    MK = pickle.load(open(MODELS + "/fingerprint_pfn_k.pkl", "rb"))["known_k"]
    for st in ("test_iid", "confirmation", "second_iid"):
        R, F, E, _ = analysis.load_eval(st)
        K = R["K"].values.astype(float)
        p = np.mean([m.predict_known_k(F, E, K) for m in MK], 0)
        print(
            "known K",
            st,
            "above log K %.1f%%, RMSE %.3f, bounded at log K %.3f"
            % (100 * (p > np.log(K)).mean(), rmse(p - R["H"]), rmse(np.minimum(p, np.log(K)) - R["H"])),
        )
    R, F, E, _ = analysis.load_eval("confirmation")
    A = pd.read_pickle(f"{RESULTS}/predictions_confirmation.pkl")
    K = A["A"].values.astype(float)
    p = np.mean([m.predict_known_k(F, E, K) for m in MK], 0)
    print(
        "alphabet size as K, confirmation: above log K %.1f%%, RMSE %.3f, bounded at log K %.3f"
        % (100 * (p > np.log(K)).mean(), rmse(p - R["H"]), rmse(np.minimum(p, np.log(K)) - R["H"]))
    )
    Z = pd.read_pickle(f"{RESULTS}/zipf_mandelbrot_sizes.pkl")
    for n, g in Z.groupby("n"):
        t = [
            (
                min(CLASSICAL, key=lambda c: er(q, c))
                if min(er(q, c) for c in CLASSICAL) < er(q, "full prior")
                else PROPOSED
            )
            for _, q in g.groupby(["s", "ratio"])
        ]
        print(
            "Zipf-Mandelbrot settings at n =",
            n,
            len(t),
            "most accurate:",
            pd.Series(t).value_counts().to_dict(),
            "settings with a lower error of PYM",
            sum(er(q, "PYM") < er(q, "full prior") for _, q in g.groupby(["s", "ratio"])),
        )
    D = pd.read_pickle(f"{RESULTS}/estimates_tables.pkl")
    D = D[D["set"] == "repertoires"]
    HR = D.groupby("data")["H"].first()
    for c in (PROPOSED, "few categories", "CWJ"):
        A, B = [{d: g[c].values for d, g in D[D["n"] == n].groupby("data")} for n in (1000, 10000)]
        print(
            "repertoires with 1,000 and 10,000 receptors, reversed pairs",
            c,
            "%.1f%%"
            % (
                100
                * np.mean(
                    [
                        (x[i][:, None] < y[j][None]).mean()
                        for i in HR.index
                        for j in HR.index
                        if HR[i] > HR[j]
                        for x, y in ((A, B), (B, A))
                    ]
                )
            ),
        )
    w = X["mode"] == WINDOW
    for lab, g in (
        ("E. coli streams", X[w & X["data"].str.contains("coli .*stream", regex=True)]),
        ("works of fiction and Python libraries", X[w & (X["set"] == "test_stream") & ~X["data"].str.contains("coli")]),
        ("second confirmation", X[w & (X["set"] == "second_stream")]),
    ):
        b = min(CLASSICAL, key=lambda c: er(g, c))
        print(
            lab,
            g["data"].nunique(),
            "RMSE %.3f, best classical %s %.3f, ratio %.2f"
            % (er(g, PROPOSED), b, er(g, b), er(g, PROPOSED) / er(g, b)),
        )
