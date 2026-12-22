"""Prediction intervals calibrated separately for each family of distributions and range of sample sizes.
For a range of sample sizes, the conformal correction is the largest of the corrections that give 90% coverage within the single families of the task prior.
The corrections are added to models/fingerprint_pfn.pkl.
Usage: python family_calibration.py"""

import sys
import pathlib
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS, RESULTS
import model as pfn

EDGES = np.log([300.5, 3000.5])
ALPHA = 0.1
final = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))
if "interval_iid" not in final:
    final.update(pickle.load(open(f"{WORK}/intervals.pkl", "rb")))


def level(s):
    k = int(np.ceil((1 - ALPHA) * (len(s) + 1)))
    return float(np.sort(s)[min(k, len(s)) - 1])


def corrections(iv, F, E, H, fam):
    """One correction for each range of sample sizes, from a random half of the held-out tasks."""
    cal = np.random.default_rng(0).permutation(len(H))[: len(H) // 2]
    lo, hi = iv.quantiles(F[cal], E[cal])
    s = np.maximum(lo - H[cal], H[cal] - hi)
    b = np.digitize(F[cal, 0], EDGES)
    f = np.asarray(fam)[cal]
    G = {(j, k): s[(b == j) & (f == k)] for j in range(3) for k in np.unique(f)}
    return np.array([max(level(v) for (i, k), v in G.items() if i == j and len(v) >= 20) for j in range(3)]), {
        j: {k: len(v) for (i, k), v in G.items() if i == j} for j in range(3)
    }


if __name__ == "__main__":
    F, E, H, M = pfn.load_tasks(("heldout",))
    Fm, Em, Hm, Mm = pfn.load_tasks(("multiscale_heldout",))
    i = (M["mode"] == "iid").values
    q1, n1 = corrections(final["interval_iid"], F[i], E[i], H[i], M["fam"].values[i])
    q2, n2 = corrections(
        final["interval_stream"],
        np.vstack([F, Fm]),
        np.vstack([E, Em]),
        np.r_[H, Hm],
        np.r_[M["fam"].values, Mm["fam"].values],
    )
    saved = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))
    saved.update(
        {k: final[k] for k in ("interval_iid", "interval_stream")},
        family_calibration=(EDGES, {"iid": q1, "stream": q2}),
    )
    pickle.dump(saved, open(MODELS + "/fingerprint_pfn.pkl", "wb"))
    print("i.i.d. mode", q1.round(3), "pooled", round(final["interval_iid"].correction, 3), n1[0])
    print("stream mode", q2.round(3), "pooled", round(final["interval_stream"].correction, 3), n2[0])
    out = []
    for st in (
        "test_iid",
        "test_stream",
        "confirmation",
        "second_iid",
        "second_stream",
        "corpora",
        "languages",
        "communities",
        "repertoires",
        "plots",
    ):
        z = np.load(f"{WORK}/eval_{st}.npz")
        X, Ex = z["F"], pfn.fill_missing(z["E"])
        d = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl").reset_index(drop=True)
        w = (d["mode"] == "contiguous window").values if "mode" in d else np.zeros(len(d), bool)
        b = np.digitize(X[:, 0], EDGES)
        (l1, h1), (l2, h2) = final["interval_iid"].quantiles(X, Ex), final["interval_stream"].quantiles(X, Ex)
        lo, hi = np.where(w, l2 - q2[b], l1 - q1[b]), np.where(w, h2 + q2[b], h1 + q1[b])
        p1, p2 = final["interval_iid"].correction, final["interval_stream"].correction
        out.append(
            d[["data", "n", "H"]].assign(
                set=st + np.where(w, ", windows", ""),
                low=lo,
                high=hi,
                low0=np.where(w, l2 - p2, l1 - p1),
                high0=np.where(w, h2 + p2, h1 + p1),
            )
        )
    D = pd.concat(out, ignore_index=True)
    D.to_pickle(f"{RESULTS}/family_calibration.pkl")
    c = lambda g, a, b: 100 * ((g[a] <= g["H"]) & (g["H"] <= g[b])).mean()
    for s, g in D.groupby("set"):
        print(
            s,
            "coverage %.0f (pooled %.0f), median width %.2f (%.2f)"
            % (
                c(g, "low", "high"),
                c(g, "low0", "high0"),
                (g["high"] - g["low"]).median(),
                (g["high0"] - g["low0"]).median(),
            ),
            (
                {int(n): (round(c(h, "low", "high")), round(c(h, "low0", "high0"))) for n, h in g.groupby("n")}
                if s != "plots"
                else {k: (round(c(h, "low", "high")), round(c(h, "low0", "high0"))) for k, h in g.groupby("data")}
            ),
        )
