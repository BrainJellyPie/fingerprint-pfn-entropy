"""Comparison of sources by contiguous windows of the same or of different length, with the entropies and the reversed pairs of all sources of the stream sets.
Usage: python window_pairs.py   (after weak_bursts.py and pym_estimates.py corpora)"""

import sys, pathlib, pickle, numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS
import analysis

SETS, WINDOW, PROPOSED = ("test_stream", "second_stream", "corpora"), "contiguous window", "Fingerprint-PFN"
SIZES = ((100, 1000), (300, 3000), (1000, 10000), (3000, 30000), (300, 300), (1000, 1000), (3000, 3000), (10000, 10000))


def windows():
    """Estimates of all methods for the windows of the 23 sources."""
    final, weak, out = (
        pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))["stream"],
        pickle.load(open(f"{WORK}/weak_bursts.pkl", "rb")),
        [],
    )
    for st in SETS:
        R, F, E, _ = analysis.load_eval(st)
        R = R.reset_index(drop=True)
        R[PROPOSED] = final.predict(F, E)
        R["with weak bursts"] = weak[st]
        R["set"] = st
        out.append(R[R["mode"] == WINDOW])
    return pd.concat(out, ignore_index=True)


def compare(D, c, a, b):
    """RMSE of the difference between two sources and share of reversed pairs, over all pairs and both assignments of the two lengths."""
    H = D.groupby("data")["H"].first()
    A, B = [{d: g[c].values for d, g in D[D["n"] == n].groupby("data")} for n in (a, b)]
    q, bad = [], []
    for hi in H.index:
        for lo in H.index:
            if H[hi] > H[lo]:
                for x, y in ((A, B), (B, A)):
                    d = x[hi][:, None] - y[lo][None]
                    q.append(((d - H[hi] + H[lo]) ** 2).mean())
                    bad.append((d < 0).mean())
    return float(np.sqrt(np.mean(q))), float(np.mean(bad))


if __name__ == "__main__":
    D = windows()
    D.to_pickle(f"{WORK}/windows_all_sources.pkl")
    cols = [c for c in D.columns if c in analysis.BASELINES or c in (PROPOSED, "with weak bursts")]
    T = {(c, a, b): compare(D, c, a, b) for c in cols for a, b in SIZES}
    pickle.dump(T, open(f"{WORK}/window_pairs.pkl", "wb"))
    for j, f in ((0, "%.3f"), (1, "%.3f")):
        print(pd.DataFrame({f"{a}/{b}": {c: f % T[(c, a, b)][j] for c in cols} for a, b in SIZES}).to_string())
