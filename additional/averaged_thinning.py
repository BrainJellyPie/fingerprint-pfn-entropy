"""Estimates averaged over independent random thinnings of the same sample, and their spread.
Usage: python averaged_thinning.py   (after thinned_windows.py)"""

import os
import sys
import pathlib
import pickle
import numpy as np
import pandas as pd

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS, RESULTS
import fingerprint_pfn
from concurrent.futures import ProcessPoolExecutor

R = 32


def compute(a):
    seed, fps = a
    rng = np.random.default_rng(seed)
    return [fingerprint_pfn.thinning(np.repeat(v, m.astype(int)), rng, R) for v, m in fps]


if __name__ == "__main__":
    import model as pfn

    final = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))
    out = []
    ex = ProcessPoolExecutor()
    for j, st in enumerate(("test_iid", "test_stream", "confirmation", "second_iid", "second_stream")):
        z = np.load(f"{WORK}/eval_{st}.npz")
        F, E = z["F"], pfn.fill_missing(z["E"])
        M = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl").reset_index(drop=True)
        w = (M["mode"] == "contiguous window").values
        fps = pickle.load(open(f"{WORK}/fingerprints_{st}.pkl", "rb"))
        D = np.array(
            [x for r in ex.map(compute, [((91, j, i), fps[i : i + 50]) for i in range(0, len(fps), 50)]) for x in r]
        )
        P = np.empty((R, len(F)))
        for r in range(R):
            G = F.copy()
            G[:, pfn.THINNING_INPUTS] = D[:, r]
            P[r] = final["iid"].predict(G, E)
            if w.any():
                P[r][w] = final["stream"].predict(G[w], E[w])
        d = M[["data", "mode", "n", "H"]].assign(
            set=st, average=P.mean(0), spread=P.std(0, ddof=1), **{f"thinning {r + 1}": P[r] for r in range(R)}
        )
        out.append(d)
    pd.concat(out, ignore_index=True).to_pickle(f"{RESULTS}/averaged_thinning.pkl")
