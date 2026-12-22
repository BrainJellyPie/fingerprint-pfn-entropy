"""NSB averaged over the number of categories up to 20,000, the information that the restricted task prior uses, on the sources with few categories.
Usage: python few_categories_nsb.py   (after limited_categories.py)"""

import os, pickle, numpy as np, pandas as pd

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import nsb_over_k
from paths import WORK
from concurrent.futures import ProcessPoolExecutor

LIMIT = 20000


def averaged(f):
    """Estimates for 25 values of K up to the limit, weighted by the evidence of the counts; log K is uniform as in the task prior."""
    v, m = f
    n = int((v * m).sum())
    Ko = max(float(m.sum()), 5.0)
    g = np.unique(np.r_[Ko, np.geomspace(min(Ko * 1.02, LIMIT), LIMIT, 24)])
    r = np.array([nsb_over_k.nsb(v, m, n, K) for K in g])
    l = r[:, 2] + np.log(np.gradient(np.log(g))) if len(g) > 1 else r[:, 2]
    w = np.exp(l - l.max())
    return float((w * r[:, 0]).sum() / w.sum())


if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor() as ex:
        for st in ("test_iid", "confirmation", "second_iid", "communities", "repertoires", "plots"):
            fps = pickle.load(open(f"{WORK}/fingerprints_{st}.pkl", "rb"))
            M = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl").reset_index(drop=True)
            k = np.flatnonzero(M["K"].astype(float) <= LIMIT)
            x = np.full(len(M), np.nan)
            x[k] = list(ex.map(averaged, [fps[i] for i in k], chunksize=20))
            out[st] = x
            print(st, len(k), "RMSE %.3f" % np.sqrt(np.mean((x[k] - M["H"].values[k]) ** 2)))
    pickle.dump(out, open(f"{WORK}/few_categories_nsb.pkl", "wb"))
