"""Samples of 100,000 and 1,000,000 observations from the test distributions (three each), and Unseen alone on samples of 100,000 and 300,000 observations (20 each)."""

import os
import sys
import pickle
import warnings
import numpy as np

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK
import core, evalsets
from concurrent.futures import ProcessPoolExecutor

base = core.base


def compute(args):
    name, seed = args
    p = evalsets.iid_sets("test")[name]
    H = core.true_H(p)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    rng = np.random.default_rng(seed)
    out = []
    for n in (100000, 1000000):
        for r in range(3):
            tok = core._draw(cdf, rng, n)
            _, t2 = np.unique(tok, return_inverse=True)
            c = np.bincount(t2)
            v, m = core.fingerprint(c)
            F, E = core.features(t2, rng)
            out.append(
                dict(
                    kind="full",
                    data=name,
                    n=n,
                    rep=r,
                    H=H,
                    F=F,
                    E=E,
                    nsb_true_k=base.h_nsb(v, m, n, len(p)),
                )
            )
    for n in (100000, 300000):
        for r in range(20):
            tok = core._draw(cdf, rng, n)
            _, t2 = np.unique(tok, return_inverse=True)
            c = np.bincount(t2)
            v, m = core.fingerprint(c)
            out.append(dict(kind="unseen", data=name, n=n, rep=r, H=H, unseen=base.h_unseen(v, m, n)))
    return out


if __name__ == "__main__":
    names = list(evalsets.iid_sets("test").keys())
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(compute, [(nm, 61000 + i) for i, nm in enumerate(names)]))
    pickle.dump([x for r in res for x in r], open(f"{WORK}/robustness_large_samples.pkl", "wb"))
    print(sum(len(r) for r in res), "samples")
