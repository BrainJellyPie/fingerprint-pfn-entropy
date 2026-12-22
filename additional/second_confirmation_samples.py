"""Evaluation samples of the second confirmation set, with the design of code/eval_samples.py.
Usage: python second_confirmation_samples.py streams|tables|corpora"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
import second_confirmation_sets as second_sets
from paths import WORK
import core, eval_samples
from concurrent.futures import ProcessPoolExecutor


def compute(a):
    kind, name, seed = a
    rng = np.random.default_rng(seed)
    out = []
    if kind == "tables":
        p = second_sets.tables()[name]
        H = core.true_H(p)
        cdf = np.cumsum(p)
        cdf[-1] = 1.0
        for n in eval_samples.NS:
            for r in range(eval_samples.REPS):
                s = core._draw(cdf, rng, n)
                fp = core.fingerprint(np.bincount(np.unique(s, return_inverse=True)[1]))
                F, E, segments, nsb = eval_samples.evaluate_sample(s, H, len(p), rng)
                out.append((F, E, segments, nsb, fp, dict(data=name, mode="iid sample", n=n, rep=r, H=H, K=len(p))))
    else:
        tok = (second_sets.streams() if kind == "streams" else second_sets.large_corpora())[name]
        c = np.bincount(tok)
        c = c[c > 0]
        N = int(c.sum())
        H = core.true_H(c / N) + (len(c) - 1) / (2 * N)
        for md in ("contiguous window", "random tokens"):
            for n in eval_samples.NS:
                for r in range(eval_samples.REPS):
                    s = (
                        tok[(s0 := int(rng.integers(0, N - n))) : s0 + n]
                        if md == "contiguous window"
                        else tok[rng.integers(0, N, n)]
                    )
                    fp = core.fingerprint(np.bincount(np.unique(s, return_inverse=True)[1]))
                    F, E, segments, nsb = eval_samples.evaluate_sample(s, H, len(c), rng)
                    out.append((F, E, segments, nsb, fp, dict(data=name, mode=md, n=n, rep=r, H=H, K=len(c), N=N)))
    return out


if __name__ == "__main__":
    kind = sys.argv[1]
    names = list(
        {"streams": second_sets.streams, "tables": second_sets.tables, "corpora": second_sets.large_corpora}[
            kind
        ]().keys()
    )
    base = {"streams": 61000, "tables": 62000, "corpora": 63000}[kind]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(compute, [(kind, nm, base + i) for i, nm in enumerate(names)]))
    rows = [x for r in res for x in r]
    name_of_set = {"streams": "second_stream", "tables": "second_iid", "corpora": "corpora"}[kind]
    np.savez(
        f"{WORK}/eval_{name_of_set}.npz",
        F=np.array([x[0] for x in rows]),
        E=np.array([x[1] for x in rows]),
        segments=np.array([x[2] for x in rows]),
        nsb_true_k=np.array([x[3] for x in rows]),
    )
    pickle.dump([x[4] for x in rows], open(f"{WORK}/fingerprints_{name_of_set}.pkl", "wb"))
    pd.DataFrame([x[5] for x in rows]).to_pickle(f"{WORK}/eval_{name_of_set}_meta.pkl")
    print(name_of_set, len(rows), "samples")
