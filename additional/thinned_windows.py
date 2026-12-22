"""Fingerprints of the stored evaluation samples and a correction of windows that keeps every g-th token.
The samples are drawn again with the seeds of code/eval_samples.py and compared with the stored features.
Usage: python thinned_windows.py test_iid,dev_stream,test_stream,confirmation"""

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
import core, evalsets, eval_samples, eval_confirmation
from concurrent.futures import ProcessPoolExecutor

GAPS = (2, 4, 8, 16, 32)
EST = ("Chao-Shen", "Chao-Wang-Jost", "Unseen")


def fingerprint_of(s):
    return core.fingerprint(np.bincount(np.unique(s, return_inverse=True)[1]))


def thinned(s):
    """Chao-Shen, CWJ and Unseen on every g-th token of a window."""
    out = {}
    for g in GAPS:
        t = s[::g]
        if len(t) < 10:
            continue
        v, m = fingerprint_of(t)
        n = int((v * m).sum())
        u = core.base.h_unseen(v, m, n)
        c = core.base.h_cwj(v, m, n)
        out[g] = (core.base.h_cs(v, m, n), c, u if np.isfinite(u) else c)
    return out


def compute(a):
    st, name, seed = a
    rng = np.random.default_rng(seed)
    fps, th, Fs = [], [], []
    if st in ("test_iid", "dev_iid"):
        p = evalsets.iid_sets(st.split("_")[0])[name]
        cdf = np.cumsum(p)
        cdf[-1] = 1.0
        for n in eval_samples.NS:
            for r in range(eval_samples.REPS):
                s = core._draw(cdf, rng, n)
                fps.append(fingerprint_of(s))
                Fs.append(eval_samples.evaluate_sample(s, 0, len(p), rng)[0])
                th.append(None)
    elif st == "confirmation":
        p, A = eval_confirmation.confirmation_sets()[name]
        cdf = np.cumsum(p)
        cdf[-1] = 1.0
        for n in eval_samples.NS:
            for r in range(20):
                s = core._draw(cdf, rng, n)
                fps.append(fingerprint_of(s))
                _, t2 = np.unique(s, return_inverse=True)
                Fs.append(core.features(t2, rng)[0])
                th.append(None)
    else:
        tok = (second_sets.streams() if st == "second_stream" else evalsets.stream_sets(st.split("_")[0]))[name]
        c = np.bincount(tok)
        c = c[c > 0]
        N = int(c.sum())
        for md in ("contiguous window", "random tokens"):
            for n in eval_samples.NS:
                for r in range(eval_samples.REPS):
                    s = (
                        tok[(s0 := int(rng.integers(0, N - n))) : s0 + n]
                        if md == "contiguous window"
                        else tok[rng.integers(0, N, n)]
                    )
                    fps.append(fingerprint_of(s))
                    Fs.append(eval_samples.evaluate_sample(s, 0, len(c), rng)[0])
                    th.append(thinned(s) if md == "contiguous window" else None)
    return fps, th, np.array(Fs)


if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        names = list(pd.unique(pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl")["data"]))
        base = {
            "dev_iid": 41000,
            "test_iid": 42000,
            "dev_stream": 43000,
            "test_stream": 44000,
            "confirmation": 45000,
            "second_stream": 61000,
        }[st]
        with ProcessPoolExecutor() as ex:
            res = list(ex.map(compute, [(st, nm, base + i) for i, nm in enumerate(names)]))
        F = np.vstack([r[2] for r in res])
        F0 = np.load(f"{WORK}/eval_{st}.npz")["F"]
        core.compare_with_stored(F, F0, st)
        pickle.dump([x for r in res for x in r[0]], open(f"{WORK}/fingerprints_{st}.pkl", "wb"))
        pickle.dump([x for r in res for x in r[1]], open(f"{WORK}/thinned_{st}.pkl", "wb"))
        print(st, len(F), "samples")
