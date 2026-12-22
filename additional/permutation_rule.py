"""Selection of the mode with a permutation test for dependence between tokens.
The test statistic is the largest absolute z-score of the order features, and its p-value comes from 39 random permutations of the sample.
The stream mode is used when the p-value is at most 0.05. The windows are drawn again with the seeds of the evaluation scripts,
and samples in random order are given by their counts.
Usage: python permutation_rule.py   (after second_confirmation_samples.py and thinned_windows.py)"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
import second_confirmation_sets as second_sets
from paths import WORK
import core, evalsets, eval_samples
from concurrent.futures import ProcessPoolExecutor

R = 39


def statistics(tok, K, order):
    s = [x for m in (2, 4, 8, 16) if len(tok) // m >= 2 for x in core._seg_stats(tok, K, m, order)]
    t = tok[order]
    return s + [core._overlap(tok, order), (t[1:] == t[:-1]).mean()]


def pvalue(tok, rng):
    tok = np.unique(tok, return_inverse=True)[1]
    K, n = int(tok.max()) + 1, len(tok)
    S = np.array([statistics(tok, K, np.arange(n))] + [statistics(tok, K, rng.permutation(n)) for _ in range(R)])
    z = np.abs((S - S.mean(0)) / (S.std(0, ddof=1) + 1e-12)).max(1)
    return (z >= z[0] - 1e-12).mean()


def windows(a):
    st, name, seed = a
    rng = np.random.default_rng(seed)
    r2 = np.random.default_rng((97, seed))
    tok = (second_sets.streams() if st == "second_stream" else evalsets.stream_sets(st.split("_")[0]))[name]
    N = len(tok)
    K = len(np.unique(tok))
    p, F = [], []
    for n in eval_samples.NS:
        for r in range(eval_samples.REPS):
            s = tok[(s0 := int(rng.integers(0, N - n))) : s0 + n]
            F.append(eval_samples.evaluate_sample(s, 0, K, rng)[0])
            p.append(pvalue(s, r2))
    return p, np.array(F)


def shuffled(a):
    seed, fps = a
    rng = np.random.default_rng(seed)
    out = []
    for v, m in fps:
        c = np.repeat(v, m.astype(int))
        out.append(pvalue(rng.permutation(np.repeat(np.arange(len(c)), c)), rng))
    return out


if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor() as ex:
        for st in ("test_stream", "second_stream"):
            M = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl").reset_index(drop=True)
            w = (M["mode"] == "contiguous window").values
            F0 = np.load(f"{WORK}/eval_{st}.npz")["F"][w]
            fps = pickle.load(open(f"{WORK}/fingerprints_{st}.pkl", "rb"))
            res = list(
                ex.map(
                    windows,
                    [
                        (st, nm, {"test_stream": 44000, "second_stream": 61000}[st] + i)
                        for i, nm in enumerate(pd.unique(M["data"]))
                    ],
                )
            )
            F = np.vstack([r[1] for r in res])
            core.compare_with_stored(F, F0, st, rtol=1e-3, atol=1e-3)
            p = np.empty(len(M))
            p[w] = [x for r in res for x in r[0]]
            f = [x for x, k in zip(fps, w) if not k]
            p[~w] = [
                x
                for r in ex.map(shuffled, [((98, len(st), i), f[i : i + 30]) for i in range(0, len(f), 30)])
                for x in r
            ]
            out[st] = p
        for st in ("dev_iid", "test_iid", "confirmation", "second_iid"):
            f = pickle.load(open(f"{WORK}/fingerprints_{st}.pkl", "rb"))
            out[st] = np.array(
                [
                    x
                    for r in ex.map(shuffled, [((99, len(st), i), f[i : i + 30]) for i in range(0, len(f), 30)])
                    for x in r
                ]
            )
            print(st, "share with p <= 0.05: %.3f" % (out[st] <= 0.05).mean())
    pickle.dump(out, open(f"{WORK}/permutation_rule.pkl", "wb"))
