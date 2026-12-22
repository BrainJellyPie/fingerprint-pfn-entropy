"""Chao-Shen and CWJ estimates of windows with a coverage estimated between blocks.
A window is divided into blocks of equal length. The share of the tokens of a block whose category also occurs in another block estimates the coverage without assuming independent tokens.
Chao-Shen then uses this coverage in place of 1 - f1/n. The windows are drawn again with the seeds of the evaluation scripts.
Usage: python block_coverage.py test_stream,second_stream"""

import os
import sys
import numpy as np
import pandas as pd

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import second_confirmation_sets as second_sets
from paths import WORK
import core, evalsets, eval_samples
from concurrent.futures import ProcessPoolExecutor

BLOCKS = (5, 10, 20)


def coverage(t, B):
    b = np.minimum(np.arange(len(t)) * B // len(t), B - 1)
    K = t.max() + 1
    pairs = np.unique(t.astype(np.int64) * B + b) // B
    nb = np.bincount(pairs, minlength=K)
    return float((nb[t] > 1).mean())


def chao_shen(v, m, n, C):
    C = min(max(C, 1 / n), 1 - 1 / (10 * n))
    p = C * v / n
    return float(-(m * p * np.log(p) / (1 - (1 - p) ** n)).sum())


def compute(a):
    st, name, seed = a
    rng = np.random.default_rng(seed)
    out = []
    tok = (second_sets.streams() if st == "second_stream" else evalsets.stream_sets(st.split("_")[0]))[name]
    c = np.bincount(tok)
    c = c[c > 0]
    N = int(c.sum())
    for n in eval_samples.NS:
        for r in range(eval_samples.REPS):
            s = tok[(s0 := int(rng.integers(0, N - n))) : s0 + n]
            t = np.unique(s, return_inverse=True)[1]
            v, m = core.fingerprint(np.bincount(t))
            F, E, _, _ = eval_samples.evaluate_sample(s, 0, len(c), rng)
            out.append(
                dict(
                    data=name,
                    n=n,
                    rep=r,
                    N=N,
                    plug=float(core.true_H(c / N)),
                    plug_in=float(E[0]),
                    **{f"blocks {B}": chao_shen(v, m, n, coverage(t, B)) for B in BLOCKS},
                    **{f"coverage {B}": coverage(t, B) for B in BLOCKS},
                )
            )
    return out


if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        M = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl")
        names = list(pd.unique(M["data"]))
        base = {"test_stream": 44000, "second_stream": 61000}[st]
        with ProcessPoolExecutor() as ex:
            d = pd.DataFrame(
                [x for r in ex.map(compute, [(st, nm, base + i) for i, nm in enumerate(names)]) for x in r]
            )
        E = np.load(f"{WORK}/eval_{st}.npz")["E"][:, 0][(M["mode"] == "contiguous window").values]
        d.to_pickle(f"{WORK}/block_coverage_{st}.pkl")
        core.compare_with_stored(d["plug_in"].values, E, st)
        print(st, len(d), "windows")
