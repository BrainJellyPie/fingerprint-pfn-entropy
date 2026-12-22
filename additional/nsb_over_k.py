"""NSB without knowledge of the number of categories K, and its posterior intervals.
fixed:     one value of K for all samples, K = 500,000; among the values KS it has the lowest RMSE on the held-out simulated tasks, which are printed for the set heldout.
averaged:  estimates for 25 values of K, weighted by the evidence of the counts and by the distribution of K in the task prior.
intervals: posterior mean and standard deviation of the entropy for a given K.
Usage: python nsb_over_k.py heldout,test_iid,test_stream,confirmation,second_iid,second_stream   (after thinned_windows.py and pym_estimates.py)
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK
from scipy.special import gammaln, digamma, polygamma
from concurrent.futures import ProcessPoolExecutor

KS = np.array([1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7, 1e8])
LB = np.linspace(np.log(1e-10), np.log(1e4), 500)
trigamma = lambda x: polygamma(1, x)


def nsb(v, m, n, K):
    """Posterior mean and standard deviation of the entropy, and the log evidence of the counts without category labels."""
    Ko = float(m.sum())
    K = float(max(K, Ko + 1e-9))
    b = np.exp(LB)[:, None]
    a = v.astype(float)[None] + b
    mu = m[None].astype(float)
    b1 = b[:, 0]
    U = K - Ko
    A = n + K * b1
    L = gammaln(K * b1) - gammaln(A) + (mu * (gammaln(a) - gammaln(b))).sum(1)
    w = L + np.log(np.maximum(K * trigamma(K * b1 + 1) - trigamma(b1 + 1), 1e-300)) + LB
    mean = digamma(A + 1) - ((mu * a * digamma(a + 1)).sum(1) + U * b1 * digamma(b1 + 1)) / A
    t = digamma(a + 1) - digamma(A + 2)[:, None]
    tu = digamma(b1 + 1) - digamma(A + 2)
    c = trigamma(A + 2)  # second moment of the entropy under a Dirichlet distribution
    pairs = (
        ((mu * a * t).sum(1) + U * b1 * tu) ** 2
        - (mu * a**2 * t**2).sum(1)
        - U * b1**2 * tu**2
        - c * (A**2 - (mu * a**2).sum(1) - U * b1**2)
    )
    s = (
        lambda x: x
        * (x + 1)
        * (
            (digamma(x + 2) - digamma(A + 2).reshape(-1, *[1] * (x.ndim - 1))) ** 2
            + trigamma(x + 2)
            - c.reshape(-1, *[1] * (x.ndim - 1))
        )
    )
    second = (pairs + (mu * s(a)).sum(1) + U * s(b1)) / (A * (A + 1))
    mx = w.max()
    p = np.exp(w - mx)
    z = p.sum()
    p = p / z
    e = (p * mean).sum()
    sd = np.sqrt(max((p * second).sum() - e**2, 0.0))
    return float(e), float(sd), float(mx + np.log(z) - np.log(np.log(K)) + gammaln(K + 1) - gammaln(U + 1))


def log_prior(K):
    return np.log(np.where(K <= 2e5, 0.88 / np.log(2e5 / 5), 0.12 / np.log(10)))  # density of log K in the task prior


def averaged(v, m, n):
    Ko = max(float(m.sum()), 5.0)
    g = np.unique(np.r_[Ko, np.geomspace(Ko * 1.02, max(2e6, Ko * 1.05), 24)])
    r = np.array([nsb(v, m, n, K) for K in g])
    l = r[:, 2] + log_prior(g) + np.log(np.gradient(np.log(g)))
    w = np.exp(l - l.max())
    return float((w * r[:, 0]).sum() / w.sum())


def grid(fps):
    return [[nsb(v, m, int((v * m).sum()), K)[0] for K in KS] for v, m in fps]


def fixed_true_and_averaged(a):
    fps, Kt = a
    out = []
    for (v, m), K in zip(fps, Kt):
        n = int((v * m).sum())
        f = nsb(v, m, n, 5e5)
        t = nsb(v, m, n, K)
        out.append((averaged(v, m, n), f[0], f[1], t[0], t[1]))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        for st in sys.argv[1].split(","):
            fps = pickle.load(open(f"{WORK}/fingerprints_{st}.pkl", "rb"))
            if st == "heldout":
                M = pd.DataFrame(pickle.load(open(f"{WORK}/tasks/heldout_meta.pkl", "rb")))
                K = M["S"][M["mode"] == "iid"].values.astype(float)
            else:
                K = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl")["K"].values.astype(float)
            if st == "heldout":
                H = np.load(f"{WORK}/tasks/heldout.npz")["H"][(M["mode"] == "iid").values]
                g = np.array([y for r in ex.map(grid, [fps[i : i + 50] for i in range(0, len(fps), 50)]) for y in r])
                print(
                    "RMSE by fixed K:",
                    {int(k): round(float(np.sqrt(np.mean((g[:, j] - H) ** 2))), 3) for j, k in enumerate(KS)},
                )
            x = np.array(
                [
                    y
                    for r in ex.map(
                        fixed_true_and_averaged, [(fps[i : i + 50], K[i : i + 50]) for i in range(0, len(fps), 50)]
                    )
                    for y in r
                ]
            )
            np.save(f"{WORK}/nsb_over_k_{st}.npy", x)
            print(st, len(x), "samples")
