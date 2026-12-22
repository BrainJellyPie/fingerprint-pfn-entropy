"""Bootstrap standard deviation of the CWJ estimate, with the bootstrap assemblage of Chao, Wang and Jost: the observed categories receive coverage-adjusted probabilities,
and the estimated number of unseen categories shares the remaining probability equally.
Usage: python bootstrap_intervals.py test_iid,confirmation,second_iid,test_stream,second_stream"""

import os
import sys
import pickle
import numpy as np

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK
import core
from concurrent.futures import ProcessPoolExecutor

B = 50


def standard_deviation(v, m, rng):
    n = int((v * m).sum())
    x = np.repeat(v, m.astype(int)).astype(float)
    f1, f2 = float(m[v == 1].sum()), float(m[v == 2].sum())
    f0 = (n - 1) / n * (f1**2 / (2 * f2) if f2 > 0 else f1 * (f1 - 1) / 2)
    A = (
        (n - 1) * f1 / ((n - 1) * f1 + 2 * f2)
        if f2 > 0
        else (n - 1) * (f1 - 1) / ((n - 1) * (f1 - 1) + 2) if f1 > 1 else 0.0
    )
    C = 1 - f1 / n * A
    q = x / n
    w = (1 - q) ** n
    lam = (1 - C) / (q * w).sum() if (q * w).sum() > 0 and C < 1 else 0.0
    p = np.clip(q * (1 - lam * w), 0, None)
    f0 = max(int(np.ceil(f0)), 1) if C < 1 else 0
    r = 1 - p.sum() if f0 else 0.0
    r = min(max(r, 0.0), 1.0)
    h = []
    for _ in range(B):
        u = rng.binomial(n, r) if r > 0 else 0
        c = rng.multinomial(n - u, p / p.sum()) if n > u else np.zeros(1, int)
        c = c[c > 0]
        if u:
            c = np.r_[c, np.unique(rng.integers(0, f0, u), return_counts=True)[1]]
        v2, m2 = core.fingerprint(c)
        h.append(core.base.h_cwj(v2, m2, n))
    return np.std(h, ddof=1)


def compute(a):
    fps, seed = a
    rng = np.random.default_rng(seed)
    return [standard_deviation(v, m, rng) for v, m in fps]


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        for st in sys.argv[1].split(","):
            fps = pickle.load(open(f"{WORK}/fingerprints_{st}.pkl", "rb"))
            s = np.array(
                [x for r in ex.map(compute, [(fps[i : i + 40], [81, i]) for i in range(0, len(fps), 40)]) for x in r]
            )
            np.save(f"{WORK}/cwj_sd_{st}.npy", s)
            print(st, len(s), "samples")
