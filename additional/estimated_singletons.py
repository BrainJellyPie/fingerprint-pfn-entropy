"""Classical estimates of counts without singletons after the number of singletons has been estimated from the categories seen two, three and four times,
f1 = 4 f2^2 / (3 f3) - f2 f3 / (2 f4) (Chiu and Chao, PeerJ 4, e1634, 2016). If f3 or f4 is zero, both are increased by one.
Usage: python estimated_singletons.py test_iid,confirmation,second_iid"""

import os
import sys
import pickle
import pathlib
import numpy as np

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK
import core
from concurrent.futures import ProcessPoolExecutor

B = core.base


def singletons(v, m):
    f = lambda k: float(m[v == k].sum())
    f2, f3, f4 = f(2), f(3), f(4)
    if f3 * f4 == 0:
        f3, f4 = f3 + 1, f4 + 1
    return max(int(round(4 * f2**2 / (3 * f3) - f2 * f3 / (2 * f4))), 0)


def compute(fps):
    out = []
    for v, m in fps:
        k = v > 1
        if m[k].sum() < 2:
            out.append((np.nan,) * 4)
            continue
        f1 = singletons(v[k], m[k])
        v2, m2 = (np.r_[1, v[k]], np.r_[f1, m[k]]) if f1 else (v[k], m[k])
        n = int((v2 * m2).sum())
        c = B.h_cwj(v2, m2, n)
        u = B.h_unseen(v2, m2, n)
        out.append((B.h_cs(v2, m2, n), c, u if np.isfinite(u) else c, f1))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        for st in sys.argv[1].split(","):
            fps = pickle.load(open(f"{WORK}/fingerprints_{st}.pkl", "rb"))
            x = np.array([y for r in ex.map(compute, [fps[i : i + 30] for i in range(0, len(fps), 30)]) for y in r])
            np.save(f"{WORK}/estimated_singletons_{st}.npy", x)
            print(st, len(x), "samples")
