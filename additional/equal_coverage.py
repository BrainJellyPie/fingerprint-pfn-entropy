"""Comparison of two samples after rarefaction to the same sample coverage, as in the coverage-based standardization of ecology.
For a sample of n observations and a rarefied size m = q n, the expected coverage is estimated by 1 - sum_k (c_k / n) (1 - q)^(c_k - 1) and the expected entropy follows code/expected_features.py.
Both samples of a pair are rarefied to the lower of their two coverages, and the pair is reversed when the rarefied entropies have the wrong order.
Usage: python equal_coverage.py"""

import sys, pathlib, pickle, numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK
import expected_features

Q = np.r_[np.geomspace(1 / 128, 0.98, 60)]
PAIRS = {
    "lang": ((500, 5000), (1000, 10000), (2000, 20000)),
    "communities": ((100, 1000), (300, 3000), (1000, 10000), (3000, 30000)),
    "repertoires": ((100, 1000), (300, 3000), (1000, 10000), (3000, 30000)),
}


def curve(v, m):
    v, m = np.asarray(v, np.int64), np.asarray(m, float)
    n = (v * m).sum()
    f1, f2 = m[v == 1].sum(), m[v == 2].sum()
    C = [1 - (m * v / n * np.exp((v - 1) * np.log1p(-q))).sum() for q in Q]
    h = [
        np.log(q * n) - (m * np.array([expected_features.expected_b_log_b(int(c), q) for c in v])).sum() / (q * n)
        for q in Q
    ]
    full = 1 - f1 / n * ((n - 1) * f1 / ((n - 1) * f1 + 2 * f2) if f1 + f2 else 0.0)
    return np.maximum.accumulate(np.r_[C, max(full, C[-1])]), np.r_[h, np.log(n) - (m * v * np.log(v)).sum() / n]


if __name__ == "__main__":
    out = {}
    for st, sizes in PAIRS.items():
        M = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl").reset_index(drop=True)
        fps = pickle.load(open(f"{WORK}/fingerprints_{st}.pkl", "rb"))
        need = np.isin(M["n"], [x for s in sizes for x in s])
        cv = {i: curve(*fps[i]) for i in np.flatnonzero(need)}
        H = M.groupby("data")["H"].first()
        for a, b in sizes:
            ia, ib = [{d: g.index.values for d, g in M[M["n"] == n].groupby("data")} for n in (a, b)]
            bad, sq = [], []
            for hi in H.index:
                for lo in H.index:
                    if H[hi] <= H[lo]:
                        continue
                    for x, y in ((ia, ib), (ib, ia)):
                        for i in x[hi]:
                            for j in y[lo]:
                                (c1, h1), (c2, h2) = cv[i], cv[j]
                                c = min(c1[-1], c2[-1])
                                d = np.interp(c, c1, h1) - np.interp(c, c2, h2)
                                bad.append(d < 0)
                                sq.append((d - H[hi] + H[lo]) ** 2)
            out[(st, a, b)] = (float(np.sqrt(np.mean(sq))), 100 * float(np.mean(bad)))
            print(st, a, b, "RMSE of the difference %.3f, reversed pairs %.1f%%" % out[(st, a, b)])
    pickle.dump(out, open(f"{WORK}/equal_coverage.pkl", "wb"))
