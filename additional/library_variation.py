"""Communities and repertoires with an unseen part and with extra variation between libraries.
unseen:   each community and repertoire is completed by its estimated unseen categories, with the bootstrap assemblage of Chao, Wang and Jost, before the samples are drawn.
variable: the frequencies of a community are multiplied by log-normal factors with standard deviation 0.25, 0.5 or 1 for each sample; the target stays the entropy of the community.
Usage: python library_variation.py   (after natural_units.py)"""

import os
import numpy as np
import pandas as pd

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import natural_units
from paths import WORK
import core, eval_samples
from concurrent.futures import ProcessPoolExecutor

SD, REPS = (0.25, 0.5, 1.0), 5


def completed(x):
    """Observed categories with coverage-adjusted probabilities and the estimated number of unseen categories with equal probabilities."""
    n = x.sum()
    f1, f2 = float((x == 1).sum()), float((x == 2).sum())
    f0 = (n - 1) / n * (f1**2 / (2 * f2) if f2 > 0 else f1 * (f1 - 1) / 2)
    A = (n - 1) * f1 / ((n - 1) * f1 + 2 * f2) if f2 > 0 else 1.0
    C = 1 - f1 / n * A
    q = x / n
    w = (1 - q) ** n
    p = np.clip(q * (1 - (1 - C) / (q * w).sum() * w), 0, None) if C < 1 else q
    k = int(np.ceil(f0)) if C < 1 else 0
    return np.r_[p, np.full(k, (1 - p.sum()) / k)] if k else p / p.sum()


def compute(a):
    design, kind, name, seed = a
    rng = np.random.default_rng(seed)
    x = natural_units.table(kind, name)
    p = completed(np.round(x)) if design == "unseen" else x / x.sum()
    p = p[p > 0]
    H = core.true_H(p)
    out = []
    for sd in ((0.0,) if design == "unseen" else SD):
        for n in eval_samples.NS:
            for r in range(natural_units.REPS[kind] if design == "unseen" else REPS):
                q = p * np.exp(sd * rng.standard_normal(len(p))) if sd else p
                cdf = np.cumsum(q / q.sum())
                cdf[-1] = 1.0
                out.append(
                    natural_units.record(
                        np.bincount(np.unique(core._draw(cdf, rng, n), return_inverse=True)[1]),
                        H,
                        len(p),
                        rng,
                        data=name,
                        rep=r,
                        design=design,
                        kind=kind,
                        sd=sd,
                    )
                )
    return out


if __name__ == "__main__":
    J = [("unseen", k, nm) for k in ("communities", "repertoires") for nm in natural_units.tables(k)] + [
        ("variable", "communities", nm) for nm in natural_units.tables("communities")
    ]
    with ProcessPoolExecutor() as ex:
        rows = [x for r in ex.map(compute, [(*a, 76000 + i) for i, a in enumerate(J)]) for x in r]
    np.savez(
        f"{WORK}/eval_variation.npz",
        F=np.array([x[0] for x in rows]),
        E=np.array([x[1] for x in rows]),
        nsb_true_k=np.array([x[2] for x in rows]),
        PYM=np.array([x[3] for x in rows]),
    )
    pd.DataFrame([x[5] for x in rows]).to_pickle(f"{WORK}/eval_variation_meta.pkl")
    print(len(rows), "samples")
