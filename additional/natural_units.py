"""Further evaluation samples, with the design of code/eval_samples.py.
languages:    complete subtitle word lists of 23 languages (2016 release).
communities:  the 26 microbial samples of the GlobalPatterns data set, each as its own distribution.
repertoires:  the 12 immune repertoires of the immunarch data set, each as its own distribution.
plots:        whole one-hectare plots of the Barro Colorado Island forest; the target is the entropy of all 50 plots.
singletons:   the i.i.d. test samples with 1%, 3% or 10% further categories that occur once.
Usage: python natural_units.py languages,communities,repertoires,plots,singletons"""

import os
import sys
import pickle
import warnings
import functools
import numpy as np
import pandas as pd

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
import second_confirmation_sets as second_sets, rdata_tables
from paths import WORK, DATA
import core, eval_samples, pym_analytic
from concurrent.futures import ProcessPoolExecutor

LANGUAGES = [
    "en",
    "de",
    "ko",
    "fr",
    "es",
    "it",
    "pt",
    "ru",
    "tr",
    "ar",
    "fi",
    "nl",
    "pl",
    "sv",
    "id",
    "vi",
    "he",
    "el",
    "hu",
    "cs",
    "ro",
    "da",
    "fa",
]
REPS = {"languages": 12, "communities": 10, "repertoires": 10}
PLOTS = (1, 2, 5, 10, 20)


@functools.lru_cache(2)
def tables(kind):
    if kind == "languages":
        return {l: None for l in LANGUAGES}
    if kind == "communities":
        return rdata_tables.microbial_samples(f"{second_sets.ADDITIONAL}/GlobalPatterns.RData")
    return rdata_tables.receptor_samples(f"{second_sets.ADDITIONAL}/immdata.rda")


def table(kind, name):
    c = second_sets._complete_list(f"lang2016/{name}") if kind == "languages" else tables(kind)[name]
    c = np.asarray(c, float)
    return c[c > 0]


def record(c, H, K, rng, **info):
    """Inputs of the model, classical estimates and NSB with the true K for a vector of counts, whose order carries no information."""
    c = c[c > 0].astype(int)
    n = int(c.sum())
    F1, _ = core.base.features(c, rng)
    E, (al, d) = core.classical_estimates(c)
    v, m = core.fingerprint(c)
    h = pym_analytic.h_pym(v, m) if len(c) > 1 else 0.0
    h = float(np.log(n)) if not np.isfinite(h) else h
    return (
        np.r_[
            F1, np.log(al) if np.isfinite(al) else 0.0, d if np.isfinite(d) else 0.0, np.zeros(core.N_ORDER_FEATURES)
        ],
        E,
        core.base.h_nsb(v, m, n, K),
        h,
        (v, m),
        dict(info, n=n, H=H, K=K),
    )


def compute(a):
    kind, name, seed = a
    rng = np.random.default_rng(seed)
    out = []
    if kind == "plots":
        import pyreadr

        X = list(pyreadr.read_r(f"{DATA}/BCI.rda").values())[0].values.astype(float)
        p = X.sum(0)
        p = p[p > 0] / p.sum()
        H = core.true_H(p)
        for r in range(40):
            out.append(
                record(X[rng.choice(len(X), name, replace=False)].sum(0), H, len(p), rng, data=f"{name} plots", rep=r)
            )
        return out
    if kind == "singletons":
        fps = pickle.load(open(f"{WORK}/fingerprints_test_iid.pkl", "rb"))
        M = pd.read_pickle(f"{WORK}/eval_test_iid_meta.pkl").reset_index(drop=True)
        for i in range(name, len(fps), 12):
            c = np.repeat(fps[i][0], fps[i][1].astype(int))
            n = int(c.sum())
            for q in (0.01, 0.03, 0.10):
                out.append(
                    record(
                        np.r_[c, np.ones(max(1, int(round(q * n))), int)],
                        M["H"][i],
                        M["K"][i],
                        rng,
                        data=M["data"][i],
                        rep=M["rep"][i],
                        n0=M["n"][i],
                        share=q,
                    )
                )
        return out
    p = table(kind, name)
    p = p / p.sum()
    H = core.true_H(p)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    for n in eval_samples.NS:
        for r in range(REPS[kind]):
            out.append(
                record(
                    np.bincount(np.unique(core._draw(cdf, rng, n), return_inverse=True)[1]),
                    H,
                    len(p),
                    rng,
                    data=name,
                    rep=r,
                )
            )
    return out


if __name__ == "__main__":
    for kind in sys.argv[1].split(","):
        names = PLOTS if kind == "plots" else range(12) if kind == "singletons" else list(tables(kind))
        base = {"languages": 71000, "communities": 72000, "repertoires": 73000, "plots": 74000, "singletons": 75000}[
            kind
        ]
        with ProcessPoolExecutor() as ex:
            rows = [x for r in ex.map(compute, [(kind, nm, base + i) for i, nm in enumerate(names)]) for x in r]
        np.savez(
            f"{WORK}/eval_{kind}.npz",
            F=np.array([x[0] for x in rows]),
            E=np.array([x[1] for x in rows]),
            nsb_true_k=np.array([x[2] for x in rows]),
            PYM=np.array([x[3] for x in rows]),
        )
        pickle.dump([x[4] for x in rows], open(f"{WORK}/fingerprints_{kind}.pkl", "wb"))
        pd.DataFrame([x[5] for x in rows]).to_pickle(f"{WORK}/eval_{kind}_meta.pkl")
        print(kind, len(rows), "samples")
