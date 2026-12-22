"""PYM estimates of pym_analytic.py for every evaluation sample.
Samples whose fingerprints are not stored yet are drawn again with the seeds of the evaluation scripts and compared with the stored features.
The sets added_singletons and removed_singletons change the samples of test_iid as robustness/perturbed_samples.py does.
Usage: python pym_estimates.py lang,kmer,zipf_mandelbrot,heldout,test_iid,...   (one or more set names)"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
import pym_analytic
from paths import WORK
import core, eval_zipf_languages_kmers as grids
from concurrent.futures import ProcessPoolExecutor

_features, _fingerprints = core.features, []


def _features_and_fingerprint(tok, rng):
    _fingerprints.append(core.fingerprint(np.bincount(np.unique(np.asarray(tok), return_inverse=True)[1])))
    return _features(tok, rng)


core.features = _features_and_fingerprint


def draw(a):
    """Samples of one part of an evaluation set, drawn again, and their fingerprints."""
    kind, args = a
    _fingerprints.clear()
    if kind == "heldout":
        F, E, H, M = core.make_task_batch(args)
        keep = [m["mode"] == "iid" for m in M]
    else:
        rows = {
            "lang": grids.word_list_samples,
            "kmer": grids.kmer_samples,
            "zipf_mandelbrot": grids.zipf_mandelbrot_samples,
        }[kind](args)
        F = np.array([r[0] for r in rows])
        keep = [True] * len(rows)
    return [f for f, k in zip(_fingerprints, keep) if k], (F[keep] if len(F) else F), len(F)


def batches(st):
    if st.startswith("zipf_mandelbrot"):
        n, seed = {
            "zipf_mandelbrot": (1000, 51000),
            "zipf_mandelbrot_100": (100, 54000),
            "zipf_mandelbrot_10000": (10000, 55000),
        }[st]
        return [
            ("zipf_mandelbrot", (s, np.logspace(-2, 2, 9), n, 25, seed + i))
            for i, s in enumerate(np.round(np.linspace(0.6, 2.2, 9), 2))
        ]
    if st == "lang":
        L = [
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
        return [(st, (l, [100, 200, 500, 1000, 2000, 5000, 10000, 20000], 12, 52000 + i)) for i, l in enumerate(L)]
    if st == "kmer":
        return [(st, (k, [1000, 10000], 15, 53000 + k)) for k in range(3, 14)]
    return [(st, (320001 * 1000 + j, 500, {})) for j in range(16)]  # the held-out tasks of code/generate_tasks.py


def perturbed(st):
    """Fingerprints of the i.i.d. test samples with 1% added singletons, or without singletons."""
    out = []
    for v, m in pickle.load(open(f"{WORK}/fingerprints_test_iid.pkl", "rb")):
        c = np.repeat(v, m.astype(int))
        n = int(c.sum())
        if st == "added_singletons":
            out.append(core.fingerprint(np.r_[c, np.ones(max(1, int(round(0.01 * n))), int)]))
        elif (c > 1).sum() >= 2:
            out.append(core.fingerprint(c[c > 1]))
    return out


def estimate(fp):
    v, m = fp
    n = int((v * m).sum())
    if m.sum() == 1:
        return 0.0  # one observed category: PYM is undefined, the plug-in value is used
    h = pym_analytic.h_pym(v, m)
    return float(np.log(n)) if not np.isfinite(h) else h  # no repeated category: PYM is infinite


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        for st in sys.argv[1].split(","):
            path = f"{WORK}/fingerprints_{st}.pkl"
            if st in ("added_singletons", "removed_singletons"):
                pickle.dump(perturbed(st), open(path, "wb"))
            elif not os.path.exists(path):
                res = list(ex.map(draw, batches(st)))
                fps = [x for r in res for x in r[0]]
                F = np.vstack([r[1] for r in res if len(r[1])])
                F0 = (
                    np.load(f"{WORK}/tasks/heldout.npz")["F"]
                    if st == "heldout"
                    else np.load(f"{WORK}/eval_{st}.npz")["F"]
                )
                if st == "heldout":
                    M = pd.DataFrame(pickle.load(open(f"{WORK}/tasks/heldout_meta.pkl", "rb")))
                    F0 = F0[(M["mode"] == "iid").values]
                core.compare_with_stored(F, F0, st, rtol=1e-3, atol=1e-3)
                pickle.dump(fps, open(path, "wb"))
            fps = pickle.load(open(path, "rb"))
            h = np.array(list(ex.map(estimate, fps, chunksize=20)))
            np.save(f"{WORK}/pym_{st}.npy", h)
            print(st, len(h), "PYM estimates")
