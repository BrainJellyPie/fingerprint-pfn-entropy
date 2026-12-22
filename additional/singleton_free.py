"""Counts without singletons, as denoising pipelines for amplicon data return them.
features: features and classical estimates of the simulated tasks with independent sampling and of the evaluation samples after all categories seen once are removed.
train:    regression model of the i.i.d. mode trained on these counts, with the entropy of the original distribution as the target.
Usage: python singleton_free.py features|train   (after training_fingerprints.py and pym_estimates.py)"""

import os
import sys
import pickle
import pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS
import core
from concurrent.futures import ProcessPoolExecutor

SETS = ("test_iid", "confirmation", "second_iid", "dev_iid")


def compute(a):
    seed, fps = a
    rng = np.random.default_rng(seed)
    out = []
    for v, m in fps:
        c = np.repeat(v, m.astype(int))
        c = c[c > 1]
        if len(c) < 2:
            out.append(None)
            continue
        F1, _ = core.base.features(c, rng)
        E, (al, d) = core.classical_estimates(c)
        out.append((np.r_[F1, np.log(al) if np.isfinite(al) else 0.0, d if np.isfinite(d) else 0.0], E))
    return out


def features():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    fingerprints = pickle.load(open(f"{WORK}/training_fingerprints.pkl", "rb"))
    sets = {**{s: pickle.load(open(f"{WORK}/fingerprints_{s}.pkl", "rb")) for s in SETS}, **fingerprints}
    with ProcessPoolExecutor() as ex:
        for j, (name, fps) in enumerate(sets.items()):
            path = f"{WORK}/singleton_free_{name}.pkl"
            if os.path.exists(path):
                continue
            r = [
                x for p in ex.map(compute, [((77, j, i), fps[i : i + 100]) for i in range(0, len(fps), 100)]) for x in p
            ]
            pickle.dump(r, open(path, "wb"))
            print(name, len(r), "samples,", sum(x is not None for x in r), "with at least two categories")


def load(name):
    import model as pfn

    r = pickle.load(open(f"{WORK}/singleton_free_{name}.pkl", "rb"))
    k = np.array([x is not None for x in r])
    F = np.array([x[0] for x in r if x is not None])
    return (
        np.c_[F, np.zeros((len(F), core.N_ORDER_FEATURES))],
        pfn.fill_missing(np.array([x[1] for x in r if x is not None])),
        k,
    )


def train():
    import model as pfn, train as training

    parts = []
    for s in ("tasks_1", "tasks_2", "tasks_3", "tasks_4"):
        F, E, k = load(s)
        _, _, H, M = pfn.load_tasks((s,))
        parts.append((F, E, H[(M["mode"] == "iid").values][k]))
    F, E, H = [np.concatenate([p[j] for p in parts]) for j in range(3)]
    ms = [pfn.PFN(training.IID_INPUTS, params=training.PARAMS, seed=s).fit(F, E, H) for s in training.SEEDS]
    pickle.dump(dict(iid=pfn.Ensemble(ms)), open(MODELS + "/fingerprint_pfn_singleton_free.pkl", "wb"))
    print("trained on", len(H), "tasks, center", [pfn.ESTIMATORS[i] for i in ms[0].center])


if __name__ == "__main__":
    {"features": features, "train": train}[sys.argv[1]]()
