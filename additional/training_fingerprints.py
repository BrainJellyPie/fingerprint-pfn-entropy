"""Fingerprints of the simulated tasks with independent sampling, drawn again with the seeds of code/generate_tasks.py.
The classical estimators do not use random numbers and are skipped, and the fingerprint features are compared with the stored ones.
Usage: python training_fingerprints.py"""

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

TASK_FILES = [("tasks_%d" % s, 310000 + s, 24000) for s in (1, 2, 3, 4)] + [("heldout", 320001, 8000)]


def batch(seed):
    core.base.estimators = lambda v, m, n: np.r_[core.base.h_ml(v, m, n), np.zeros(8)]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(500):
        tok, H, M = core.sample_stream(rng)
        t = np.unique(np.asarray(tok), return_inverse=True)[1]
        c = np.bincount(t)
        F, _ = core.base.features(c, rng)
        for _ in range(6):
            rng.permutation(len(t))  # the permutations of the order features
        out.append((core.fingerprint(c) if M["mode"] == "iid" else None, F))
    return out


if __name__ == "__main__":
    fingerprints = {}
    with ProcessPoolExecutor() as ex:
        for name, seed, m in TASK_FILES:
            r = [x for p in ex.map(batch, [seed * 1000 + j for j in range(m // 500)]) for x in p]
            F0 = np.load(f"{WORK}/tasks/{name}.npz")["F"][:, :49]
            F = np.array([x[1] for x in r])
            core.compare_with_stored(F, F0, name)
            fingerprints[name] = [x[0] for x in r if x[0] is not None]
    pickle.dump(fingerprints, open(f"{WORK}/training_fingerprints.pkl", "wb"))
