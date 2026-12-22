"""Upper limit of the number of categories in the task prior.
tasks: further simulated tasks with independent sampling whose number of categories is log-uniform between 200,000 and 20,000,000.
train: i.i.d.-mode models trained on tasks with at most 200,000 categories, and on tasks with up to 20,000,000 categories, in the proportions of the task prior.
Usage: python wider_prior.py tasks|train"""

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

N, LIMIT = 5254, (2e5, 2e7)


def compute(a):
    seed, m = a
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(m):
        S = int(np.exp(rng.uniform(*np.log(LIMIT))))
        p, _ = core.sample_base(rng, S=S)
        n = int(np.exp(rng.uniform(np.log(30), np.log(3e4))))
        cdf = np.cumsum(p)
        cdf[-1] = 1.0
        H = core.true_H(p)
        del p
        t = np.unique(core._draw(cdf, rng, n), return_inverse=True)[1]
        del cdf
        c = np.bincount(t)
        F1, _ = core.base.features(c, rng)
        E, (al, d) = core.classical_estimates(c)
        out.append(
            (
                np.r_[
                    F1,
                    np.log(al) if np.isfinite(al) else 0.0,
                    d if np.isfinite(d) else 0.0,
                    np.zeros(core.N_ORDER_FEATURES),
                ],
                E,
                H,
                S,
            )
        )
    return out


def tasks():
    J = [(341000 + j, min(50, N - 50 * j)) for j in range(-(-N // 50))]
    with ProcessPoolExecutor() as ex:
        r = [x for q in ex.map(compute, J) for x in q]
    np.savez(
        f"{WORK}/tasks/wider.npz",
        F=np.array([x[0] for x in r]),
        E=np.array([x[1] for x in r]),
        H=np.array([x[2] for x in r]),
        S=np.array([x[3] for x in r]),
    )
    print(len(r), "tasks")


def train():
    import model as pfn, train as training

    F, E, H, M = pfn.load_tasks(("tasks_1", "tasks_2", "tasks_3", "tasks_4"))
    i = (M["mode"] == "iid").values
    F, E, H, S = F[i], E[i], H[i], M["S"].values[i]
    z = np.load(f"{WORK}/tasks/wider.npz")
    k = S <= LIMIT[0]
    out = {}
    for name, D in (
        ("at most 200,000", (F[k], E[k], H[k])),
        ("at most 2,000,000", (F, E, H)),
        (
            "at most 20,000,000",
            (np.vstack([F[k], z["F"]]), np.vstack([E[k], pfn.fill_missing(z["E"])]), np.r_[H[k], z["H"]]),
        ),
    ):
        ms = [pfn.PFN(training.IID_INPUTS, params=training.PARAMS, seed=s).fit(*D) for s in training.SEEDS]
        for st in ("dev_iid", "test_iid", "test_stream", "confirmation", "second_iid", "second_stream"):
            q = np.load(f"{WORK}/eval_{st}.npz")
            out[(name, st)] = np.mean([m.predict(q["F"], pfn.fill_missing(q["E"])) for m in ms], 0)
        print(name, len(D[2]), "tasks", [pfn.ESTIMATORS[j] for j in ms[0].center])
    pickle.dump(out, open(f"{WORK}/wider_prior.pkl", "wb"))


if __name__ == "__main__":
    {"tasks": tasks, "train": train}[sys.argv[1]]()
