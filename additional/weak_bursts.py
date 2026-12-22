"""Long streams with weak bursts as further simulated tasks of the stream mode.
tasks: nested spans as in code/generate_multiscale.py, with 60 to 98% of the tokens drawn from the global distribution, no copying and 1,000 to 30,000 tokens.
train: stream mode trained on all tasks of the task prior and on these streams, with estimates for the windows of all sets.
Usage: python weak_bursts.py tasks|train"""

import os
import sys
import pickle
import pathlib
import numpy as np

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS
import core
from concurrent.futures import ProcessPoolExecutor

N, LENGTH, GLOBAL = 12000, (1e3, 3e4), (0.6, 0.98)


def stream(rng):
    p, _ = core.sample_base(rng)
    S = len(p)
    n = int(np.exp(rng.uniform(*np.log(LENGTH))))
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    lu = lambda a, b: int(np.exp(rng.uniform(np.log(a), np.log(b))))
    w0 = rng.uniform(*GLOBAL)
    w1 = (1 - w0) * rng.uniform(0.3, 0.8)
    w = [w0, w1, 1 - w0 - w1]
    T1, T2 = lu(3, 120), lu(2, 12)
    pi1 = rng.dirichlet(np.full(T1, rng.uniform(0.3, 2.0)))
    pi2 = rng.dirichlet(np.full(T2, rng.uniform(0.3, 2.0)), size=T1)
    V1 = [core._zipf_vocab(rng, S, 10, 3000) for _ in range(T1)]
    V2 = [[core._zipf_vocab(rng, S, 3, 300) for _ in range(T2)] for _ in range(T1)]
    q = w[0] * p
    for k in range(T1):
        np.add.at(q, V1[k][0], w[1] * pi1[k] * V1[k][1])
        for j in range(T2):
            np.add.at(q, V2[k][j][0], w[2] * pi1[k] * pi2[k, j] * V2[k][j][1])
    tok = np.empty(n, np.int64)
    t = 0
    while t < n:
        L1 = lu(max(10.0, n / 30.0), 2.0 * n)
        k = rng.choice(T1, p=pi1)
        end = min(n, t + L1)
        while t < end:
            b = min(lu(3, max(4.0, L1 / 3.0)), end - t)
            j = rng.choice(T2, p=pi2[k])
            s = rng.choice(3, b, p=w)
            blk = np.empty(b, np.int64)
            for i, (sup, c) in enumerate(((None, cdf), (V1[k][0], V1[k][2]), (V2[k][j][0], V2[k][j][2]))):
                m = s == i
                x = core._draw(c, rng, int(m.sum()))
                blk[m] = x if sup is None else sup[x]
            tok[t : t + b] = blk
            t += b
    return tok, core.true_H(q)


def compute(a):
    seed, m = a
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(m):
        tok, H = stream(rng)
        F, E = core.features(tok, rng)
        out.append((F, E, H))
    return out


def tasks():
    r = []
    with ProcessPoolExecutor() as ex:
        for x in ex.map(compute, [(342000 + j, 100) for j in range(N // 100)]):
            r += x
    np.savez(
        f"{WORK}/tasks/weak_bursts.npz",
        F=np.array([x[0] for x in r]),
        E=np.array([x[1] for x in r]),
        H=np.array([x[2] for x in r]),
    )


def train():
    import model as pfn, train as training

    F, E, H, _ = pfn.load_tasks(("tasks_1", "tasks_2", "tasks_3", "tasks_4", "multiscale"))
    z = np.load(f"{WORK}/tasks/weak_bursts.npz")
    out = {}
    ms = [
        pfn.PFN(training.STREAM_INPUTS, params=training.PARAMS, seed=s).fit(
            np.vstack([F, z["F"]]), np.vstack([E, pfn.fill_missing(z["E"])]), np.r_[H, z["H"]]
        )
        for s in training.SEEDS
    ]
    for st in (
        "dev_stream",
        "test_stream",
        "second_stream",
        "corpora",
        "dev_iid",
        "test_iid",
        "confirmation",
        "second_iid",
    ):
        q = np.load(f"{WORK}/eval_{st}.npz")
        out[st] = np.mean([m.predict(q["F"], pfn.fill_missing(q["E"])) for m in ms], 0)
    pickle.dump(out, open(f"{WORK}/weak_bursts.pkl", "wb"))
    pickle.dump(dict(stream=pfn.Ensemble(ms)), open(MODELS + "/fingerprint_pfn_weak_bursts.pkl", "wb"))
    print("trained on", len(H) + len(z["H"]), "tasks")


if __name__ == "__main__":
    {"tasks": tasks, "train": train}[sys.argv[1]]()
