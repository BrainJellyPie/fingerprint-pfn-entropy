"""Known-alphabet variant that also receives the NSB estimate for the given number of categories K.
The inputs of Fingerprint-PFN+K are complemented by the difference between NSB(K) and the robust center.
With an argument b > 1, the given K is an upper bound in half of the training tasks, the number of categories times a log-uniform factor between 1 and b.
Usage: python known_k_nsb.py [b]   (after training_fingerprints.py)"""

import os
import sys
import pickle
import pathlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS
import core
from concurrent.futures import ProcessPoolExecutor


def nsb_batch(a):
    return [core.base.h_nsb(v, m, int((v * m).sum()), K) for (v, m), K in a]


def nsb_estimates(ex, fps, K, step=100):
    L = list(zip(fps, np.asarray(K, float)))
    return np.array([x for r in ex.map(nsb_batch, [L[i : i + step] for i in range(0, len(L), step)]) for x in r])


def inputs(F, K, h, m):
    import model as pfn

    return np.c_[F, pfn.known_k_inputs(F, K), h - m]


def main():
    import model as pfn, train as training

    fingerprints = pickle.load(open(f"{WORK}/training_fingerprints.pkl", "rb"))
    task_files = ("tasks_1", "tasks_2", "tasks_3", "tasks_4")
    F, E, H, M = pfn.load_tasks(task_files)
    iid = (M["mode"] == "iid").values
    F, E, H, K = F[iid], E[iid], H[iid], M["S"].values[iid].astype(float)
    fps = [f for s in task_files for f in fingerprints[s]]
    assert len(fps) == len(H)
    b = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    tag = "" if b == 1 else f"_bound{b:g}"
    rng = np.random.default_rng(71)
    K = K * np.where(rng.random(len(K)) < 0.5, 1.0, np.exp(rng.uniform(0, np.log(b), len(K))))
    path = f"{WORK}/nsb_given_k_training{tag}.npy"
    ex = ProcessPoolExecutor()
    if not os.path.exists(path):
        np.save(path, nsb_estimates(ex, fps, K))
    h = np.load(path)
    center = [pfn.ESTIMATOR_INDEX[k] for k in ("Chao-Shen", "Chao-Wang-Jost", "Unseen")]
    med = lambda E: np.median(E[:, center], 1)
    cols = training.KNOWN_K_INPUTS + [max(training.KNOWN_K_INPUTS) + 1]
    ms = [
        pfn.PFN(cols, params=training.PARAMS, seed=s, center=list(center)).fit(inputs(F, K, h, med(E)), E, H)
        for s in training.SEEDS
    ]
    pickle.dump(dict(known_k=ms, cols=cols), open(MODELS + f"/fingerprint_pfn_k_nsb{tag}.pkl", "wb"))
    out = []
    for st, k in (
        ("dev_iid", "K"),
        ("test_iid", "K"),
        ("confirmation", "K"),
        ("confirmation", "A"),
        ("second_iid", "K"),
        ("kmer", None),
    ):
        z = np.load(f"{WORK}/eval_{st}.npz")
        M2 = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl").reset_index(drop=True)
        E2 = pfn.fill_missing(z["E"])
        K2 = 4.0 ** M2["k"].values if k is None else M2[k].values.astype(float)
        h2 = nsb_estimates(ex, pickle.load(open(f"{WORK}/fingerprints_{st}.pkl", "rb")), K2)
        p = np.mean([m.predict(inputs(z["F"], K2, h2, med(E2)), E2) for m in ms], 0)
        d = M2[[c for c in ("data", "k", "n", "H") if c in M2]].assign(
            set=st + (", alphabet" if k == "A" else ""), K_input=K2, NSB=h2, **{"Fingerprint-PFN+K, NSB input": p}
        )
        out.append(d)
        r = lambda x: float(np.sqrt(np.mean((x - M2["H"].values) ** 2)))
        print(
            st,
            k,
            "with NSB input %.3f, NSB %.3f" % (r(p), r(h2)),
            {
                int(n): (
                    round(float(np.sqrt(np.mean((g.iloc[:, -1] - g["H"]) ** 2))), 3),
                    round(float(np.sqrt(np.mean((g["NSB"] - g["H"]) ** 2))), 3),
                )
                for n, g in d.groupby("n")
            },
        )
    pd.concat(out, ignore_index=True).to_pickle(f"{WORK}/known_k_nsb{tag}.pkl")


if __name__ == "__main__":
    main()
