"""Expected thinning features in place of one random thinning.
A category seen c times is seen B times after thinning with probability q, where B is binomial(c, q). With m = q n, the expected features use
log m - sum_k E[B_k log B_k] / m for the plug-in entropy and log sum_k (1 - (1 - q)^c_k) for the number of categories, for q = 1/2, 1/4 and 1/8.
features: expected features of the simulated tasks and of all evaluation samples.
train:    i.i.d. mode with expected features, with one random thinning and without thinning features.
Usage: python expected_thinning.py features|train   (after training_fingerprints.py and pym_estimates.py)"""

import sys
import pickle
import pathlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS
from expected_features import expected_thinning_features

SETS = (
    "dev_iid",
    "test_iid",
    "confirmation",
    "second_iid",
    "test_stream",
    "second_stream",
    "dev_stream",
    "corpora",
    "lang",
    "communities",
)


def features():
    sets = {s: pickle.load(open(f"{WORK}/fingerprints_{s}.pkl", "rb")) for s in SETS}
    sets.update(pickle.load(open(f"{WORK}/training_fingerprints.pkl", "rb")))
    out = {}
    for name, fps in sets.items():
        out[name] = np.array([expected_thinning_features(v, m) for v, m in fps])
        print(name, len(out[name]), "samples")
    pickle.dump(out, open(f"{WORK}/expected_thinning.pkl", "wb"))


def train():
    import model as pfn, train as training

    T = pickle.load(open(f"{WORK}/expected_thinning.pkl", "rb"))
    D = {}
    for name in ("tasks_1", "tasks_2", "tasks_3", "tasks_4", "heldout"):
        F, E, H, M = pfn.load_tasks((name,))
        i = (M["mode"] == "iid").values
        D[name] = (F[i], E[i], H[i], T[name])
    F, E, H, L = [np.concatenate([D["tasks_%d" % s][j] for s in (1, 2, 3, 4)]) for j in range(4)]
    A = F.copy()
    A[:, pfn.THINNING_INPUTS] = L
    out = {}
    evaluation_set = {"heldout": D["heldout"][:3]}
    for st in SETS:
        z = np.load(f"{WORK}/eval_{st}.npz")
        evaluation_set[st] = (
            z["F"],
            pfn.fill_missing(z["E"]),
            pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl")["H"].values,
        )
    for name, X, cols, exp in (
        ("expected thinning", A, training.IID_INPUTS, True),
        ("one thinning", F, training.IID_INPUTS, False),
        ("without thinning", F, pfn.FINGERPRINT_INPUTS + pfn.PYM_INPUTS, False),
    ):
        ms = [pfn.PFN(cols, params=training.PARAMS, seed=s).fit(X, E, H) for s in training.SEEDS]
        for st, (Fe, Ee, He) in evaluation_set.items():
            G = Fe.copy()
            if exp:
                G[:, pfn.THINNING_INPUTS] = T[st]
            out[(name, st)] = np.mean([m.predict(G, Ee) for m in ms], 0)
        print(
            name,
            {st: round(float(np.sqrt(np.mean((out[(name, st)] - v[2]) ** 2))), 3) for st, v in evaluation_set.items()},
        )
        if exp:
            pickle.dump(dict(iid=pfn.Ensemble(ms)), open(MODELS + "/fingerprint_pfn_expected_thinning.pkl", "wb"))
    pickle.dump(out, open(f"{WORK}/expected_thinning_estimates.pkl", "wb"))


if __name__ == "__main__":
    {"features": features, "train": train}[sys.argv[1]]()
