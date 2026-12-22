"""Known-alphabet variant trained on upper bounds of the number of categories.
In training, K equals the number of categories S with probability 1/2 and is otherwise S times a log-uniform factor between 1 and 100.
Usage: python known_k_bounds.py   (needs the simulated tasks of code/generate_tasks.py)"""

import sys, pickle, pathlib, numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import MODELS
import model as pfn, train as training


def main():
    F, E, H, M = pfn.load_tasks(("tasks_1", "tasks_2", "tasks_3", "tasks_4"))
    iid = (M["mode"] == "iid").values
    S = M["S"].values[iid].astype(float)
    rng = np.random.default_rng(70)
    K = S * np.where(rng.random(len(S)) < 0.5, 1.0, np.exp(rng.uniform(0, np.log(100), len(S))))
    ms = [
        pfn.KnownKPFN(training.KNOWN_K_INPUTS, params=training.PARAMS, seed=s).fit_known_k(F[iid], E[iid], H[iid], K)
        for s in training.SEEDS
    ]
    pickle.dump(
        dict(known_k=ms, known_k_inputs=training.KNOWN_K_INPUTS), open(MODELS + "/fingerprint_pfn_k_bound.pkl", "wb")
    )


if __name__ == "__main__":
    main()
