"""Task prior for sources that are known to have few categories: i.i.d. mode trained on the simulated tasks with at most 20,000 categories.
Usage: python limited_categories.py   (after natural_units.py)"""

import sys
import pathlib
import pickle
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS
import model as pfn, train as training

LIMIT = 20000

if __name__ == "__main__":
    F, E, H, M = pfn.load_tasks(("tasks_1", "tasks_2", "tasks_3", "tasks_4"))
    k = ((M["mode"] == "iid") & (M["S"] <= LIMIT)).values
    out = {}
    ens = pfn.Ensemble(
        [pfn.PFN(training.IID_INPUTS, params=training.PARAMS, seed=s).fit(F[k], E[k], H[k]) for s in training.SEEDS]
    )
    print("trained on", int(k.sum()), "tasks, center", [pfn.ESTIMATORS[i] for i in ens.members[0].center])
    for st in ("dev_iid", "test_iid", "confirmation", "second_iid", "communities", "repertoires", "plots"):
        z = np.load(f"{WORK}/eval_{st}.npz")
        out[st] = ens.predict(z["F"], pfn.fill_missing(z["E"]))
    pickle.dump(out, open(f"{WORK}/limited_categories.pkl", "wb"))
    pickle.dump(dict(iid=ens, max_categories=LIMIT), open(MODELS + "/fingerprint_pfn_limited.pkl", "wb"))
