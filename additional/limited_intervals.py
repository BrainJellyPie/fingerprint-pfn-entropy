"""90% intervals of the i.i.d. mode for sources with at most 20,000 categories, with quantile models of the limited task prior and a calibration on its held-out tasks.
Usage: python limited_intervals.py   (after limited_categories.py)"""

import sys, pathlib, pickle, numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS
import model as pfn, train as training
from limited_categories import LIMIT

if __name__ == "__main__":
    F, E, H, M = pfn.load_tasks(("tasks_1", "tasks_2", "tasks_3", "tasks_4"))
    k = ((M["mode"] == "iid") & (M["S"] <= LIMIT)).values
    Fh, Eh, Hh, Mh = pfn.load_tasks(("heldout",))
    h = np.flatnonzero(((Mh["mode"] == "iid") & (Mh["S"] <= LIMIT)).values)
    saved = pickle.load(open(MODELS + "/fingerprint_pfn_limited.pkl", "rb"))
    h = np.random.default_rng(0).permutation(h)
    cal, tst = h[: len(h) // 2], h[len(h) // 2 :]
    iv = (
        pfn.Interval(training.IID_INPUTS, saved["iid"].members[0].center)
        .fit(F[k], E[k], H[k])
        .calibrate(Fh[cal], Eh[cal], Hh[cal])
    )
    lo, hi = iv.interval(Fh[tst], Eh[tst])
    p = saved["iid"].predict(Fh[tst], Eh[tst])
    print(
        "held-out tasks: coverage %.3f, median width %.3f, RMSE %.3f"
        % (np.mean((lo <= Hh[tst]) & (Hh[tst] <= hi)), np.median(hi - lo), np.sqrt(np.mean((p - Hh[tst]) ** 2)))
    )
    saved["interval_iid"] = iv
    pickle.dump(saved, open(MODELS + "/fingerprint_pfn_limited.pkl", "wb"))
    out = {}
    for st in ("dev_iid", "test_iid", "confirmation", "second_iid", "communities", "repertoires", "plots"):
        z = np.load(f"{WORK}/eval_{st}.npz")
        out[st] = iv.interval(z["F"], pfn.fill_missing(z["E"]))
    pickle.dump(out, open(f"{WORK}/limited_intervals.pkl", "wb"))
