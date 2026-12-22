"""An i.i.d. mode without random draws, and the contribution of the inputs with and without repeated categories.
Samples with a repeated category use the model with expected thinning features. When every category occurs once, the counts depend only on n, and the estimate is the mean entropy
of the simulated samples without repeated categories as a function of the sample size, fitted as a quadratic polynomial in log n.
The coefficients are added to models/fingerprint_pfn_expected_thinning.pkl, which code/fingerprint_pfn.py then uses without random draws. The script also trains the i.i.d. mode on the classical estimates alone.
Usage: python without_draws.py   (after expected_thinning.py)"""

import sys, pathlib, pickle, numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS
import model as pfn, train as training

SETS = ("heldout", "dev_iid", "test_iid", "confirmation", "second_iid")

if __name__ == "__main__":
    F, E, H, M = pfn.load_tasks(("tasks_1", "tasks_2", "tasks_3", "tasks_4"))
    i = (M["mode"] == "iid").values
    F, E, H = F[i], E[i], H[i]
    one = F[:, 2] > 1 - 1e-9
    est = pickle.load(open(f"{WORK}/expected_thinning_estimates.pkl", "rb"))
    out = {}
    curve = np.polyfit(F[one, 0], H[one], 2)
    print(
        "samples without repeats among the training tasks",
        int(one.sum()),
        "mean entropy at n = 100, 300, 1,000:",
        np.polyval(curve, np.log([100, 300, 1000])).round(2),
    )
    classical = [pfn.PFN([], params=training.PARAMS, seed=s).fit(F, E, H) for s in training.SEEDS]
    for st in SETS:
        if st == "heldout":
            Fe, Ee, He, Me = pfn.load_tasks(("heldout",))
            k = (Me["mode"] == "iid").values
            Fe, Ee, He = Fe[k], Ee[k], He[k]
        else:
            z = np.load(f"{WORK}/eval_{st}.npz")
            Fe, Ee, He = z["F"], pfn.fill_missing(z["E"]), pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl")["H"].values
        r = Fe[:, 2] > 1 - 1e-9
        p = np.polyval(curve, Fe[:, 0])
        out[("classical only", st)] = np.mean([m.predict(Fe, Ee) for m in classical], 0)
        out[("without draws", st)] = np.where(r, p, est[("expected thinning", st)])
        out[("no thinning, curve", st)] = np.where(r, p, est[("without thinning", st)])
        out[("one thinning, curve", st)] = np.where(r, p, est[("one thinning", st)])
        f = lambda x: tuple(
            round(float(np.sqrt(np.mean((x[q] - He[q]) ** 2))), 3) if q.any() else None
            for q in (np.ones(len(r), bool), ~r, r)
        )
        print(
            st,
            "all, with repeats, without:",
            {
                n: f(x)
                for n, x in [(a, est[(a, st)]) for a in ("one thinning", "expected thinning", "without thinning")]
                + [
                    (a, out[(a, st)])
                    for a in ("classical only", "without draws", "no thinning, curve", "one thinning, curve")
                ]
            },
        )
    pickle.dump(out, open(f"{WORK}/without_draws.pkl", "wb"))
    f = MODELS + "/fingerprint_pfn_expected_thinning.pkl"
    model = pickle.load(open(f, "rb"))
    model["curve_without_repeats"] = curve
    pickle.dump(model, open(f, "wb"))
