"""i.i.d.-mode models for Supplementary Table 41: the input groups with three training seeds (0, 1 and 2), and changed task priors."""

import sys
import pickle
import numpy as np
import pandas as pd
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS
import model as pfn
from lightgbm import LGBMRegressor

FM = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))
PARAMS = FM["parameters"]
IID_INPUTS = FM["iid_inputs"]
F, E, H, MT = pfn.load_tasks(("tasks_1", "tasks_2", "tasks_3", "tasks_4"))
iid = (MT["mode"] == "iid").values
FH, EH, HH, MH = pfn.load_tasks(("heldout",))
iidH = (MH["mode"] == "iid").values


def evaluation_set(name):
    z = np.load(f"{WORK}/eval_{name}.npz")
    M = pd.read_pickle(f"{WORK}/eval_{name}_meta.pkl")
    return z["F"], pfn.fill_missing(z["E"]), M


SETS = {k: evaluation_set(k) for k in ("dev_iid", "test_iid", "confirmation")}
rm = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))


def score(pred):
    out = dict(sim=rm(pred(FH[iidH], EH[iidH]), HH[iidH]))
    for k, nm in (("dev_iid", "dev"), ("test_iid", "test"), ("confirmation", "conf")):
        Fx, Ex, Mx = SETS[k]
        p = pred(Fx, Ex)
        out[nm] = rm(p, Mx["H"].values)
        if k == "test_iid":
            big = (Mx["n"] >= 10000).values
            out["test_n>=10k"] = rm(p[big], Mx["H"].values[big])
    return out


class WeightedPFN(pfn.PFN):
    def fit_weighted(self, F_, E_, H_, w):
        if self.center is None:
            r = np.sqrt(((E_[:, self.estimators] - H_[:, None]) ** 2).mean(0))
            self.center = [self.estimators[i] for i in np.argsort(r)[:3]]
        X, m = self._X(F_, E_)
        self.reg = LGBMRegressor(random_state=self.seed, **self.params).fit(X, H_ - m, sample_weight=w)
        return self


results = {}
FINGERPRINT_INPUTS, THINNING_INPUTS, PYM_INPUTS = pfn.FINGERPRINT_INPUTS, pfn.THINNING_INPUTS, pfn.PYM_INPUTS
input_groups = {
    "full": dict(fcols=IID_INPUTS),
    "no thinning": dict(fcols=FINGERPRINT_INPUTS + PYM_INPUTS),
    "fingerprint only": dict(fcols=FINGERPRINT_INPUTS),
    "no PYM parameters": dict(fcols=FINGERPRINT_INPUTS + THINNING_INPUTS),
    "no classical": dict(fcols=IID_INPUTS, estimators=[], residual=False),
    "classical only": dict(fcols=[]),
    "no center": dict(fcols=IID_INPUTS, residual=False),
}
part = sys.argv[1] if len(sys.argv) > 1 else "all"
if part in ("all", "inputs"):
    for nm, kw in input_groups.items():
        for seed in (0, 1, 2):
            kw2 = dict(kw)
            fitted = pfn.PFN(kw2.pop("fcols"), params=PARAMS, seed=seed, **kw2).fit(F[iid], E[iid], H[iid])
            results[("inputs", nm, seed)] = score(fitted.predict)
            print(nm, f"seed {seed}:", {k: round(v, 3) for k, v in results[("inputs", nm, seed)].items()})
if part in ("all", "prior"):
    Mi = MT[iid].reset_index(drop=True)
    Fi, Ei, Hi = F[iid], E[iid], H[iid]
    fams = sorted(Mi["fam"].unique())
    rng = np.random.default_rng(2027)
    for j in range(4):
        fw = dict(zip(fams, np.exp(rng.normal(0, 0.7, len(fams)))))
        w = Mi["fam"].map(fw).values
        fitted = WeightedPFN(IID_INPUTS, params=PARAMS, seed=0).fit_weighted(Fi, Ei, Hi, w)
        results[("prior", f"reweighted {j}", 0)] = score(fitted.predict)
        print(
            f"family weights {j}",
            {k: round(v, 2) for k, v in fw.items()},
            {k: round(v, 3) for k, v in results[("prior", f"reweighted {j}", 0)].items()},
        )
    power_laws = {"zipf", "pareto", "cutoff", "py"}
    keep = ~Mi["comps"].apply(lambda c: any(x in power_laws for x in c)).values
    fitted = pfn.PFN(IID_INPUTS, params=PARAMS, seed=0).fit(Fi[keep], Ei[keep], Hi[keep])
    results[("prior", "no power-law families", 0)] = score(fitted.predict)
    print(
        "without power-law families:",
        keep.sum(),
        "tasks",
        {k: round(v, 3) for k, v in results[("prior", "no power-law families", 0)].items()},
    )
    keep = (Mi["S"] <= 20000).values
    fitted = pfn.PFN(IID_INPUTS, params=PARAMS, seed=0).fit(Fi[keep], Ei[keep], Hi[keep])
    results[("prior", "support <= 20,000", 0)] = score(fitted.predict)
    print(
        "at most 20,000 categories:",
        keep.sum(),
        "tasks",
        {k: round(v, 3) for k, v in results[("prior", "support <= 20,000", 0)].items()},
    )
    keep = (Mi["n"] <= 3000).values
    fitted = pfn.PFN(IID_INPUTS, params=PARAMS, seed=0).fit(Fi[keep], Ei[keep], Hi[keep])
    results[("prior", "n <= 3,000", 0)] = score(fitted.predict)
    print(
        "samples of at most 3,000 observations:",
        keep.sum(),
        "tasks",
        {k: round(v, 3) for k, v in results[("prior", "n <= 3,000", 0)].items()},
    )
    fitted = pfn.PFN(IID_INPUTS, params=PARAMS, seed=0).fit(Fi, Ei, Hi)
    results[("prior", "reference", 0)] = score(fitted.predict)
    print("full prior:", {k: round(v, 3) for k, v in results[("prior", "reference", 0)].items()})
pickle.dump(results, open(f"{WORK}/robustness_models_{part}.pkl", "wb"))
