"""i.i.d.-mode models for Supplementary Table 41: the input groups with three training seeds (0, 1 and 2), and changed task priors."""
import os, sys, pickle, time, numpy as np, pandas as pd
import pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import DATA, WORK, MODELS, RESULTS, THIRD_PARTY, CODE
import model as MD
from lightgbm import LGBMRegressor
FM = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb")); PARAMS = FM["PARAMS"]; NOORD = FM["NOORD"]
F, E, H, MT = MD.load_pool(("shard1", "shard2", "shard3", "shard4")); iid = (MT["mode"] == "iid").values
FH, EH, HH, MH = MD.load_pool(("holdout",)); iidH = (MH["mode"] == "iid").values
def ev(name):
    z = np.load(f"{WORK}/eval_{name}.npz"); M = pd.read_pickle(f"{WORK}/eval_{name}_meta.pkl"); return z["F"], MD.clean_E(z["E"]), M
SETS = {k: ev(k) for k in ("dev_iid", "test_iid", "confirmation")}
rm = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
def score(pred):
    out = dict(sim=rm(pred(FH[iidH], EH[iidH]), HH[iidH]))
    for k, nm in (("dev_iid", "dev"), ("test_iid", "test"), ("confirmation", "conf")):
        Fx, Ex, Mx = SETS[k]; p = pred(Fx, Ex); out[nm] = rm(p, Mx["H"].values)
        if k == "test_iid":
            big = (Mx["n"] >= 10000).values; out["test_n>=10k"] = rm(p[big], Mx["H"].values[big])
    return out
class WPFN(MD.PFN):
    def fitw(self, F_, E_, H_, w):
        if self.centre is None:
            r = np.sqrt(((E_[:, self.bank] - H_[:, None]) ** 2).mean(0)); self.centre = [self.bank[i] for i in np.argsort(r)[:3]]
        X, m = self._X(F_, E_); self.reg = LGBMRegressor(random_state=self.seed, **self.params).fit(X, H_ - m, sample_weight=w); return self
OUT = {}; t0 = time.time()
G_FP, G_LC, G_PY = MD.G_FP, MD.G_LC, MD.G_PY
abl = {"full": dict(fcols=NOORD), "no thinning": dict(fcols=G_FP + G_PY), "fingerprint only": dict(fcols=G_FP), "no PYM parameters": dict(fcols=G_FP + G_LC),
       "no classical": dict(fcols=NOORD, bank=[], residual=False), "classical only": dict(fcols=[]), "no center": dict(fcols=NOORD, residual=False)}
what = sys.argv[1] if len(sys.argv) > 1 else "all"
if what in ("all", "abl"):
    for nm, kw in abl.items():
        for seed in (0, 1, 2):
            kw2 = dict(kw); mdl = MD.PFN(kw2.pop("fcols"), params=PARAMS, seed=seed, **kw2).fit(F[iid], E[iid], H[iid])
            OUT[("abl", nm, seed)] = score(mdl.predict); print("abl", nm, seed, {k: round(v, 3) for k, v in OUT[("abl", nm, seed)].items()}, "%.0fs" % (time.time() - t0), flush=True)
if what in ("all", "prior"):
    Mi = MT[iid].reset_index(drop=True); Fi, Ei, Hi = F[iid], E[iid], H[iid]
    fams = sorted(Mi["fam"].unique()); rng = np.random.default_rng(2027)
    for j in range(4):
        fw = dict(zip(fams, np.exp(rng.normal(0, 0.7, len(fams))))); w = Mi["fam"].map(fw).values
        mdl = WPFN(NOORD, params=PARAMS, seed=0).fitw(Fi, Ei, Hi, w); OUT[("prior", f"reweighted {j}", 0)] = score(mdl.predict)
        print("reweight", j, {k: round(v, 2) for k, v in fw.items()}, {k: round(v, 3) for k, v in OUT[("prior", f"reweighted {j}", 0)].items()}, flush=True)
    PL = {"zipf", "pareto", "cutoff", "py"}
    keep = ~Mi["comps"].apply(lambda c: any(x in PL for x in c)).values
    mdl = MD.PFN(NOORD, params=PARAMS, seed=0).fit(Fi[keep], Ei[keep], Hi[keep]); OUT[("prior", "no power-law families", 0)] = score(mdl.predict)
    print("no power laws", keep.sum(), {k: round(v, 3) for k, v in OUT[("prior", "no power-law families", 0)].items()}, flush=True)
    keep = (Mi["S"] <= 20000).values
    mdl = MD.PFN(NOORD, params=PARAMS, seed=0).fit(Fi[keep], Ei[keep], Hi[keep]); OUT[("prior", "support <= 20,000", 0)] = score(mdl.predict)
    print("S<=2e4", keep.sum(), {k: round(v, 3) for k, v in OUT[("prior", "support <= 20,000", 0)].items()}, flush=True)
    keep = (Mi["n"] <= 3000).values
    mdl = MD.PFN(NOORD, params=PARAMS, seed=0).fit(Fi[keep], Ei[keep], Hi[keep]); OUT[("prior", "n <= 3,000", 0)] = score(mdl.predict)
    print("n<=3000", keep.sum(), {k: round(v, 3) for k, v in OUT[("prior", "n <= 3,000", 0)].items()}, flush=True)
    mdl = MD.PFN(NOORD, params=PARAMS, seed=0).fit(Fi, Ei, Hi); OUT[("prior", "reference", 0)] = score(mdl.predict)
    print("reference", {k: round(v, 3) for k, v in OUT[("prior", "reference", 0)].items()}, flush=True)
pickle.dump(OUT, open(f"{WORK}/robustness_retrain_{what}.pkl", "wb")); print("done %.0fs" % (time.time() - t0))
