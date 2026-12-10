"""Train Fingerprint-PFN: the i.i.d. mode, the stream mode, the known-alphabet variant and the 90% intervals.
Run generate_tasks.py and generate_multiscale.py first; the models are written to models/."""
import pickle, numpy as np
from paths import MODELS
import core, model as MD

PARAMS = dict(n_estimators=1500, learning_rate=0.02, num_leaves=31, colsample_bytree=0.7, reg_lambda=0.0)
NOORD = list(range(core.NF1 + core.NPY))                     # 51 inputs of the i.i.d. mode
ALLF = list(range(core.NF1 + core.NPY + core.NORD))          # 73 inputs of the stream mode
NK = NOORD + [len(ALLF) + j for j in range(3)]               # i.i.d. inputs and the three known-alphabet inputs
SEEDS = (0, 1, 2, 3)


def main():
    F, E, H, M = MD.load_pool(("shard1", "shard2", "shard3", "shard4")); iid = (M["mode"] == "iid").values
    FM, EM, HM, _ = MD.load_pool(("hier1",))
    FA, EA, HA = np.vstack([F, FM]), np.vstack([E, EM]), np.concatenate([H, HM])
    EXCH = MD.Ens([MD.PFN(NOORD, params=PARAMS, seed=s).fit(F[iid], E[iid], H[iid]) for s in SEEDS])
    STRM = MD.Ens([MD.PFN(ALLF, params=PARAMS, seed=s).fit(FA, EA, HA) for s in SEEDS])
    pickle.dump(dict(EXCH=EXCH, STRM=STRM, NOORD=NOORD, ALLF=ALLF, PARAMS=PARAMS, n_train_exch=int(iid.sum()), n_train_stream=len(HA)),
                open(MODELS + "/fingerprint_pfn.pkl", "wb"))
    K = M["S"].values[iid]
    EXCHK = [MD.PFNK(NK, params=PARAMS, seed=s).fitK(F[iid], E[iid], H[iid], K) for s in SEEDS]
    pickle.dump(dict(EXCHK=EXCHK, NK=NK), open(MODELS + "/fingerprint_pfn_k.pkl", "wb"))

    # intervals: quantile regressors on the training tasks, calibrated on a random half of the held-out tasks of each mode
    FH, EH, HH, MH = MD.load_pool(("holdout",)); FHm, EHm, HHm, _ = MD.load_pool(("hier_holdout",))
    out = {}
    iidH = (MH["mode"] == "iid").values
    for key, fcols, (Ft, Et, Ht), (Fc, Ec, Hc), centre in (
            ("INT_EXCH", NOORD, (F[iid], E[iid], H[iid]), (FH[iidH], EH[iidH], HH[iidH]), EXCH.members[0].centre),
            ("INT_STRM", ALLF, (FA, EA, HA), (np.vstack([FH, FHm]), np.vstack([EH, EHm]), np.concatenate([HH, HHm])), STRM.members[0].centre)):
        perm = np.random.default_rng(0).permutation(len(Hc)); cal, tst = perm[: len(perm) // 2], perm[len(perm) // 2:]
        iv = MD.Interval(fcols, centre).fit(Ft, Et, Ht).calibrate(Fc[cal], Ec[cal], Hc[cal])
        lo, hi = iv.interval(Fc[tst], Ec[tst]); out[key] = iv
        print(key, "conformal quantile %.3f, coverage on the other half of the held-out tasks %.3f, median width %.3f"
              % (iv.q, np.mean((lo <= Hc[tst]) & (Hc[tst] <= hi)), np.median(hi - lo)))
    models = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb")); models.update(out)
    pickle.dump(models, open(MODELS + "/fingerprint_pfn.pkl", "wb"))


if __name__ == "__main__":
    main()
