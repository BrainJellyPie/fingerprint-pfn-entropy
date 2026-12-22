"""Train Fingerprint-PFN: the i.i.d. mode, the stream mode, the known-alphabet variant and the 90% intervals.
Run generate_tasks.py and generate_multiscale.py first; the models are written to models/."""

import pickle, numpy as np
from paths import MODELS
import core, model as pfn

PARAMS = dict(n_estimators=1500, learning_rate=0.02, num_leaves=31, colsample_bytree=0.7, reg_lambda=0.0)
IID_INPUTS = list(range(core.N_COUNT_FEATURES + core.N_PYM_FEATURES))  # 51 inputs of the i.i.d. mode
STREAM_INPUTS = list(
    range(core.N_COUNT_FEATURES + core.N_PYM_FEATURES + core.N_ORDER_FEATURES)
)  # 73 inputs of the stream mode
KNOWN_K_INPUTS = IID_INPUTS + [
    len(STREAM_INPUTS) + j for j in range(3)
]  # i.i.d. inputs and the three known-alphabet inputs
SEEDS = (0, 1, 2, 3)


def main():
    F, E, H, M = pfn.load_tasks(("tasks_1", "tasks_2", "tasks_3", "tasks_4"))
    iid = (M["mode"] == "iid").values
    FM, EM, HM, _ = pfn.load_tasks(("multiscale",))
    FA, EA, HA = np.vstack([F, FM]), np.vstack([E, EM]), np.concatenate([H, HM])
    iid_mode = pfn.Ensemble([pfn.PFN(IID_INPUTS, params=PARAMS, seed=s).fit(F[iid], E[iid], H[iid]) for s in SEEDS])
    stream_mode = pfn.Ensemble([pfn.PFN(STREAM_INPUTS, params=PARAMS, seed=s).fit(FA, EA, HA) for s in SEEDS])
    pickle.dump(
        dict(
            iid=iid_mode,
            stream=stream_mode,
            iid_inputs=IID_INPUTS,
            stream_inputs=STREAM_INPUTS,
            parameters=PARAMS,
            n_tasks_iid=int(iid.sum()),
            n_tasks_stream=len(HA),
        ),
        open(MODELS + "/fingerprint_pfn.pkl", "wb"),
    )
    K = M["S"].values[iid]
    known_k_mode = [
        pfn.KnownKPFN(KNOWN_K_INPUTS, params=PARAMS, seed=s).fit_known_k(F[iid], E[iid], H[iid], K) for s in SEEDS
    ]
    pickle.dump(
        dict(known_k=known_k_mode, known_k_inputs=KNOWN_K_INPUTS), open(MODELS + "/fingerprint_pfn_k.pkl", "wb")
    )

    # intervals: quantile regressors on the training tasks, calibrated on a random half of the held-out tasks of each mode
    FH, EH, HH, MH = pfn.load_tasks(("heldout",))
    FHm, EHm, HHm, _ = pfn.load_tasks(("multiscale_heldout",))
    out = {}
    iidH = (MH["mode"] == "iid").values
    for key, fcols, (Ft, Et, Ht), (Fc, Ec, Hc), center in (
        (
            "interval_iid",
            IID_INPUTS,
            (F[iid], E[iid], H[iid]),
            (FH[iidH], EH[iidH], HH[iidH]),
            iid_mode.members[0].center,
        ),
        (
            "interval_stream",
            STREAM_INPUTS,
            (FA, EA, HA),
            (np.vstack([FH, FHm]), np.vstack([EH, EHm]), np.concatenate([HH, HHm])),
            stream_mode.members[0].center,
        ),
    ):
        perm = np.random.default_rng(0).permutation(len(Hc))
        cal, tst = perm[: len(perm) // 2], perm[len(perm) // 2 :]
        iv = pfn.Interval(fcols, center).fit(Ft, Et, Ht).calibrate(Fc[cal], Ec[cal], Hc[cal])
        lo, hi = iv.interval(Fc[tst], Ec[tst])
        out[key] = iv
        print(
            key,
            "conformal quantile %.3f, coverage on the other half of the held-out tasks %.3f, median width %.3f"
            % (iv.correction, np.mean((lo <= Hc[tst]) & (Hc[tst] <= hi)), np.median(hi - lo)),
        )
    models = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))
    models.update(out)
    pickle.dump(models, open(MODELS + "/fingerprint_pfn.pkl", "wb"))


if __name__ == "__main__":
    main()
