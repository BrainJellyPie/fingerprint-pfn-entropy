"""Collect the outputs of the additional analyses into results/, from which tables_48_54.py prints Supplementary Tables 48-54.
Usage: python collect_tables_48_54.py   (after second_confirmation_samples.py, thinned_windows.py, pym_estimates.py, further_estimators.py and known_k_bounds.py)
"""

import sys, pathlib, pickle, numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS, RESULTS
import core, model as pfn, analysis

PROPOSED = "Fingerprint-PFN"
CONTIG = "contiguous window"
final = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))
members = lambda f: pickle.load(open(f"{MODELS}/{f}", "rb"))["known_k"]
KNOWN, BOUND = members("fingerprint_pfn_k.pkl"), members("fingerprint_pfn_k_bound.pkl")
known = lambda ms, F, E, K: np.mean([m.predict(np.c_[F, pfn.known_k_inputs(F, K)], E) for m in ms], 0)


def second_confirmation():
    out = []
    for st in ("second_iid", "second_stream"):
        R, F, E, _ = analysis.load_eval(st)
        R = R.reset_index(drop=True)
        w = (R["mode"] == CONTIG).values
        R["iid"], R["stream"] = final["iid"].predict(F, E), final["stream"].predict(F, E)
        R[PROPOSED] = np.where(w, R["stream"], R["iid"])
        R["zmax"] = F[:, pfn.ORDER_INPUTS[0] + core.ORDER_NAMES.index("zmax")]
        if "interval_iid" in final:  # 90% intervals of code/train.py
            (l1, h1), (l2, h2) = final["interval_iid"].interval(F, E), final["interval_stream"].interval(F, E)
            R["interval low"], R["interval high"] = np.where(w, l2, l1), np.where(w, h2, h1)
        R["set"] = st
        out.append(R)
    return pd.concat(out, ignore_index=True)


def further():
    out = []
    for st in ("test_iid", "test_stream", "confirmation", "second_iid", "second_stream"):
        M = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl").reset_index(drop=True)
        X = np.load(f"{WORK}/further_{st}.npy")
        d = M[["data", "mode", "n", "H", "K"]].assign(
            set=st, **{"PML": X[:, 0], "WY, Chao1 K": X[:, 1], "WY, true K": X[:, 2]}
        )
        if st == "confirmation":
            d["WY, alphabet K"] = np.load(f"{WORK}/wy_alphabet_confirmation.npy")
        out.append(d)
    return pd.concat(out, ignore_index=True)


def thinned():
    M = pd.read_pickle(f"{WORK}/eval_test_stream_meta.pkl").reset_index(drop=True)
    E = pfn.fill_missing(np.load(f"{WORK}/eval_test_stream.npz")["E"])
    th = pickle.load(open(f"{WORK}/thinned_test_stream.pkl", "rb"))
    rows = []
    for i in np.flatnonzero((M["mode"] == CONTIG).values):
        for g in (1, 2, 4, 8):
            v = (
                [E[i, pfn.ESTIMATOR_INDEX[k]] for k in ("Chao-Shen", "Chao-Wang-Jost", "Unseen")]
                if g == 1
                else th[i][g][:3]
            )
            rows.append((M["data"][i], M["n"][i], M["H"][i], g, *v))
    return pd.DataFrame(rows, columns=["data", "n", "H", "gap", "Chao–Shen", "CWJ", "Unseen"])


def bounds():
    out = []
    for st, k in (("dev_iid", "K"), ("test_iid", "K"), ("confirmation", "A"), ("kmer", None)):
        z = np.load(f"{WORK}/eval_{st}.npz")
        M = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl").reset_index(drop=True)
        E = pfn.fill_missing(z["E"])
        K = 4.0 ** M["k"].values if k is None else M[k].values.astype(float)
        d = M[["n", "H"]].assign(
            set=st,
            K_input=K,
            **{
                PROPOSED: final["iid"].predict(z["F"], E),
                PROPOSED + "+K": known(KNOWN, z["F"], E, K),
                "trained on upper bounds": known(BOUND, z["F"], E, K),
            },
        )
        if k is None:
            d["k"] = M["k"]
        out.append(d)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    for name, f in (
        ("predictions_second_confirmation", second_confirmation),
        ("further_estimators", further),
        ("thinned_windows", thinned),
        ("known_bounds", bounds),
    ):
        d = f()
        d.to_pickle(f"{RESULTS}/{name}.pkl")
        print(name, len(d), "rows")
