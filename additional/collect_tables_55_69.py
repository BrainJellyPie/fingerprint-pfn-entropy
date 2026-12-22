"""Combine the further analyses with the predictions and write them to results/, from which tables_55_69.py prints Supplementary Tables 55-69.
Usage: python collect_tables_55_69.py   (after collect_tables_48_54.py, nsb_over_k.py, natural_units.py, block_coverage.py, bootstrap_intervals.py, known_k_nsb.py, singleton_free.py and estimated_singletons.py)
"""

import os, sys, pathlib, pickle, numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS, RESULTS
import model as pfn
import analysis

PROPOSED, WINDOW = "Fingerprint-PFN", "contiguous window"
CLASSICAL = [b for b in analysis.BASELINES if b != "NSB (true K)"]
CENTER = [pfn.ESTIMATOR_INDEX[k] for k in ("Chao-Shen", "Chao-Wang-Jost", "Unseen")]
SETS = ("test_iid", "test_stream", "confirmation", "second_iid", "second_stream")
rmse = lambda e: float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))
final = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))
if "interval_iid" not in final:
    final.update(pickle.load(open(f"{WORK}/intervals.pkl", "rb")))  # interval models of code/train.py


class Linear:
    """Ridge regression of H - m on the differences between the classical estimates and m, on m, log n and, for the stream mode, the order features."""

    def __init__(self, order):
        self.order = order

    def _X(self, F, E):
        m = np.median(E[:, CENTER], 1)
        return (
            np.c_[
                np.ones(len(F)),
                np.clip(E - m[:, None], -10, 10),
                m,
                F[:, 0],
                F[:, pfn.ORDER_INPUTS] if self.order else np.zeros((len(F), 0)),
            ],
            m,
        )

    def fit(self, F, E, H):
        X, m = self._X(F, E)
        self.mu, self.sd = X.mean(0), X.std(0)
        self.mu[0], self.sd[0] = 0, 1
        self.sd[self.sd == 0] = 1
        Z = (X - self.mu) / self.sd
        self.w = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1]), Z.T @ (H - m))
        return self

    def predict(self, F, E):
        X, m = self._X(F, E)
        return np.maximum(m + ((X - self.mu) / self.sd) @ self.w, 0.0)


def linear_models():
    F, E, H, M = pfn.load_tasks(("tasks_1", "tasks_2", "tasks_3", "tasks_4"))
    FM, EM, HM, _ = pfn.load_tasks(("multiscale",))
    i = (M["mode"] == "iid").values
    return Linear(False).fit(F[i], E[i], H[i]), Linear(True).fit(np.vstack([F, FM]), np.vstack([E, EM]), np.r_[H, HM])


def all_samples():
    li, ls = linear_models()
    out = []
    for st in SETS:
        R, F, E, nsb_true_k = analysis.load_eval(st)
        R = R.reset_index(drop=True)
        w = (R["mode"] == WINDOW).values
        fps = pickle.load(open(f"{WORK}/fingerprints_{st}.pkl", "rb"))
        x = np.load(f"{WORK}/nsb_over_k_{st}.npy")
        R[PROPOSED] = np.where(w, final["stream"].predict(F, E), final["iid"].predict(F, E))
        R["linear"] = np.where(w, ls.predict(F, E), li.predict(F, E))
        R["pairs"] = [float((m * v * (v - 1) / 2).sum()) for v, m in fps]
        (l1, h1), (l2, h2) = final["interval_iid"].interval(F, E), final["interval_stream"].interval(F, E)
        R["interval low"], R["interval high"] = np.where(w, l2, l1), np.where(w, h2, h1)
        R["NSB averaged"], R["NSB fixed"], R["NSB fixed sd"], R["NSB true sd"] = x[:, 0], x[:, 1], x[:, 2], x[:, 4]
        R["CWJ sd"] = np.load(f"{WORK}/cwj_sd_{st}.npy")
        R["set"] = st
        if st.endswith("stream"):
            b = pd.read_pickle(f"{WORK}/block_coverage_{st}.pkl")
            assert np.allclose(b["n"].values, R["n"][w].values)
            R.loc[w, "Chao–Shen, blocks"] = b["blocks 10"].values
        out.append(R)
    return pd.concat(out, ignore_index=True), li, ls


def sampling_units(kinds):
    out = []
    for st in kinds:
        z = np.load(f"{WORK}/eval_{st}.npz")
        E = pfn.fill_missing(z["E"])
        M = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl").reset_index(drop=True)
        d = M.assign(set=st, **{k: E[:, j] for j, k in enumerate(CLASSICAL_ORDER)})
        d["PYM"] = z["PYM"]
        d["NSB (true K)"] = z["nsb_true_k"]
        F = z["F"].copy()
        if (
            st == "singletons"
        ):  # the samples with 1% added categories are those of robustness/perturbed_samples.py (Supplementary Table 47)
            G = {
                (r["data"], r["n"], r["rep"]): (r["Fa"], r["Ea"])
                for r in pickle.load(open(f"{WORK}/robustness_perturbed_iid.pkl", "rb"))
            }
            i = np.flatnonzero(d["share"] == 0.01)
            g = [G[(d["data"][j], d["n0"][j], d["rep"][j])] for j in i]
            F[i] = np.array([x[0] for x in g])
            E[i] = pfn.fill_missing(np.array([x[1] for x in g]))
        d[PROPOSED] = final["iid"].predict(F, E)
        d["interval low"], d["interval high"] = final["interval_iid"].interval(F, E)
        out.append(d)
    return pd.concat(out, ignore_index=True)


def large_corpora():
    """Windows and randomly ordered samples of the three corpora of more than a million words."""
    R, F, E, _ = analysis.load_eval("corpora")
    R = R.reset_index(drop=True)
    w = (R["mode"] == WINDOW).values
    R[PROPOSED] = np.where(w, final["stream"].predict(F, E), final["iid"].predict(F, E))
    return R


def without_singletons():
    """Evaluation samples without the categories seen once; samples that keep fewer than two categories are left out."""
    import singleton_free, pym_analytic

    model = pickle.load(open(MODELS + "/fingerprint_pfn_singleton_free.pkl", "rb"))["iid"]
    out = []
    for st in ("test_iid", "confirmation", "second_iid", "dev_iid"):
        F, E, k = singleton_free.load(st)
        M = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl").reset_index(drop=True)[k].reset_index(drop=True)
        fps = [f for f, u in zip(pickle.load(open(f"{WORK}/fingerprints_{st}.pkl", "rb")), k) if u]
        d = M[["data", "n", "H", "K"]].assign(set=st, **{c: E[:, j] for j, c in enumerate(CLASSICAL_ORDER)})
        h = np.array([pym_analytic.h_pym(v[v > 1], m[v > 1]) if m[v > 1].sum() > 1 else 0.0 for v, m in fps])
        d["PYM"] = np.where(np.isfinite(h), h, F[:, 0])
        d[PROPOSED] = final["iid"].predict(F, E)
        d["trained without singletons"] = model.predict(F, E)
        x = np.load(f"{WORK}/estimated_singletons_{st}.npy")
        x = x[np.isfinite(x[:, 0])]
        assert len(x) == len(d)
        d["Chao–Shen, estimated singletons"], d["CWJ, estimated singletons"], d["Unseen, estimated singletons"] = (
            x[:, 0],
            x[:, 1],
            x[:, 2],
        )
        out.append(d)
    return pd.concat(out, ignore_index=True)


CLASSICAL_ORDER = [
    "Plug-in",
    "Miller–Madow",
    "Jackknife",
    "Chao–Shen",
    "Grassberger",
    "James–Stein",
    "Zhang",
    "CWJ",
    "NSB (Chao1 K)",
    "PYM",
    "JVHW",
    "Unseen",
]  # order of core.ESTIMATORS

if __name__ == "__main__":
    X, li, ls = all_samples()
    X.to_pickle(f"{RESULTS}/predictions_all_samples.pkl")
    U = sampling_units(
        [
            k
            for k in ("languages", "communities", "repertoires", "plots", "singletons")
            if os.path.exists(f"{WORK}/eval_{k}.npz")
        ]
    )
    U.to_pickle(f"{RESULTS}/natural_units.pkl")
    f = f"{WORK}/known_k_nsb.pkl"
    if os.path.exists(f):
        pd.read_pickle(f).to_pickle(f"{RESULTS}/known_k_nsb.pkl")
    if os.path.exists(MODELS + "/fingerprint_pfn_singleton_free.pkl"):
        d = without_singletons()
        d.to_pickle(f"{RESULTS}/singleton_free.pkl")
    if os.path.exists(f"{WORK}/eval_corpora.npz"):
        large_corpora().to_pickle(f"{RESULTS}/large_corpora.pkl")
    if os.path.exists(f"{WORK}/wider_prior.pkl"):
        pd.DataFrame(
            [
                dict(limit=k[0], set=k[1], estimate=v)
                for k, v in pickle.load(open(f"{WORK}/wider_prior.pkl", "rb")).items()
            ]
        ).to_pickle(f"{RESULTS}/wider_prior.pkl")
