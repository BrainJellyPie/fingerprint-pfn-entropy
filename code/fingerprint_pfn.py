"""Entropy estimate of one sample with the trained Fingerprint-PFN models.

Usage:
    import fingerprint_pfn as fp
    models = fp.load_models("models/fingerprint_pfn.pkl", "models/fingerprint_pfn_k.pkl")
    fp.estimate(tokens=["the", "cat", "the", ...], mode="stream", models=models)
    fp.estimate(counts=[12, 7, 3, 1, 1], mode="iid", models=models, K=None)

mode: "iid" for independent draws, "stream" for a contiguous stretch of ordered tokens,
"auto" for the rule that applies the stream mode when the largest order z-score exceeds 3.
K: optional number of categories (alphabet size); uses the K-aware variant in i.i.d. mode.
Returns a dict with the estimate in nats, the mode used, the largest order z-score and, when interval
models from train.py are loaded, the 90% interval.
"""
import pickle
import numpy as np
import core
import model as MD


def load_models(path_main, path_kaware=None):
    models = pickle.load(open(path_main, "rb"))
    if path_kaware is not None:
        models.update(pickle.load(open(path_kaware, "rb")))
    return models


def _kfeat(F, K):
    K = np.asarray(K, float)
    return np.c_[np.log(K), np.log(K) - F[:, 0], np.exp(F[:, 1]) / K]


def estimate(tokens=None, counts=None, mode="iid", models=None, K=None, seed=0):
    if (tokens is None) == (counts is None):
        raise ValueError("give either tokens or counts")
    rng = np.random.default_rng(seed)
    if tokens is None:
        counts = np.asarray(counts, int)
        counts = counts[counts > 0]
        tokens = rng.permutation(np.repeat(np.arange(len(counts)), counts))
        if mode != "iid":
            raise ValueError("counts carry no order; use mode='iid' or pass tokens")
    _, tok = np.unique(np.asarray(tokens), return_inverse=True)
    F, E = core.features(tok, rng)
    F, E = np.atleast_2d(F), MD.clean_E(np.atleast_2d(E))
    zmax = float(F[0, MD.G_ORD[0] + core.ORDER_NAMES.index("zmax")])
    used = mode if mode != "auto" else ("stream" if zmax > 3 else "iid")
    if K is not None and used == "iid":
        est = float(np.mean([m.predict(np.c_[F, _kfeat(F, [K])], E) for m in models["EXCHK"]]))
        used = "iid+K"
    else:
        est = float((models["STRM"] if used == "stream" else models["EXCH"]).predict(F, E)[0])
    out = {"estimate": est, "mode": used, "zmax": zmax}
    key = {"iid": "INT_EXCH", "stream": "INT_STRM"}.get(used)
    if key in models:
        lo, hi = models[key].interval(F, E)
        out["interval"] = (float(lo[0]), float(hi[0]))
    return out
