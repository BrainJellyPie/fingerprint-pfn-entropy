"""Entropy estimate of one sample with the trained Fingerprint-PFN models.

Usage:
    import fingerprint_pfn as fp
    models = fp.load_models("models/fingerprint_pfn.pkl", "models/fingerprint_pfn_k.pkl")
    fp.estimate(tokens=["the", "cat", "the", ...], mode="stream", models=models)
    fp.estimate(counts=[12, 7, 3, 1, 1], mode="iid", models=models, K=None)

mode: "iid" for independent draws, "stream" for a contiguous stretch of ordered tokens,
"auto" for the rule that applies the stream mode when the largest order z-score exceeds 3,
"singleton_free" for counts from which the categories seen once were removed (needs models/fingerprint_pfn_singleton_free.pkl).
Counts carry no order and are used with "iid" or "singleton_free".
K: optional number of categories (alphabet size), at least the number of observed categories; uses the known-alphabet variant in the i.i.d. mode.
repeats: number of independent random thinnings over which the estimate is averaged.
interval: "pooled" for the 90% interval of the article or "family" for the wider interval that is calibrated within
each family of the task prior (additional/family_calibration.py).
Returns a dict with the estimate in nats, the mode used, the largest order z-score (None for counts) and the 90% interval.
With models/fingerprint_pfn_expected_thinning.pkl, the i.i.d. mode uses expected thinning features and gives the same estimate for every seed.
The interval is None for the known-alphabet variant and for "singleton_free", which have no interval models, and it always contains the estimate.
"""

import pickle
import numpy as np
import core
import expected_features
import model as pfn


def load_models(path_main, path_known_k=None, path_singleton_free=None):
    models = pickle.load(open(path_main, "rb"))
    if path_known_k is not None:
        models.update(pickle.load(open(path_known_k, "rb")))
    if path_singleton_free is not None:
        models["singleton_free"] = pickle.load(open(path_singleton_free, "rb"))["iid"]
    return models


def thinning(counts, rng, repeats):
    """The six thinning features of base.features for independent random thinnings of the same counts."""
    c0 = np.asarray(counts, np.int64)
    n = c0.sum()
    h0, k0 = -(c0 / n * np.log(c0 / n)).sum(), np.log(len(c0))
    out = np.empty((repeats, 6))
    for r in range(repeats):
        c, s = c0, []
        for _ in range(3):
            c = rng.binomial(c, 0.5)
            c = c[c > 0]
            m = c.sum()
            s += [0.0, 0.0] if m < 2 else [-(c / m * np.log(c / m)).sum(), np.log(len(c))]
        out[r] = [h0 - s[0], s[0] - s[2], s[2] - s[4], k0 - s[1], s[1] - s[3], s[3] - s[5]]
    return out


def known_k_inputs(F, K):
    K = np.asarray(K, float)
    return np.c_[np.log(K), np.log(K) - F[:, 0], np.exp(F[:, 1]) / K]


def _checked(counts):
    """Counts of the observed categories as integers."""
    c = np.asarray(counts, float).ravel()
    if not np.all(np.isfinite(c)) or np.any(c < 0) or np.any(c != np.round(c)):
        raise ValueError("counts must be non-negative whole numbers, not proportions or normalized values")
    return c[c > 0].astype(np.int64)


def estimate(tokens=None, counts=None, mode="iid", models=None, K=None, seed=0, repeats=1, interval="pooled"):
    if (tokens is None) == (counts is None):
        raise ValueError("give either tokens or counts")
    if mode not in ("iid", "stream", "auto", "singleton_free"):
        raise ValueError("mode must be 'iid', 'stream', 'auto' or 'singleton_free'")
    if interval not in ("pooled", "family"):
        raise ValueError("interval must be 'pooled' or 'family'")
    rng = np.random.default_rng(seed)
    if tokens is None:
        if mode not in ("iid", "singleton_free"):
            raise ValueError("counts carry no order; use mode='iid' or pass tokens")
        c = _checked(counts)
    else:
        tok = np.unique(np.asarray(tokens), return_inverse=True)[1]
        c = np.bincount(tok) if len(tok) else np.zeros(0, np.int64)
    if c.sum() < 2:
        raise ValueError("the sample needs at least two observations")
    if K is not None and K < len(c):
        raise ValueError("K is smaller than the number of observed categories")
    if K is not None and mode != "iid":
        raise ValueError("K is used with mode='iid' only")
    if len(c) > models.get("max_categories", np.inf):
        raise ValueError(
            "the sample has more categories than the task prior of this model; use models/fingerprint_pfn.pkl"
        )
    if interval == "family" and "family_calibration" not in models:
        raise ValueError("interval='family' needs models/fingerprint_pfn.pkl")
    if tokens is None:  # features of the counts, without the order features
        F1, _ = core.base.features(c, rng)
        E, (a, d) = core.classical_estimates(c)
        F = np.r_[
            F1, np.log(a) if np.isfinite(a) else 0.0, d if np.isfinite(d) else 0.0, np.zeros(core.N_ORDER_FEATURES)
        ]
        zmax = None
    else:
        F, E = core.features(tok, rng)
        zmax = float(F[pfn.ORDER_INPUTS[0] + core.ORDER_NAMES.index("zmax")])
    F, E = np.atleast_2d(F), pfn.fill_missing(np.atleast_2d(E))
    used = mode if mode != "auto" else ("stream" if zmax > 3 else "iid")
    need = "known_k" if K is not None else used
    if need not in models:
        raise ValueError(
            "the loaded model files contain no model for this call; see the table of modes and models in README.md"
        )
    if "curve_without_repeats" in models:  # model with expected thinning features, without random draws
        v, m = core.fingerprint(c)
        F[0, pfn.THINNING_INPUTS] = expected_features.expected_thinning_features(v, m)
    elif repeats > 1:
        F, E = np.repeat(F, repeats, 0), np.repeat(E, repeats, 0)
        F[1:, pfn.THINNING_INPUTS] = thinning(c, rng, repeats - 1)
    if K is not None:
        est = float(np.mean([m.predict(np.c_[F, known_k_inputs(F, np.full(len(F), K))], E) for m in models["known_k"]]))
        used = "iid+K"
    else:
        est = float(models[used].predict(F, E).mean())
        if "curve_without_repeats" in models and c.max() == 1:
            est = float(np.polyval(models["curve_without_repeats"], np.log(c.sum())))
    out = {"estimate": est, "mode": used, "zmax": zmax, "interval": None}
    key = {"iid": "interval_iid", "stream": "interval_stream"}.get(used)
    if key in models:
        lo, hi = models[key].interval(F, E)
        w = 0.0
        if interval == "family":
            edges, q = models["family_calibration"]
            w = float(q[used][np.digitize(F[0, 0], edges)]) - models[key].correction
        lo, hi = float(lo.mean()) - w, float(hi.mean()) + w
        out["interval"] = (min(lo, hi, est), max(lo, hi, est))
    return out
