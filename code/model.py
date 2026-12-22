"""The regression models of Fingerprint-PFN and their prediction intervals."""

import pickle
import numpy as np
import pandas as pd
from paths import WORK
import core
from lightgbm import LGBMRegressor

ESTIMATORS = core.ESTIMATORS
ESTIMATOR_INDEX = {k: i for i, k in enumerate(ESTIMATORS)}
FINGERPRINT_INPUTS = list(range(0, 43))
THINNING_INPUTS = list(range(43, 49))
PYM_INPUTS = [49, 50]
ORDER_INPUTS = list(range(51, 51 + core.N_ORDER_FEATURES))


def fill_missing(E):
    E = np.array(E, float).copy()
    bad = ~np.isfinite(E[:, ESTIMATOR_INDEX["Unseen"]])
    E[bad, ESTIMATOR_INDEX["Unseen"]] = E[bad, ESTIMATOR_INDEX["Chao-Wang-Jost"]]
    bad = ~np.isfinite(E)
    E[bad] = np.take(E[:, ESTIMATOR_INDEX["Chao-Wang-Jost"]], np.nonzero(bad)[0])
    return E


def load_tasks(names=("tasks_1", "tasks_2", "tasks_3", "tasks_4")):
    Fs, Es, Hs, Ms = [], [], [], []
    for nm in names:
        z = np.load(f"{WORK}/tasks/{nm}.npz")
        Fs.append(z["F"])
        Es.append(z["E"])
        Hs.append(z["H"])
        Ms += pickle.load(open(f"{WORK}/tasks/{nm}_meta.pkl", "rb"))
    M = pd.DataFrame(Ms)
    M["file"] = np.repeat(names, [len(h) for h in Hs])
    return np.vstack(Fs), fill_missing(np.vstack(Es)), np.concatenate(Hs), M


class PFN:
    """Gradient-boosted regression of H - m on the inputs, where the robust center m is the median of three classical estimates."""

    def __init__(self, fcols, estimators=None, center=None, residual=True, params=None, seed=0, model="lgbm"):
        self.fcols = list(fcols)
        self.estimators = (
            list(range(len(ESTIMATORS)))
            if estimators is None
            else [ESTIMATOR_INDEX[b] if isinstance(b, str) else b for b in estimators]
        )
        self.center = center
        self.residual = residual
        self.seed = seed
        self.model = model
        self.params = dict(
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=1.0,
            verbose=-1,
            n_jobs=2,
        )
        if params:
            self.params.update(params)

    def _X(self, F, E):
        m = np.median(E[:, self.center], axis=1) if self.residual else np.zeros(len(E))
        Eb = E[:, self.estimators]
        X = np.c_[F[:, self.fcols], (Eb - m[:, None]) if self.residual else Eb, m]
        return X, m

    def fit(self, F, E, H):
        if self.center is None:
            rm = np.sqrt(((E[:, self.estimators] - H[:, None]) ** 2).mean(0))
            self.center = [self.estimators[i] for i in np.argsort(rm)[:3]]
        X, m = self._X(F, E)
        if self.model == "lgbm":
            self.reg = LGBMRegressor(random_state=self.seed, **self.params).fit(X, H - m)
        elif self.model == "hgb":
            from sklearn.ensemble import HistGradientBoostingRegressor

            self.reg = HistGradientBoostingRegressor(
                max_iter=1500, learning_rate=0.05, max_leaf_nodes=63, random_state=self.seed
            ).fit(X, H - m)
        elif self.model == "mlp":
            from sklearn.neural_network import MLPRegressor
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import make_pipeline

            self.reg = make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(256, 256, 128),
                    alpha=1e-4,
                    learning_rate_init=1e-3,
                    max_iter=200,
                    early_stopping=True,
                    random_state=self.seed,
                ),
            ).fit(np.nan_to_num(X), H - m)
        return self

    def predict(self, F, E):
        X, m = self._X(np.atleast_2d(F), np.atleast_2d(E))
        X = np.nan_to_num(X) if self.model == "mlp" else X
        return np.maximum(m + self.reg.predict(X), 0.0)


class Ensemble:
    def __init__(self, members):
        self.members = members

    def predict(self, F, E, separate=False):
        P = np.array([mm.predict(F, E) for mm in self.members])
        return P if separate else P.mean(0)


def known_k_inputs(F, K):
    K = np.asarray(K, float)
    return np.c_[np.log(K), np.log(K) - F[:, 0], np.exp(F[:, 1]) / K]


class KnownKPFN(PFN):
    """Known-alphabet variant: the number of categories K enters as three further inputs."""

    def fit_known_k(self, F, E, H, K):
        return self.fit(np.c_[F, known_k_inputs(F, K)], E, H)

    def predict_known_k(self, F, E, K):
        return self.predict(np.c_[F, known_k_inputs(F, K)], E)


class Interval(PFN):
    """Split conformal interval (conformalized quantile regression) for H - m around the robust center."""

    def __init__(self, fcols, center, alpha=0.1, params=None):
        super().__init__(fcols, center=center)
        self.alpha = alpha
        self.qparams = dict(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=31,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            verbose=-1,
            n_jobs=2,
        )
        if params:
            self.qparams.update(params)

    def fit(self, F, E, H):
        X, m = self._X(F, E)
        self.lo = LGBMRegressor(objective="quantile", alpha=self.alpha / 2, **self.qparams).fit(X, H - m)
        self.hi = LGBMRegressor(objective="quantile", alpha=1 - self.alpha / 2, **self.qparams).fit(X, H - m)
        self.correction = 0.0
        return self

    def quantiles(self, F, E):
        X, m = self._X(np.atleast_2d(F), np.atleast_2d(E))
        return m + self.lo.predict(X), m + self.hi.predict(X)

    def calibrate(self, F, E, H):
        lo, hi = self.quantiles(F, E)
        s = np.maximum(lo - H, H - hi)
        self.correction = float(np.quantile(s, np.ceil((1 - self.alpha) * (len(s) + 1)) / len(s)))
        return self

    def interval(self, F, E):
        lo, hi = self.quantiles(F, E)
        return lo - self.correction, hi + self.correction
