
"""Training and prediction utilities for Fingerprint-PFN."""
import os, sys, pickle, numpy as np, pandas as pd
from paths import DATA, WORK, MODELS, RESULTS, THIRD_PARTY, CODE
import core
from lightgbm import LGBMRegressor
BANK = core.BANK; IB = {k: i for i, k in enumerate(BANK)}
G_FP = list(range(0, 43)); G_LC = list(range(43, 49)); G_PY = [49, 50]; G_ORD = list(range(51, 51 + core.NORD))
G_ORD_DIFF = [51 + i for i, nm in enumerate(core.ORDER_NAMES) if nm.startswith("d_")]
def clean_E(E):
    E = np.array(E, float).copy(); bad = ~np.isfinite(E[:, IB["VV unseen"]]); E[bad, IB["VV unseen"]] = E[bad, IB["Chao-Wang-Jost"]]
    bad = ~np.isfinite(E); E[bad] = np.take(E[:, IB["Chao-Wang-Jost"]], np.nonzero(bad)[0]); return E
def load_pool(names=("shard1", "shard2", "shard3", "shard4")):
    Fs, Es, Hs, Ms = [], [], [], []
    for nm in names:
        z = np.load(f"{WORK}/tasks/{nm}.npz"); Fs.append(z["F"]); Es.append(z["E"]); Hs.append(z["H"]); Ms += pickle.load(open(f"{WORK}/tasks/{nm}_meta.pkl", "rb"))
    M = pd.DataFrame(Ms); M["shard"] = np.repeat(names, [len(h) for h in Hs])
    return np.vstack(Fs), clean_E(np.vstack(Es)), np.concatenate(Hs), M
class PFN:
    """residual corrector on top of a robust classical centre."""
    def __init__(self, fcols, bank=None, centre=None, residual=True, params=None, seed=0, model="lgbm"):
        self.fcols = list(fcols); self.bank = list(range(len(BANK))) if bank is None else [IB[b] if isinstance(b, str) else b for b in bank]
        self.centre = centre; self.residual = residual; self.seed = seed; self.model = model
        self.params = dict(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, verbose=-1, n_jobs=2)
        if params: self.params.update(params)
    def _X(self, F, E):
        m = np.median(E[:, self.centre], axis=1) if self.residual else np.zeros(len(E))
        Eb = E[:, self.bank]; X = np.c_[F[:, self.fcols], (Eb - m[:, None]) if self.residual else Eb, m]; return X, m
    def fit(self, F, E, H):
        if self.centre is None:
            rm = np.sqrt(((E[:, self.bank] - H[:, None]) ** 2).mean(0)); self.centre = [self.bank[i] for i in np.argsort(rm)[:3]]
        X, m = self._X(F, E)
        if self.model == "lgbm": self.reg = LGBMRegressor(random_state=self.seed, **self.params).fit(X, H - m)
        elif self.model == "hgb":
            from sklearn.ensemble import HistGradientBoostingRegressor
            self.reg = HistGradientBoostingRegressor(max_iter=1500, learning_rate=0.05, max_leaf_nodes=63, random_state=self.seed).fit(X, H - m)
        elif self.model == "mlp":
            from sklearn.neural_network import MLPRegressor; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
            self.reg = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 256, 128), alpha=1e-4, learning_rate_init=1e-3, max_iter=200, early_stopping=True, random_state=self.seed)).fit(np.nan_to_num(X), H - m)
        return self
    def predict(self, F, E):
        X, m = self._X(np.atleast_2d(F), np.atleast_2d(E)); X = np.nan_to_num(X) if self.model == "mlp" else X
        return np.maximum(m + self.reg.predict(X), 0.0)
class Ens:
    def __init__(self, members): self.members = members
    def predict(self, F, E, all_=False):
        P = np.array([mm.predict(F, E) for mm in self.members]); return P if all_ else P.mean(0)

def kfeat(F, K):
    K = np.asarray(K, float); return np.c_[np.log(K), np.log(K) - F[:, 0], np.exp(F[:, 1]) / K]
class PFNK(PFN):
    """Known-alphabet variant: the number of categories K enters as three further inputs."""
    def fitK(self, F, E, H, K): return self.fit(np.c_[F, kfeat(F, K)], E, H)
    def predictK(self, F, E, K): return self.predict(np.c_[F, kfeat(F, K)], E)


class Interval(PFN):
    """Split conformal interval (conformalized quantile regression) for H - m around the robust center."""
    def __init__(self, fcols, centre, alpha=0.1, params=None):
        super().__init__(fcols, centre=centre)
        self.alpha = alpha
        self.qparams = dict(n_estimators=800, learning_rate=0.03, num_leaves=31, colsample_bytree=0.7, subsample=0.8, subsample_freq=1, verbose=-1, n_jobs=2)
        if params: self.qparams.update(params)
    def fit(self, F, E, H):
        X, m = self._X(F, E)
        self.lo = LGBMRegressor(objective="quantile", alpha=self.alpha / 2, **self.qparams).fit(X, H - m)
        self.hi = LGBMRegressor(objective="quantile", alpha=1 - self.alpha / 2, **self.qparams).fit(X, H - m)
        self.q = 0.0
        return self
    def _raw(self, F, E):
        X, m = self._X(np.atleast_2d(F), np.atleast_2d(E)); return m + self.lo.predict(X), m + self.hi.predict(X)
    def calibrate(self, F, E, H):
        lo, hi = self._raw(F, E); s = np.maximum(lo - H, H - hi)
        self.q = float(np.quantile(s, np.ceil((1 - self.alpha) * (len(s) + 1)) / len(s))); return self
    def interval(self, F, E):
        lo, hi = self._raw(F, E); return lo - self.q, hi + self.q
