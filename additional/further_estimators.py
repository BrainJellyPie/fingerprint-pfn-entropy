"""Profile maximum likelihood (PML) and the polynomial estimator of Wu and Yang (WY) on the evaluation samples.
PML: approximate algorithm of Pavlichin, Jiao and Weissman (github.com/dmitrip/PML, python/pml.py).
WY: code of the authors (github.com/Albuso0/entropy, entropy.py and coeffs.txt); it needs the number of categories, set to the Chao1 richness or to the true value.
Usage: python further_estimators.py test_iid,confirmation,test_stream,second_stream,second_iid"""

import sys
import pickle
import importlib.util
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, THIRD_PARTY
import core
from scipy.special import digamma
from concurrent.futures import ProcessPoolExecutor


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


PML = _load("pml", f"{THIRD_PARTY}/PML/python/pml.py")
WY = _load("wy", f"{THIRD_PARTY}/WY/entropy.py")
PML.harmonic_number = lambda k: float(digamma(k + 1) + np.euler_gamma)  # same value as the sum in pml.py
LINES = open(f"{THIRD_PARTY}/WY/coeffs.txt").read().strip().split("\n")
WY.read_coeffs = lambda degree: np.array(LINES[degree - 1].split()[1:], float)


def h_pml(v, m, n):
    if not (v > 1).any():
        return float(np.log(n))  # no repeated category: the PML entropy is infinite, as for PYM
    p = PML.approximate_PML_from_histogram(np.repeat(v, m.astype(int)))
    p = p[p > 0]
    rest = 1 - p.sum()
    if rest > 1e-9:
        return float(np.log(n))  # continuous part: infinite entropy
    return float(-(p * np.log(p)).sum())


def h_wy(v, m, n, K):
    K = max(float(K), float(m.sum()), 3.0)
    return min(
        float(WY.Entropy(K).estimate([(int(a), float(b)) for a, b in zip(v, m)]) * np.log(2)), float(np.log(K))
    )  # bounded by log K


def compute(a):
    out = []
    for (v, m), K in a:
        n = int((v * m).sum())
        out.append((h_pml(v, m, n), h_wy(v, m, n, core.base.chao1(v, m, n)), h_wy(v, m, n, K)))
    return out


if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        fps = pickle.load(open(f"{WORK}/fingerprints_{st}.pkl", "rb"))
        K = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl")["K"].values
        L = list(zip(fps, K))
        parts = [L[i : i + 60] for i in range(0, len(L), 60)]
        with ProcessPoolExecutor() as ex:
            X = np.array([x for r in ex.map(compute, parts) for x in r])
        if st == "confirmation":  # WY with the alphabet size, the number of possible k-mers
            A = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl")["A"].values
            np.save(
                f"{WORK}/wy_alphabet_{st}.npy",
                np.array([h_wy(v, m, int((v * m).sum()), a) for (v, m), a in zip(fps, A)]),
            )
        np.save(f"{WORK}/further_{st}.npy", X)
        print(st, len(X), "samples")
