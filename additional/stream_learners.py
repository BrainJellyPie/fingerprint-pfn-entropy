"""Learners on the same simulated tasks.
size:   ridge regression whose coefficients vary with the sample size (inputs: 12 classical estimates minus the center, the center, f1/n and f2/n, each also multiplied by log n and its square), for both modes.
stream: histogram gradient boosting, a multilayer perceptron and one LightGBM model with the inputs of the stream mode.
Usage: python stream_learners.py size|stream   (after code/generate_tasks.py, code/generate_multiscale.py and code/eval_samples.py)
"""

import sys
import pathlib
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK
import model as pfn, train as training
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SETS = {
    "iid": ("dev_iid", "test_iid", "confirmation", "second_iid", "test_stream", "second_stream"),
    "stream": ("dev_stream", "test_stream", "second_stream", "corpora"),
}


def data(mode):
    if mode == "iid":
        F, E, H, M = pfn.load_tasks(("tasks_1", "tasks_2", "tasks_3", "tasks_4"))
        i = (M["mode"] == "iid").values
        tr = (F[i], E[i], H[i])
        F, E, H, M = pfn.load_tasks(("heldout",))
        i = (M["mode"] == "iid").values
        evaluation_set = {"heldout": (F[i], E[i], H[i])}
    else:
        tr = pfn.load_tasks(("tasks_1", "tasks_2", "tasks_3", "tasks_4", "multiscale"))[:3]
        h = [pfn.load_tasks((s,)) for s in ("heldout", "multiscale_heldout")]
        evaluation_set = {"heldout": tuple(np.concatenate([x[j] for x in h]) for j in range(3))}
    for st in SETS[mode]:
        z = np.load(f"{WORK}/eval_{st}.npz")
        evaluation_set[st] = (
            z["F"],
            pfn.fill_missing(z["E"]),
            pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl")["H"].values,
        )
    return tr, evaluation_set


def design(F, E, mode, center):
    m = np.median(E[:, center], 1)
    X = np.c_[E - m[:, None], m, F[:, 3], F[:, 4]]
    X = np.c_[X, F[:, pfn.ORDER_INPUTS]] if mode == "stream" else X
    s = (F[:, 0] - 7.0) / 2.0
    return np.nan_to_num(np.c_[X, s, s**2, X * s[:, None], X * s[:, None] ** 2]), m


def size():
    out = {}
    for mode in ("iid", "stream"):
        (F, E, H), evaluation_set = data(mode)
        center = list(np.argsort(np.sqrt(((E - H[:, None]) ** 2).mean(0)))[:3])
        X, m = design(F, E, mode, center)
        reg = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 7))).fit(X, H - m)
        for st, (Fe, Ee, He) in evaluation_set.items():
            X, m = design(Fe, Ee, mode, center)
            out[(mode, st)] = np.maximum(m + reg.predict(X), 0)
        print(
            mode,
            {st: round(float(np.sqrt(np.mean((out[(mode, st)] - v[2]) ** 2))), 3) for st, v in evaluation_set.items()},
        )
    pickle.dump(out, open(f"{WORK}/linear_by_size.pkl", "wb"))


def stream():
    (F, E, H), evaluation_set = data("stream")
    out = {}
    for name in ("lgbm", "hgb", "mlp"):
        reg = pfn.PFN(training.STREAM_INPUTS, params=training.PARAMS, model=name, seed=0).fit(F, E, H)
        for st, (Fe, Ee, He) in evaluation_set.items():
            out[(name, st)] = reg.predict(Fe, Ee)
        print(
            name,
            {st: round(float(np.sqrt(np.mean((out[(name, st)] - v[2]) ** 2))), 3) for st, v in evaluation_set.items()},
        )
    pickle.dump(out, open(f"{WORK}/stream_learners.pkl", "wb"))


if __name__ == "__main__":
    {"size": size, "stream": stream}[sys.argv[1]]()
