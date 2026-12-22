"""Zipf-Mandelbrot laws at further sample sizes, and models trained without related families.
samples: the grid of code/eval_zipf_languages_kmers.py at n = 100 and n = 10,000.
models:  i.i.d. mode trained without the Zipf-Mandelbrot family, and without all four power-law families, with the mixtures that contain them removed, on the grids at n = 100, 1,000 and 10,000.
Usage: python zipf_mandelbrot_grids.py samples|models   (after code/eval_zipf_languages_kmers.py zipf_mandelbrot)"""

import os
import sys
import pickle
import pathlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS
from concurrent.futures import ProcessPoolExecutor


def samples():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    import eval_zipf_languages_kmers as grids

    S, ratios = np.round(np.linspace(0.6, 2.2, 9), 2), np.logspace(-2, 2, 9)
    with ProcessPoolExecutor() as ex:
        for n, seed in ((100, 54000), (10000, 55000)):
            rows = [
                x
                for r in ex.map(grids.zipf_mandelbrot_samples, [(s, ratios, n, 25, seed + i) for i, s in enumerate(S)])
                for x in r
            ]
            grids.save(rows, f"zipf_mandelbrot_{n}")
            print("n =", n, len(rows), "samples")


def models():
    import model as pfn, train as training

    F, E, H, M = pfn.load_tasks(("tasks_1", "tasks_2", "tasks_3", "tasks_4"))
    i = (M["mode"] == "iid").values
    F, E, H, C = F[i], E[i], H[i], M["comps"].values[i]
    out = {}
    final = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))["iid"]
    for name, drop in (
        ("full prior", None),
        ("without Zipf-Mandelbrot", {"zipf"}),
        ("without power laws", {"zipf", "pareto", "cutoff", "py"}),
    ):
        if drop is None:
            p = final
        else:
            k = np.array([not any(x in drop for x in c) for c in C])
            p = pfn.Ensemble(
                [
                    pfn.PFN(training.IID_INPUTS, params=training.PARAMS, seed=s).fit(F[k], E[k], H[k])
                    for s in training.SEEDS
                ]
            )
        for g in ("zipf_mandelbrot_100", "zipf_mandelbrot", "zipf_mandelbrot_10000"):
            z = np.load(f"{WORK}/eval_{g}.npz")
            out[(name, g)] = p.predict(z["F"], pfn.fill_missing(z["E"]))
            print(
                name,
                g,
                round(
                    float(
                        np.sqrt(
                            np.mean((out[(name, g)] - pd.read_pickle(f"{WORK}/eval_{g}_meta.pkl")["H"].values) ** 2)
                        )
                    ),
                    3,
                ),
            )
    pickle.dump(out, open(f"{WORK}/grid_variants.pkl", "wb"))


if __name__ == "__main__":
    {"samples": samples, "models": models}[sys.argv[1]]()
