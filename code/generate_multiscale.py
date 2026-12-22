"""Simulated multi-scale streams for training and held-out evaluation."""

import os
import pickle
import numpy as np
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
from paths import WORK
import core
from concurrent.futures import ProcessPoolExecutor

OUT = WORK + "/tasks"
os.makedirs(OUT, exist_ok=True)
batches = [("multiscale", 330001, 24000), ("multiscale_heldout", 340001, 4000)]
if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        for name, seed, m in batches:
            if os.path.exists(f"{OUT}/{name}.npz"):
                continue
            args = [(seed * 1000 + j, 500, {}) for j in range(m // 500)]
            parts = list(ex.map(core.make_multiscale_batch, args))
            F = np.vstack([q[0] for q in parts])
            E = np.vstack([q[1] for q in parts])
            H = np.concatenate([q[2] for q in parts])
            M = [x for q in parts for x in q[3]]
            np.savez(f"{OUT}/{name}.npz", F=F, E=E, H=H)
            pickle.dump(M, open(f"{OUT}/{name}_meta.pkl", "wb"))
            print(name, len(F), "streams")
