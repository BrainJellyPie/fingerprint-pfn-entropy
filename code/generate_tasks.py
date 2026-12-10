"""Simulated training and held-out tasks of the four sampling processes."""
import os, sys, time, pickle, numpy as np, warnings
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v] = "1"
warnings.filterwarnings("ignore")
from paths import DATA, WORK, MODELS, RESULTS, THIRD_PARTY, CODE
import core
from concurrent.futures import ProcessPoolExecutor
OUT = WORK + "/tasks"; os.makedirs(OUT, exist_ok=True)
jobs = [("shard%d" % s, 310000 + s, 24000) for s in (1, 2, 3, 4)] + [("holdout", 320001, 8000)]
if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as ex:
        for name, seed, m in jobs:
            if os.path.exists(f"{OUT}/{name}.npz"): continue
            args = [(seed * 1000 + j, 500, {}) for j in range(m // 500)]
            parts = list(ex.map(core.make_task_batch, args))
            F = np.vstack([q[0] for q in parts]); E = np.vstack([q[1] for q in parts]); H = np.concatenate([q[2] for q in parts]); M = [x for q in parts for x in q[3]]
            np.savez(f"{OUT}/{name}.npz", F=F, E=E, H=H); pickle.dump(M, open(f"{OUT}/{name}_meta.pkl", "wb"))
            print(name, F.shape, "%.0fs" % (time.time() - t0), flush=True)
