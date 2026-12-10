"""Large-n behaviour on the test distributions: full features at n = 1e5 and 1e6 (3 samples each), and Unseen alone at n = 1e5 and 3e5 (20 samples each)."""
import os, sys, pickle, warnings, time, numpy as np
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
warnings.filterwarnings("ignore")
import pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import DATA, WORK, MODELS, RESULTS, THIRD_PARTY, CODE
import core, evalsets as ED
from concurrent.futures import ProcessPoolExecutor
ENT = core.base
def job(args):
    name, seed = args
    p = ED.iid_sets("test")[name]; H = core.true_H(p); cdf = np.cumsum(p); cdf[-1] = 1.0; rng = np.random.default_rng(seed); out = []
    for n in (100000, 1000000):
        for r in range(3):
            tok = core._draw(cdf, rng, n); _, t2 = np.unique(tok, return_inverse=True); c = np.bincount(t2); v, m = core.fingerprint(c)
            t0 = time.time(); F, E = core.features(t2, rng)
            out.append(dict(kind="full", data=name, n=n, rep=r, H=H, F=F, E=E, nsbK=ENT.h_nsb(v, m, n, len(p)), sec=time.time() - t0))
    for n in (100000, 300000):
        for r in range(20):
            tok = core._draw(cdf, rng, n); _, t2 = np.unique(tok, return_inverse=True); c = np.bincount(t2); v, m = core.fingerprint(c)
            out.append(dict(kind="unseen", data=name, n=n, rep=r, H=H, unseen=ENT.h_unseen(v, m, n)))
    return out
if __name__ == "__main__":
    names = list(ED.iid_sets("test").keys())
    with ProcessPoolExecutor(max_workers=2) as ex: res = list(ex.map(job, [(nm, 61000 + i) for i, nm in enumerate(names)]))
    pickle.dump([x for r in res for x in r], open(f"{WORK}/robustness_largen.pkl", "wb")); print("done", sum(len(r) for r in res))
