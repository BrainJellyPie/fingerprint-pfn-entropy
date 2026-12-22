"""NSB with a fixed large K, without knowledge of the true K, on the test i.i.d. samples, the test windows and the confirmation set.
The samples are drawn with the seeds of the evaluation scripts, and the features are computed as well, so that the random generator gives the same samples.
"""

import os, sys, pickle, warnings, numpy as np

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK
import core, evalsets, eval_samples, eval_confirmation
from concurrent.futures import ProcessPoolExecutor

base = core.base
NS = [100, 300, 1000, 3000, 10000, 30000]
KS = [1e5, 1e6, 1e7, 1e8, 1e9]


def nsbs(tok):
    _, t2 = np.unique(np.asarray(tok), return_inverse=True)
    c = np.bincount(t2)
    v, m = core.fingerprint(c[c > 0])
    n = len(t2)
    return [base.h_nsb(v, m, n, K) for K in KS]


def iid_samples(args):
    name, seed = args
    p = evalsets.iid_sets("test")[name]
    H = core.true_H(p)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    rng = np.random.default_rng(seed)
    out = []
    for n in NS:
        for r in range(20):
            tok = core._draw(cdf, rng, n)
            eval_samples.evaluate_sample(tok, H, len(p), rng)
            out.append(dict(set="test_iid", data=name, n=n, rep=r, H=H, nsb=nsbs(tok)))
    return out


def window_samples(args):
    name, seed = args
    tok_all = evalsets.stream_sets("test")[name]
    c = np.bincount(tok_all)
    c = c[c > 0]
    N = c.sum()
    H = core.true_H(c / N) + (len(c) - 1) / (2 * N)
    rng = np.random.default_rng(seed)
    out = []
    for n in NS:
        for r in range(20):
            s0 = int(rng.integers(0, N - n))
            s = tok_all[s0 : s0 + n]
            eval_samples.evaluate_sample(s, H, len(c), rng)
            out.append(dict(set="windows", data=name, n=n, rep=r, H=H, nsb=nsbs(s)))
    return out


def confirmation_samples(args):
    name, seed = args
    p, A = eval_confirmation.confirmation_sets()[name]
    rng = np.random.default_rng(seed)
    H = core.true_H(p)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    out = []
    for n in NS:
        for r in range(20):
            tok = core._draw(cdf, rng, n)
            _, t2 = np.unique(tok, return_inverse=True)
            core.features(t2, rng)
            out.append(dict(set="conf", data=name, n=n, rep=r, H=H, nsb=nsbs(tok)))
    return out


if __name__ == "__main__":
    batches = (
        [(iid_samples, (nm, 42000 + i)) for i, nm in enumerate(evalsets.iid_sets("test").keys())]
        + [(window_samples, (nm, 44000 + i)) for i, nm in enumerate(evalsets.stream_sets("test").keys())]
        + [(confirmation_samples, (nm, 45000 + i)) for i, nm in enumerate(eval_confirmation.confirmation_sets().keys())]
    )
    out = []
    with ProcessPoolExecutor() as ex:
        futures = [ex.submit(f, a) for f, a in batches]
        for fu in futures:
            out += fu.result()
    pickle.dump(dict(KS=KS, rows=out), open(f"{WORK}/robustness_nsb_fixed_k.pkl", "wb"))
    print(len(out), "samples")
