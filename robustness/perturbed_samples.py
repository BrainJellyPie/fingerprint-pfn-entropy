"""Changes of the test samples, which are drawn with the seeds of code/eval_samples.py.
iid:     NSB with a large K, five further random thinnings and permutations, and samples with added or without singletons.
windows: order features of the contiguous windows after their tokens are shuffled.
Usage: python perturbed_samples.py iid|windows"""

import os, sys, pickle, warnings, numpy as np

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK
import core, evalsets, eval_samples
from concurrent.futures import ProcessPoolExecutor

base = core.base
NS = [100, 300, 1000, 3000, 10000, 30000]
REPS = 20
REDRAWS = 5


def counts_of(tok):
    _, t2 = np.unique(np.asarray(tok), return_inverse=True)
    return t2, np.bincount(t2)


def random_features_again(t2, c, F0, rng):
    F1, _ = base.features(c, rng)
    return np.r_[F1, F0[49:51], core.order_features(t2, rng)]


def features_of_counts(c, rng):
    """Inputs of the model for a vector of counts, whose order carries no information."""
    tok = np.repeat(np.arange(len(c)), c)
    rng.shuffle(tok)
    F, E = core.features(tok, rng)
    return F, E


def iid_samples(args):
    name, seed = args
    p = evalsets.iid_sets("test")[name]
    H = core.true_H(p)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    rng = np.random.default_rng(seed)
    out = []
    for n in NS:
        for r in range(REPS):
            tok = core._draw(cdf, rng, n)
            F, E, segments, nsb_true_k = eval_samples.evaluate_sample(
                tok, H, len(p), rng
            )  # same use of the random generator as in eval_samples.py
            t2, c = counts_of(tok)
            v, m = core.fingerprint(c[c > 0])
            rng2 = np.random.default_rng([seed, n, r, 7])
            red = [random_features_again(t2, c, F, rng2) for _ in range(REDRAWS)]
            nsb_big = base.h_nsb(v, m, n, 1e7)
            # 1% further categories seen once
            k_add = max(1, int(round(0.01 * n)))
            c_add = np.r_[c, np.ones(k_add, int)]
            Fa, Ea = features_of_counts(c_add, rng2)
            # all categories seen once removed, as in the output of denoising software
            c_del = c[c > 1]
            Fd, Ed = features_of_counts(c_del, rng2) if c_del.sum() >= 2 and len(c_del) >= 2 else (None, None)
            out.append(
                dict(
                    data=name,
                    n=n,
                    rep=r,
                    H=H,
                    F=F,
                    redrawn=np.array(red),
                    nsb_large_k=nsb_big,
                    Fa=Fa,
                    Ea=Ea,
                    Fd=Fd,
                    Ed=Ed,
                    n_without_singletons=int(c_del.sum()),
                )
            )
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
        for r in range(REPS):
            s0 = int(rng.integers(0, N - n))
            s = tok_all[s0 : s0 + n]
            F, E, segments, nsb_true_k = eval_samples.evaluate_sample(s, H, len(c), rng)
            rng2 = np.random.default_rng([seed, n, r, 11])
            t2, cc = counts_of(rng2.permutation(s))
            Fs = random_features_again(t2, cc, F, rng2)
            out.append(dict(data=name, n=n, rep=r, H=H, F=F, Fs=Fs))
    return out


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "iid":
        names = list(evalsets.iid_sets("test").keys())
        batches = [(nm, 42000 + i) for i, nm in enumerate(names)]
        fn = iid_samples
    else:
        names = list(evalsets.stream_sets("test").keys())
        batches = [(nm, 44000 + i) for i, nm in enumerate(names)]
        fn = window_samples
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(fn, batches))
    pickle.dump([x for r in res for x in r], open(f"{WORK}/robustness_perturbed_{kind}.pkl", "wb"))
    print(sum(len(r) for r in res), "samples")
