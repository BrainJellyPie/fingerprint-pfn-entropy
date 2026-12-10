"""Regenerate the test samples (same seeds as eval_samples.py) for the robustness analyses.
i.i.d. test sets: NSB with a large K, feature redraws (thinning and permutations), singleton perturbations.
Test streams (contiguous windows): order features recomputed after shuffling each window."""
import os, sys, pickle, warnings, numpy as np
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
warnings.filterwarnings("ignore")
import pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import DATA, WORK, MODELS, RESULTS, THIRD_PARTY, CODE
import core, evalsets as ED, eval_samples as ER
from concurrent.futures import ProcessPoolExecutor
ENT = core.base
NS = [100, 300, 1000, 3000, 10000, 30000]; REPS = 20; R_REDRAW = 5

def counts_of(tok):
    _, t2 = np.unique(np.asarray(tok), return_inverse=True); return t2, np.bincount(t2)

def feat_redraw(t2, c, F0, rng):
    F1, _ = ENT.features(c, rng)
    return np.r_[F1, F0[49:51], core.order_tokens(t2, rng)]

def full_from_counts(c, rng):
    """features and bank from a count vector only (order is irrelevant for i.i.d. mode)."""
    tok = np.repeat(np.arange(len(c)), c); rng.shuffle(tok)
    F, E = core.features(tok, rng); return F, E

def iid_job(args):
    name, seed = args
    p = ED.iid_sets("test")[name]; H = core.true_H(p); cdf = np.cumsum(p); cdf[-1] = 1.0
    rng = np.random.default_rng(seed); out = []
    for n in NS:
        for r in range(REPS):
            tok = core._draw(cdf, rng, n)
            F, E, bf, nsbo = ER.row(tok, H, len(p), rng)          # consumes rng exactly as the evaluation
            t2, c = counts_of(tok); v, m = core.fingerprint(c[c > 0])
            rng2 = np.random.default_rng([seed, n, r, 7])
            red = [feat_redraw(t2, c, F, rng2) for _ in range(R_REDRAW)]
            nsb_big = ENT.h_nsb(v, m, n, 1e7)
            # perturbation 1: add 1% new categories seen once (spurious singletons)
            k_add = max(1, int(round(0.01 * n))); c_add = np.r_[c, np.ones(k_add, int)]
            Fa, Ea = full_from_counts(c_add, rng2)
            # perturbation 2: remove all singletons (as denoising pipelines do)
            c_del = c[c > 1]
            Fd, Ed = full_from_counts(c_del, rng2) if c_del.sum() >= 2 and len(c_del) >= 2 else (None, None)
            out.append(dict(data=name, n=n, rep=r, H=H, F=F, red=np.array(red), nsb_big=nsb_big, Fa=Fa, Ea=Ea, Fd=Fd, Ed=Ed, n_del=int(c_del.sum())))
    return out

def win_job(args):
    name, seed = args
    tok_all = ED.stream_sets("test")[name]; c = np.bincount(tok_all); c = c[c > 0]; N = c.sum(); H = core.true_H(c / N) + (len(c) - 1) / (2 * N)
    rng = np.random.default_rng(seed); out = []
    for n in NS:
        for r in range(REPS):
            s0 = int(rng.integers(0, N - n)); s = tok_all[s0: s0 + n]
            F, E, bf, nsbo = ER.row(s, H, len(c), rng)
            rng2 = np.random.default_rng([seed, n, r, 11])
            t2, cc = counts_of(rng2.permutation(s))
            Fs = feat_redraw(t2, cc, F, rng2)
            out.append(dict(data=name, n=n, rep=r, H=H, F=F, Fs=Fs))
    return out

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "iid":
        names = list(ED.iid_sets("test").keys()); jobs = [(nm, 42000 + i) for i, nm in enumerate(names)]; fn = iid_job
    else:
        names = list(ED.stream_sets("test").keys()); jobs = [(nm, 44000 + i) for i, nm in enumerate(names)]; fn = win_job
    with ProcessPoolExecutor(max_workers=2) as ex: res = list(ex.map(fn, jobs))
    pickle.dump([x for r in res for x in r], open(f"{WORK}/robustness_regen_{what}.pkl", "wb")); print(what, "done", sum(len(r) for r in res))
