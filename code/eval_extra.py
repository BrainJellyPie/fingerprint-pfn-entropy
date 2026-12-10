
"""Extra evaluation rows: (1) phase diagram on Zipf-Mandelbrot laws, (2) language bundle, (3) E. coli k-mer spectrum."""
import os, sys, time, numpy as np, pandas as pd, warnings
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v] = "1"
warnings.filterwarnings("ignore")
from paths import DATA, WORK, MODELS, RESULTS, THIRD_PARTY, CODE
import core, evalsets as ED
from scipy.optimize import brentq
from concurrent.futures import ProcessPoolExecutor
def zm(s, q, S=200000):
    p = (np.arange(1, S + 1) + q) ** (-s); return p / p.sum()
def solve_q(s, target_H, S=200000):
    f = lambda lq: core.true_H(zm(s, np.exp(lq), S)) - target_H
    lo, hi = np.log(1e-3), np.log(1e7)
    if f(lo) > 0 or f(hi) < 0: return None
    return float(np.exp(brentq(f, lo, hi, xtol=1e-4)))
def rowfeat(tok, H, K, rng, extra):
    tok = np.asarray(tok); _, t2 = np.unique(tok, return_inverse=True); F, E = core.features(t2, rng); c = np.bincount(t2); v, m = core.fingerprint(c)
    return F, E, core.base.h_nsb(v, m, len(t2), K), dict(extra, n=len(t2), H=H, K=K)
def phase_job(args):
    s, ratios, n, reps, seed = args; rng = np.random.default_rng(seed); out = []
    for r in ratios:
        Ht = np.log(n / r); q = solve_q(s, Ht)
        if q is None: continue
        p = zm(s, q); cdf = np.cumsum(p); cdf[-1] = 1.0; Htrue = core.true_H(p)
        for k in range(reps): out.append(rowfeat(core._draw(cdf, rng, n), Htrue, len(p), rng, dict(s=s, ratio=r, q=q)))
    return out
def lang_job(args):
    lang, ns, reps, seed = args; rng = np.random.default_rng(seed); c = ED._freq(lang); p = c / c.sum(); cdf = np.cumsum(p); cdf[-1] = 1.0; Ht = core.true_H(p); out = []
    for n in ns:
        for k in range(reps): out.append(rowfeat(core._draw(cdf, rng, n), Ht, len(p), rng, dict(data=lang)))
    return out
def kmer_job(args):
    k, ns, reps, seed = args; rng = np.random.default_rng(seed); c = np.bincount(ED._kmer_tokens(ED._genome(), k, "ACGT")).astype(float); c = c[c > 0]; p = c / c.sum()
    cdf = np.cumsum(p); cdf[-1] = 1.0; Ht = core.true_H(p); out = []
    for n in ns:
        for r in range(reps): out.append(rowfeat(core._draw(cdf, rng, n), Ht, len(p), rng, dict(k=k)))
    return out
def save(rows, name):
    np.savez(f"{WORK}/eval_{name}.npz", F=np.array([x[0] for x in rows]), E=np.array([x[1] for x in rows]), NSBO=np.array([x[2] for x in rows]))
    pd.DataFrame([x[3] for x in rows]).to_pickle(f"{WORK}/eval_{name}_meta.pkl")
if __name__ == "__main__":
    what = sys.argv[1].split(","); t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as ex:
        if "phase" in what:
            S_ = np.round(np.linspace(0.6, 2.2, 9), 2); ratios = np.logspace(-2, 2, 9)
            rows = [x for r in ex.map(phase_job, [(s, ratios, 1000, 25, 51000 + i) for i, s in enumerate(S_)]) for x in r]; save(rows, "phase"); print("phase", len(rows), "%.0fs" % (time.time() - t0), flush=True)
        if "lang" in what:
            langs = ["en","de","ko","fr","es","it","pt","ru","tr","ar","fi","nl","pl","sv","id","vi","he","el","hu","cs","ro","da","fa"]
            ns = [100, 200, 500, 1000, 2000, 5000, 10000, 20000]
            rows = [x for r in ex.map(lang_job, [(l, ns, 12, 52000 + i) for i, l in enumerate(langs)]) for x in r]; save(rows, "lang"); print("lang", len(rows), "%.0fs" % (time.time() - t0), flush=True)
        if "kmer" in what:
            rows = [x for r in ex.map(kmer_job, [(k, [1000, 10000], 15, 53000 + k) for k in range(3, 14)]) for x in r]; save(rows, "kmer"); print("kmer", len(rows), "%.0fs" % (time.time() - t0), flush=True)
