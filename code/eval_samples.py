"""Evaluation samples (features, estimator bank, NSB with the true K) for the development and test sets."""
import os, sys, time, pickle, numpy as np, pandas as pd, warnings
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v] = "1"
warnings.filterwarnings("ignore")
from paths import DATA, WORK, MODELS, RESULTS, THIRD_PARTY, CODE
import core, evalsets as ED
from concurrent.futures import ProcessPoolExecutor


def _seg_stats_simple(tok, m, order):
    """mean plug-in entropy and mean log number of categories over m equal segments of tok taken in the given order."""
    n = len(tok); L = n // m; hs, ks = [], []
    for j in range(m):
        s = tok[order[j * L:(j + 1) * L]]; c = np.bincount(s); c = c[c > 0]; p = c / c.sum()
        hs.append(-(p * np.log(p)).sum()); ks.append(np.log(len(c)))
    return np.mean(hs), np.mean(ks)


def simple_order_statistics(tok, rng):
    """segment statistics against one random permutation each, stored with every evaluation sample."""
    n = len(tok); idx = np.arange(n); f = []
    for m in (2, 4, 8, 16):
        if n // m < 2: f += [0.0, 0.0]; continue
        hc, kc = _seg_stats_simple(tok, m, idx); hr, kr = _seg_stats_simple(tok, m, rng.permutation(n)); f += [hr - hc, kr - kc]
    a, b = set(tok[: n // 2].tolist()), set(tok[n // 2:].tolist()); perm = rng.permutation(n); ar, br = set(tok[perm[: n // 2]].tolist()), set(tok[perm[n // 2:]].tolist())
    f += [len(a & b) / max(len(a), 1) - len(ar & br) / max(len(ar), 1)]
    c = np.bincount(tok).astype(float); simp = (c * (c - 1)).sum() / max(n * (n - 1), 1)
    f += [(tok[1:] == tok[:-1]).mean() - simp]
    return np.array(f)
NS = [100, 300, 1000, 3000, 10000, 30000]; REPS = int(os.environ.get("EVAL_REPS", "20"))
def row(tok, H, K, rng):
    tok = np.asarray(tok); _, t2 = np.unique(tok, return_inverse=True)
    F, E = core.features(t2, rng); c = np.bincount(t2); v, m = core.fingerprint(c); n = len(t2)
    bf = simple_order_statistics(t2, rng)
    return F, E, bf, core.base.h_nsb(v, m, n, K)
def job(args):
    kind, which, name, seed = args
    rng = np.random.default_rng(seed); out = []
    if kind == "iid":
        p = ED.iid_sets(which)[name]; H = core.true_H(p); cdf = np.cumsum(p); cdf[-1] = 1.0
        for n in NS:
            for r in range(REPS):
                F, E, bf, nsbo = row(core._draw(cdf, rng, n), H, len(p), rng); out.append((F, E, bf, nsbo, dict(data=name, mode="iid sample", n=n, rep=r, H=H, K=len(p))))
    else:
        tok = ED.stream_sets(which)[name]; c = np.bincount(tok); c = c[c > 0]; N = c.sum(); H = core.true_H(c / N) + (len(c) - 1) / (2 * N)
        for md in ("contiguous window", "random tokens"):
            for n in NS:
                for r in range(REPS):
                    s = tok[(s0 := int(rng.integers(0, N - n))): s0 + n] if md == "contiguous window" else tok[rng.integers(0, N, n)]
                    F, E, bf, nsbo = row(s, H, len(c), rng); out.append((F, E, bf, nsbo, dict(data=name, mode=md, n=n, rep=r, H=H, K=len(c))))
    return out
if __name__ == "__main__":
    sets = sys.argv[1].split(","); t0 = time.time()
    for st in sets:
        kind, which = st.split("_")[1], st.split("_")[0]
        names = list((ED.iid_sets if kind == "iid" else ED.stream_sets)(which).keys())
        base = {"dev_iid": 41000, "test_iid": 42000, "dev_stream": 43000, "test_stream": 44000}[st]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("EVAL_WORKERS", "2"))) as ex:
            res = list(ex.map(job, [(kind, which, nm, base + i) for i, nm in enumerate(names)]))
        rows = [x for r in res for x in r]
        np.savez(f"{WORK}/eval_{st}.npz", F=np.array([x[0] for x in rows]), E=np.array([x[1] for x in rows]), BF=np.array([x[2] for x in rows]), NSBO=np.array([x[3] for x in rows]))
        pd.DataFrame([x[4] for x in rows]).to_pickle(f"{WORK}/eval_{st}_meta.pkl"); print(st, len(rows), "rows %.0fs" % (time.time() - t0), flush=True)
