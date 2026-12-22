"""Inputs of Fingerprint-PFN, classical estimates, task prior and simulated streams.
- PYM: translation of the MATLAB code of its authors (computeH_PYM.m of pillowlab/PYMentropy) with the default prior q(gamma) = exp(-10 / (1 - gamma)).
- JVHW: Python code of its authors (est_entro.py of EEthinker/JVHW_Entropy_Estimators).
- Task prior: families of distributions, and streams with topic blocks, small local vocabularies, copying of recent tokens and nested spans.
- Order features: statistics of the given order compared with R random permutations (difference and z-score).
"""

import os
import importlib.util
import numpy as np
import scipy.io as sio
import base
from scipy.special import digamma, gammaln
from scipy.optimize import minimize
from paths import THIRD_PARTY


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


JV = _load("jvhw_est_entro", THIRD_PARTY + "/JVHW_Entropy_Estimators/Python/est_entro.py")
JV.poly_entro = sio.loadmat(THIRD_PARTY + "/JVHW_Entropy_Estimators/Python/poly_coeff_entro.mat")["poly_entro"]
fingerprint, true_H = base.fingerprint, base.true_H


# ------------------------------------------------------------------ JVHW
def h_jvhw_tokens(tok):
    return float(JV.est_entro_JVHW(np.asarray(tok))[0] * np.log(2))


def h_jvhw_counts(counts):
    c = counts[counts > 0]
    return h_jvhw_tokens(np.repeat(np.arange(len(c)), c.astype(np.int64)))


# ------------------------------------------------------------------ PYM (after computeH_PYM.m)
EPS = np.finfo(float).eps


def _gammalndiff(x, dx):
    x = np.asarray(x, float)
    out = np.empty_like(x)
    s = x < 1e10
    out[s] = gammaln(x[s] + dx) - gammaln(x[s])
    out[~s] = digamma(x[~s] + dx / 2.0) * dx
    return out


def _pym_logli(a, d, icts, mm, N, K):
    a = np.atleast_1d(np.asarray(a, float))
    d = np.atleast_1d(np.asarray(d, float))
    out = -_gammalndiff(a + 1.0, N - 1)
    if K > 1:
        pos = d > 0
        s1 = np.empty_like(a)
        s1[~pos] = (K - 1) * np.log(a[~pos])
        x = a[pos] / d[pos]
        s1[pos] = (K - 1) * np.log(d[pos]) + _gammalndiff(x + 1.0, K - 1)
        out = out + s1
    out = out + (mm[None, :] * (gammaln(icts[None, :] - d[:, None]) - gammaln(1 - d[:, None]))).sum(1)
    return out


def _pym_logprior(a, d, tau=0.1):  # default prior of pymPriorFactory.m, exp(-1 / (1 - gamma) / tau)
    eta = digamma(a + 1) - digamma(1 - d)
    gam = (digamma(1) - digamma(1 - d)) / eta
    return -1.0 / (1 - gam) / tau


def _pym_condmean(a, d, icts, mm, N, K):  # posterior mean of the entropy given alpha and d
    a = np.atleast_1d(a)
    d = np.atleast_1d(d)
    aK = a + K * d
    Hpi = digamma(1 + aK) - digamma(1 - d)
    om = (N - K * d) / (a + N)
    ps = aK / (a + N)
    Hpstar = digamma(a + N + 1) - aK / (a + N) * digamma(aK + 1) - (N - K * d) / (a + N) * digamma(N - K * d + 1)
    Hp = digamma(N - K * d + 1) - (
        mm[None, :] * (icts[None, :] - d[:, None]) / (N - K * d)[:, None] * digamma(1 + icts[None, :] - d[:, None])
    ).sum(1)
    return om * Hp + ps * Hpi + Hpstar


def _nlp(a, d, icts, mm, N, K):
    if a <= 0 or d < 0 or d >= 1:
        return np.inf
    v = -_pym_logli(a, d, icts, mm, N, K)[0] - _pym_logprior(a, d)
    return v if np.isfinite(v) else np.inf


def _cheb(Na=250):
    tt = np.pi * np.arange(1, Na + 1) / (Na + 1)
    jj = np.arange(1, Na + 1)
    ax = 1.0 / np.tan(tt / 2) ** 2
    z0 = (1 - np.cos(np.pi * jj)) / jj
    aw = np.array([(np.sin(i * tt) * z0).sum() for i in range(1, Na + 1)])
    aw = (2 * np.sin(tt) / (1 - np.cos(tt)) ** 2) * aw * (2.0 / (Na + 1))
    return ax, aw


_CHEB = _cheb()
_GL25 = np.polynomial.legendre.leggauss(25)


def _gl(lo, hi):
    y, w = _GL25
    return (lo * (1 - y) + hi * (1 + y)) / 2, w * (hi - lo) / 2


def h_pym(vals, mult):
    """Posterior mean of the entropy in nats and the values of alpha and d at the posterior mode; infinite when no category repeats."""
    icts = vals.astype(float)
    mm = mult.astype(float)
    N = float((icts * mm).sum())
    K = float(mm.sum())
    if not np.any(icts > 1):
        return np.inf, np.nan, np.nan
    if K == 1:
        return np.nan, np.nan, np.nan
    f = lambda u: _nlp(np.exp(u[0]), u[1], icts, mm, N, K)
    best = None
    for u0 in ([0.0, 0.01], [np.log(max(K, 2.0)), 0.3], [np.log(max(K, 2.0)) + 3, 0.05]):
        r = minimize(f, u0, method="L-BFGS-B", bounds=[(-25, 30), (0.0, 1 - 1e-9)])
        if best is None or r.fun < best.fun:
            best = r
    a, d = float(np.exp(best.x[0])), float(best.x[1])
    g = lambda x: _nlp(x[0], x[1], icts, mm, N, K)
    ha, hd = 1e-4 * max(a, 1e-6), 1e-5 * max(min(d, 1 - d), 1e-4)
    H = np.full((2, 2), np.nan)
    try:
        f0 = g([a, d])
        H[0, 0] = (g([a + ha, d]) - 2 * f0 + g([max(a - ha, 1e-300), d])) / ha**2
        H[1, 1] = (
            (g([a, d + hd]) - 2 * f0 + g([a, max(d - hd, 0)])) / hd**2
            if d - hd >= 0
            else (g([a, d + 2 * hd]) - 2 * g([a, d + hd]) + f0) / hd**2
        )
        H[0, 1] = H[1, 0] = (g([a + ha, d + hd]) - g([a + ha, d]) - g([a, d + hd]) + f0) / (ha * hd)
        ok = np.all(np.isfinite(H)) and H[0, 0] > 0 and np.linalg.det(H) > 0
    except Exception:
        ok = False
    if ok:
        iH = np.linalg.inv(H)
        sa, sd = 6 * np.sqrt(abs(iH[0, 0])), 6 * np.sqrt(abs(iH[1, 1]))
        ax, aw = _gl(max(a - sa, EPS), a + sa)
        dx, dw = _gl(max(d - sd, EPS), min(1 - EPS, max(d + sd, EPS)))
    else:
        ax, aw = _CHEB
        dx, dw = _gl(EPS, 1 - EPS)
    AA, DD = np.meshgrid(ax, dx)
    AA = AA.ravel()
    DD = DD.ravel()
    W = np.outer(dw, aw).ravel()
    ll = _pym_logli(AA, DD, icts, mm, N, K) + _pym_logprior(AA, DD)
    good = np.isfinite(ll) & (W > 0)
    if not good.any():
        return np.nan, a, d
    lw = ll[good] + np.log(W[good])
    w = np.exp(lw - lw.max())
    mc = _pym_condmean(AA[good], DD[good], icts, mm, N, K)
    return float((w * mc).sum() / w.sum()), a, d


# ------------------------------------------------------------------ classical estimates
ESTIMATORS = base.BASE + ["PYM", "JVHW", "Unseen"]


def classical_estimates(counts):
    c = counts[counts > 0]
    n = int(c.sum())
    v, m = fingerprint(c)
    E = list(base.estimators(v, m, n))
    hp, pa, pdd = h_pym(v, m)
    if not np.isfinite(hp):
        hp = np.log(n)  # no category repeats: PYM is infinite, and log n, the largest plug-in value, is used
    uu = base.h_unseen(v, m, n)
    E += [hp, h_jvhw_counts(c), uu if np.isfinite(uu) else np.nan]
    return np.array(E), (pa, pdd)


# ------------------------------------------------------------------ order features, compared with random permutations
def _seg_stats(tok, K, m, order):
    n = len(tok)
    L = n // m
    t = tok[order[: L * m]]
    seg = np.repeat(np.arange(m), L)
    C = np.bincount(seg * K + t, minlength=m * K).reshape(m, K).astype(float)
    P = C / L
    with_ = np.where(C > 0, P * np.log(np.where(P > 0, P, 1)), 0.0)
    return -with_.sum(1).mean(), np.log((C > 0).sum(1)).mean()


def _overlap(tok, order):
    n = len(tok)
    a = set(tok[order[: n // 2]].tolist())
    b = set(tok[order[n // 2 :]].tolist())
    return len(a & b) / max(len(a), 1)


ORDER_NAMES = [f"{s}_{k}{m}" for m in (2, 4, 8, 16) for k in ("H", "K") for s in ("d", "z")] + [
    "d_ovl",
    "z_ovl",
    "d_rep",
    "z_rep",
    "zmax",
    "zmean",
]


def order_features(tok, rng, R=6):
    tok = np.asarray(tok)
    n = len(tok)
    K = int(tok.max()) + 1
    idx = np.arange(n)
    perms = [rng.permutation(n) for _ in range(R)]
    out = []
    zs = []
    for m in (2, 4, 8, 16):
        if n // m < 2:
            out += [0.0] * 4
            continue
        hc, kc = _seg_stats(tok, K, m, idx)
        st = np.array([_seg_stats(tok, K, m, p) for p in perms])
        for j, c in enumerate((hc, kc)):
            mu, sd = st[:, j].mean(), st[:, j].std(ddof=1) + 1e-9
            d = mu - c
            z = d / sd
            out += [d, float(np.clip(z, -50, 50))]
            zs.append(z)
    oc = _overlap(tok, idx)
    orr = np.array([_overlap(tok, p) for p in perms])
    d = oc - orr.mean()
    z = d / (orr.std(ddof=1) + 1e-9)
    out += [d, float(np.clip(z, -50, 50))]
    zs.append(z)
    rc = (tok[1:] == tok[:-1]).mean()
    rr = np.array([(tok[p][1:] == tok[p][:-1]).mean() for p in perms])
    d = rc - rr.mean()
    z = d / (rr.std(ddof=1) + 1e-9)
    out += [d, float(np.clip(z, -50, 50))]
    zs.append(z)
    zs = np.clip(np.array(zs), -50, 50)
    out += [float(np.abs(zs).max()), float(zs.mean())]
    return np.array(out)


# ------------------------------------------------------------------ features
def features(tok, rng):
    """Inputs F of the model and classical estimates E of a sequence of tokens. The order of the tokens affects the order features only."""
    tok = np.asarray(tok)
    _, tok = np.unique(tok, return_inverse=True)
    counts = np.bincount(tok)
    F1, _ = base.features(counts, rng)  # fingerprint and thinning features (49 values)
    E, (pa, pdd) = classical_estimates(counts)
    F = np.r_[F1, np.log(pa) if np.isfinite(pa) else 0.0, pdd if np.isfinite(pdd) else 0.0, order_features(tok, rng)]
    return F, E


def compare_with_stored(F, stored, name, rtol=1e-6, atol=1e-8):
    """Report samples that differ from the stored ones although they are drawn with the same seeds, for example after a change of the library versions."""
    same = np.isclose(F, stored, rtol=rtol, atol=atol, equal_nan=True).reshape(len(F), -1).all(1)
    if not same.all():
        print(f"{name}: {(~same).sum()} of {len(same)} samples differ from the stored samples")


N_COUNT_FEATURES = 49
N_PYM_FEATURES = 2
N_ORDER_FEATURES = len(ORDER_NAMES)

# ------------------------------------------------------------------ task prior
FAMILIES = base.BASE_FAMILIES[:-1] + ["py", "cutoff", "mix"]
FAMILY_WEIGHTS = np.array([0.13, 0.15, 0.08, 0.12, 0.06, 0.07, 0.08, 0.11, 0.08, 0.12])
FAMILY_WEIGHTS = FAMILY_WEIGHTS / FAMILY_WEIGHTS.sum()


def sample_base(rng, fam=None, S=None, exclude=()):
    fams = [f for f in FAMILIES if f not in exclude]
    pr = np.array([FAMILY_WEIGHTS[FAMILIES.index(f)] for f in fams])
    pr /= pr.sum()
    fam = fam or fams[rng.choice(len(fams), p=pr)]
    if S is None:
        S = (
            int(np.exp(rng.uniform(np.log(5), np.log(2e5))))
            if rng.random() < 0.88
            else int(np.exp(rng.uniform(np.log(2e5), np.log(2e6))))
        )
    i = np.arange(1, S + 1, dtype=float)
    comps = [fam]
    if fam == "py":
        d = rng.uniform(0, 0.9)
        a = np.exp(rng.uniform(np.log(0.5), np.log(2000)))
        V = rng.beta(1 - d, a + d * np.arange(1, S + 1))
        logrest = np.r_[0.0, np.cumsum(np.log1p(-np.minimum(V[:-1], 1 - 1e-16)))]
        p = np.exp(np.log(np.maximum(V, 1e-300)) + logrest) + 1e-300
    elif fam == "cutoff":
        s = rng.uniform(0.3, 2.0)
        xc = np.exp(rng.uniform(np.log(3), np.log(max(S, 4))))
        p = i ** (-s) * np.exp(-i / xc) + 1e-300
    elif fam == "mix":
        sub = [f for f in fams if f != "mix"]
        f1, f2 = [sub[k] for k in rng.choice(len(sub), 2)]
        p1, c1 = sample_base(rng, f1, max(2, S // 2), exclude)
        p2, c2 = sample_base(rng, f2, max(2, S - S // 2), exclude)
        w = rng.uniform(0.1, 0.9)
        p = np.r_[w * p1, (1 - w) * p2]
        comps = ["mix"] + c1 + c2
    else:
        p, _ = base.sample_p(rng, fam, S)
    p = p / p.sum()
    return p, comps


def _draw(cdf, rng, k):
    return np.minimum(np.searchsorted(cdf, rng.random(k)), len(cdf) - 1)


PROCESSES = ["iid", "topic", "sparse", "cache"]
PROCESS_WEIGHTS = np.array([0.46, 0.18, 0.2, 0.16])


def sample_stream(rng, mode=None, n=None, fam=None, exclude=()):
    p, comps = sample_base(rng, fam, exclude=exclude)
    S = len(p)
    n = n or int(np.exp(rng.uniform(np.log(30), np.log(3e4))))
    mode = mode or PROCESSES[rng.choice(4, p=PROCESS_WEIGHTS)]
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    if mode == "iid":
        tok = _draw(cdf, rng, n)
        q = p
    elif mode == "topic":
        T = int(np.exp(rng.uniform(np.log(2), np.log(30))))
        T = max(2, min(T, int(3e6 // S)))
        sg = rng.uniform(0.3, 2.5)
        G = p[None] * np.exp(sg * rng.standard_normal((T, S)))
        G /= G.sum(1, keepdims=True)
        w = rng.dirichlet(np.ones(T))
        q = w @ G
        cdfs = np.cumsum(G, 1)
        cdfs[:, -1] = 1.0
        Lb = int(np.exp(rng.uniform(np.log(10), np.log(max(min(3000, n / 2), 11)))))
        tok = np.empty(n, np.int64)
        t = 0
        while t < n:
            b = min(Lb, n - t)
            k = rng.choice(T, p=w)
            tok[t : t + b] = _draw(cdfs[k], rng, b)
            t += b
    elif (
        mode == "sparse"
    ):  # a global vocabulary and small vocabularies of topics, with copying of recent tokens in half of the streams
        T = int(np.exp(rng.uniform(np.log(2), np.log(400))))
        w0 = rng.uniform(0.15, 0.9)
        w = rng.dirichlet(np.full(T, rng.uniform(0.3, 3)))
        sup, lw = [], []
        for k in range(T):
            sk = int(np.exp(rng.uniform(np.log(3), np.log(max(4, min(2000, S))))))
            sk = min(sk, S)
            sup.append(rng.choice(S, sk, replace=False))
            z = np.arange(1, sk + 1) ** (-rng.uniform(0.4, 1.6))
            lw.append(z / z.sum())
        q = w0 * p.copy()
        for k in range(T):
            np.add.at(q, sup[k], (1 - w0) * w[k] * lw[k])
        Lb = int(np.exp(rng.uniform(np.log(10), np.log(max(min(3000, n / 2), 11)))))
        tok = np.empty(n, np.int64)
        t = 0
        while t < n:
            b = min(Lb, n - t)
            k = rng.choice(T, p=w)
            g = rng.random(b) < w0
            blk = np.empty(b, np.int64)
            blk[g] = _draw(cdf, rng, int(g.sum()))
            lc = np.cumsum(lw[k])
            lc[-1] = 1.0
            blk[~g] = sup[k][_draw(lc, rng, int((~g).sum()))]
            tok[t : t + b] = blk
            t += b
        if rng.random() < 0.5:
            lam = rng.uniform(0.1, 0.8)
            W = int(np.exp(rng.uniform(np.log(3), np.log(200))))
            cp = np.flatnonzero(rng.random(n) < lam)
            back = rng.integers(1, W + 1, n)
            tl = tok.tolist()
            for t in cp.tolist():
                if t > 0:
                    tl[t] = tl[t - min(t, int(back[t]))]
            tok = np.array(tl)
    else:
        d = _draw(cdf, rng, n)
        lam = rng.uniform(0.1, 0.9)
        W = int(np.exp(rng.uniform(np.log(3), np.log(500))))
        cp = np.flatnonzero(rng.random(n) < lam)
        back = rng.integers(1, W + 1, n)
        tl = d.tolist()
        for t in cp.tolist():
            if t > 0:
                tl[t] = tl[t - min(t, int(back[t]))]
        tok = np.array(tl)
        q = p
    return tok, true_H(q), dict(fam=comps[0], comps=comps, mode=mode, S=S, n=n, Seff=float(np.exp(true_H(q))))


def make_task_batch(args):
    seed, m, kw = args
    os.environ["OMP_NUM_THREADS"] = "1"
    rng = np.random.default_rng(seed)
    Fs, Es, Hs, Ms = [], [], [], []
    for _ in range(m):
        tok, H, M = sample_stream(rng, **kw)
        F, E = features(tok, rng)
        Fs.append(F)
        Es.append(E)
        Hs.append(H)
        Ms.append(M)
    return np.array(Fs), np.array(Es), np.array(Hs), Ms


def _zipf_vocab(rng, S, lo, hi):
    sk = min(S, int(np.exp(rng.uniform(np.log(lo), np.log(max(lo + 1, min(hi, S)))))))
    sup = rng.choice(S, sk, replace=False)
    z = np.arange(1, sk + 1) ** (-rng.uniform(0.4, 1.6))
    z /= z.sum()
    c = np.cumsum(z)
    c[-1] = 1.0
    return sup, z, c


def sample_multiscale(rng, n=None, fam=None, exclude=()):
    """Stream of nested spans of log-uniform lengths with a global vocabulary and vocabularies of topics and subtopics, with copying of recent tokens in half of the streams.
    The target is the entropy of the long-run distribution q of the tokens."""
    p, comps = sample_base(rng, fam, exclude=exclude)
    S = len(p)
    n = n or int(np.exp(rng.uniform(np.log(30), np.log(3e4))))
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    w0 = rng.uniform(0.1, 0.6)
    w1 = (1 - w0) * rng.uniform(0.3, 0.8)
    w2 = 1 - w0 - w1
    T1 = int(np.exp(rng.uniform(np.log(3), np.log(120))))
    T2 = int(np.exp(rng.uniform(np.log(2), np.log(12))))
    pi1 = rng.dirichlet(np.full(T1, rng.uniform(0.3, 2.0)))
    pi2 = rng.dirichlet(np.full(T2, rng.uniform(0.3, 2.0)), size=T1)
    V1 = [_zipf_vocab(rng, S, 10, 3000) for _ in range(T1)]
    V2 = [[_zipf_vocab(rng, S, 3, 300) for _ in range(T2)] for _ in range(T1)]
    q = w0 * p.copy()
    for k in range(T1):
        np.add.at(q, V1[k][0], w1 * pi1[k] * V1[k][1])
        for j in range(T2):
            np.add.at(q, V2[k][j][0], w2 * pi1[k] * pi2[k, j] * V2[k][j][1])
    tok = np.empty(n, np.int64)
    t = 0
    lo1 = max(10.0, n / 30.0)
    while t < n:
        L1 = int(np.exp(rng.uniform(np.log(lo1), np.log(2.0 * n))))
        k = rng.choice(T1, p=pi1)
        e1 = min(n, t + L1)
        while t < e1:
            L2 = int(np.exp(rng.uniform(np.log(3), np.log(max(4.0, L1 / 3.0)))))
            j = rng.choice(T2, p=pi2[k])
            b = min(L2, e1 - t)
            src = rng.choice(3, b, p=[w0, w1, w2])
            blk = np.empty(b, np.int64)
            m0, m1, m2 = src == 0, src == 1, src == 2
            blk[m0] = _draw(cdf, rng, int(m0.sum()))
            blk[m1] = V1[k][0][_draw(V1[k][2], rng, int(m1.sum()))]
            blk[m2] = V2[k][j][0][_draw(V2[k][j][2], rng, int(m2.sum()))]
            tok[t : t + b] = blk
            t += b
    if rng.random() < 0.5:
        lam = rng.uniform(0.05, 0.6)
        W = int(np.exp(rng.uniform(np.log(3), np.log(300))))
        cp = np.flatnonzero(rng.random(n) < lam)
        back = rng.integers(1, W + 1, n)
        tl = tok.tolist()
        for tt in cp.tolist():
            if tt > 0:
                tl[tt] = tl[tt - min(tt, int(back[tt]))]
        tok = np.array(tl)
    return tok, true_H(q), dict(fam=comps[0], comps=comps, mode="multiscale", S=S, n=n, Seff=float(np.exp(true_H(q))))


def make_multiscale_batch(args):
    seed, m, kw = args
    rng = np.random.default_rng(seed)
    Fs, Es, Hs, Ms = [], [], [], []
    for _ in range(m):
        tok, H, M = sample_multiscale(rng, **kw)
        F, E = features(tok, rng)
        Fs.append(F)
        Es.append(E)
        Hs.append(H)
        Ms.append(M)
    return np.array(Fs), np.array(Es), np.array(Hs), Ms
