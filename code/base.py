"""Classical entropy estimators, fingerprint and thinning features, and the families of distributions of the task prior."""

import numpy as np
from scipy.special import digamma, polygamma, gammaln
from scipy.optimize import linprog
from scipy.stats import poisson


# ---------- fingerprint and classical entropy estimators (nats) ----------
def fingerprint(counts):
    c = counts[counts > 0]
    vals, mult = np.unique(c, return_counts=True)
    return vals.astype(np.int64), mult.astype(np.float64)


def h_ml(vals, mult, n):
    p = vals / n
    return float(-(mult * p * np.log(p)).sum())


def h_mm(vals, mult, n):
    return h_ml(vals, mult, n) + (mult.sum() - 1) / (2 * n)


def h_jack(vals, mult, n):
    H = h_ml(vals, mult, n)
    v = vals.astype(float)
    S = (mult * v * np.log(v)).sum()
    cm1 = v - 1
    term = np.where(cm1 > 0, cm1 * np.log(np.maximum(cm1, 1)), 0.0)
    Sp = S - v * np.log(v) + term
    Hm = np.log(n - 1) - Sp / (n - 1)
    return float(n * H - (n - 1) * (mult * v * Hm).sum() / n)


def h_cs(vals, mult, n):
    f1 = mult[vals == 1].sum()
    if f1 >= n:
        f1 = n - 1
    C = 1 - f1 / n
    p = C * vals / n
    w = 1 - (1 - p) ** n
    return float(-(mult * p * np.log(p) / w).sum())


def h_grass(vals, mult, n):
    v = vals.astype(float)
    G = digamma(v) + 0.5 * np.where(vals % 2 == 0, 1.0, -1.0) * (digamma((v + 1) / 2) - digamma(v / 2))
    return float(np.log(n) - (mult * v * G).sum() / n)


def h_js(vals, mult, n, K=None):
    Kobs = mult.sum()
    K = Kobs if K is None else max(K, Kobs)
    p = vals / n
    t = 1.0 / K
    num = 1 - (mult * p**2).sum()
    den = (n - 1) * ((mult * (t - p) ** 2).sum() + (K - Kobs) * t**2)
    lam = 1.0 if den <= 0 else min(1.0, max(0.0, num / den))
    ps = lam * t + (1 - lam) * p
    H = -(mult * ps * np.log(ps)).sum()
    if K > Kobs and lam > 0:
        p0 = lam * t
        H += -(K - Kobs) * p0 * np.log(p0)
    return float(H)


def h_zhang(vals, mult, n):
    # Zhang (2012): H = sum_i p_i sum_{v=1}^{n-c_i} (1/v) prod_{j=1}^{v} (1 - (c_i-1)/(n-j))
    j = np.arange(1, n, dtype=float)
    inv_v = 1.0 / j
    out = np.zeros(len(vals))
    step = max(1, int(4e6 // max(n, 1)))
    for a in range(0, len(vals), step):
        c = vals[a : a + step].astype(float)[:, None]
        fac = np.clip(1.0 - (c - 1.0) / (n - j)[None, :], 0.0, 1.0)
        out[a : a + step] = (np.cumprod(fac, axis=1) * inv_v[None, :]).sum(1)
    return float((mult * vals / n * out).sum())


def h_cwj(vals, mult, n):
    f1 = mult[vals == 1].sum()
    f2 = mult[vals == 2].sum()
    m = vals <= n - 1
    v = vals[m].astype(float)
    part1 = (mult[m] * v / n * (digamma(n) - digamma(v))).sum()
    if f2 > 0:
        A = 2 * f2 / ((n - 1) * f1 + 2 * f2)
    elif f1 > 0:
        A = 2 / ((n - 1) * (f1 - 1) + 2)
    else:
        A = 1.0
    part2 = 0.0
    if f1 > 0 and A < 1:
        if -(n - 1) * np.log1p(-A) < 20:
            r = np.arange(1, n)
            part2 = f1 / n * (1 - A) ** (-(n - 1)) * (-np.log(A) - ((1 - A) ** r / r).sum())
        else:
            J = int(np.ceil(40 / A))
            jj = np.arange(1, J + 1)
            part2 = f1 / n * ((1 - A) ** jj / (jj + n - 1)).sum()
    return float(part1 + max(part2, 0.0))


_LB = np.linspace(np.log(1e-10), np.log(1e4), 500)


def h_nsb(vals, mult, n, K):
    Kobs = mult.sum()
    K = float(max(K, Kobs + 1e-9))
    b = np.exp(_LB)[:, None]
    v = vals.astype(float)[None, :]
    mu = mult[None, :]
    kb = K * b[:, 0]
    logL = gammaln(kb) - gammaln(n + kb) + (mu * (gammaln(v + b) - gammaln(b))).sum(1)
    dxi = K * polygamma(1, kb + 1) - polygamma(1, b[:, 0] + 1)
    EH = (
        digamma(n + kb + 1)
        - (mu * (v + b) / (n + kb)[:, None] * digamma(v + b + 1)).sum(1)
        - (K - Kobs) * b[:, 0] / (n + kb) * digamma(b[:, 0] + 1)
    )
    lw = logL + np.log(np.maximum(dxi, 1e-300)) + _LB
    w = np.exp(lw - lw.max())
    return float((w * EH).sum() / w.sum())


def chao1(vals, mult, n):
    f1 = mult[vals == 1].sum()
    f2 = mult[vals == 2].sum()
    Kobs = mult.sum()
    add = f1 * f1 / (2 * f2) if f2 > 0 else f1 * (f1 - 1) / 2
    return float(Kobs + (n - 1) / n * add)


def h_unseen(vals, mult, n):
    """Valiant & Valiant (2013) 'unseen' estimator, implemented from the published description."""
    k = float(n)
    fmax_all = int(vals.max())
    f = np.zeros(fmax_all)
    f[vals - 1] = mult
    gridFactor, alpha = 1.05, 0.5
    xLPmin = 1.0 / (k * max(10.0, k))
    min_i = int(vals.min())
    if min_i > 1:
        xLPmin = min_i / k
    x_emp, h_emp = [], []
    fLP = np.zeros(fmax_all)
    for i in vals:
        i = int(i)
        s = int(np.ceil(np.sqrt(i)))
        lo, hi = max(1, i - s), min(i + s, fmax_all)
        if f[lo - 1 : hi].sum() < np.sqrt(i):
            x_emp.append(i / k)
            h_emp.append(f[i - 1])
        else:
            fLP[i - 1] = f[i - 1]
    x_emp = np.array(x_emp)
    h_emp = np.array(h_emp)
    nz = np.nonzero(fLP)[0]
    if len(nz) == 0:
        return float(-(h_emp * x_emp * np.log(x_emp)).sum())
    fmax = nz.max() + 1
    LPmass = 1 - (x_emp * h_emp).sum()
    fLP = np.r_[fLP[:fmax], np.zeros(int(np.ceil(np.sqrt(fmax))))]
    szf = len(fLP)
    xLPmax = fmax / k
    xLP = xLPmin * gridFactor ** np.arange(0, int(np.ceil(np.log(xLPmax / xLPmin) / np.log(gridFactor))) + 1)
    szx = len(xLP)
    c = np.zeros(szx + 2 * szf)
    c[szx:] = np.repeat(1 / np.sqrt(fLP + 1), 2)
    P = poisson.pmf(np.arange(1, szf + 1)[:, None], k * xLP[None, :]) / xLP[None, :]
    A = np.zeros((2 * szf, szx + 2 * szf))
    b = np.zeros(2 * szf)
    A[0::2, :szx] = P
    A[1::2, :szx] = -P
    A[np.arange(0, 2 * szf, 2), szx + np.arange(0, 2 * szf, 2)] = -1
    A[np.arange(1, 2 * szf, 2), szx + np.arange(1, 2 * szf, 2)] = -1
    b[0::2] = fLP
    b[1::2] = -fLP
    Aeq = np.zeros((1, szx + 2 * szf))
    Aeq[0, :szx] = 1.0
    r1 = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[LPmass], bounds=(0, None), method="highs")
    if r1.status != 0:
        return np.nan
    c2 = np.zeros_like(c)
    c2[:szx] = 1 / xLP
    A2 = np.vstack([A, c[None, :]])
    b2 = np.r_[b, r1.fun + alpha]
    r2 = linprog(c2, A_ub=A2, b_ub=b2, A_eq=Aeq, b_eq=[LPmass], bounds=(0, None), method="highs")
    sol = (r2.x if r2.status == 0 else r1.x)[:szx] / xLP
    x = np.r_[x_emp, xLP]
    h = np.r_[h_emp, sol]
    m = h > 0
    return float(-(h[m] * x[m] * np.log(x[m])).sum())


BASE = [
    "Plug-in",
    "Miller-Madow",
    "Jackknife",
    "Chao-Shen",
    "Grassberger",
    "James-Stein",
    "Zhang",
    "Chao-Wang-Jost",
    "NSB (Chao1 K)",
]


def estimators(vals, mult, n):
    return np.array(
        [
            h_ml(vals, mult, n),
            h_mm(vals, mult, n),
            h_jack(vals, mult, n),
            h_cs(vals, mult, n),
            h_grass(vals, mult, n),
            h_js(vals, mult, n),
            h_zhang(vals, mult, n),
            h_cwj(vals, mult, n),
            h_nsb(vals, mult, n, chao1(vals, mult, n)),
        ]
    )


_BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 512), (513, 10**9)]


def features(counts, rng):
    counts = counts[counts > 0]
    n = int(counts.sum())
    vals, mult = fingerprint(counts)
    Kobs = mult.sum()
    E = estimators(vals, mult, n)
    f = np.zeros(8)
    for j in range(1, 9):
        f[j - 1] = mult[vals == j].sum()
    mass = np.array([(mult * vals)[(vals >= a) & (vals <= b)].sum() / n for a, b in _BINS])
    spp = np.array([mult[(vals >= a) & (vals <= b)].sum() / Kobs for a, b in _BINS])
    simpson = (mult * vals * (vals - 1)).sum() / max(n * (n - 1), 1)
    # learning curve by random thinning
    lc = []
    c = counts.copy()
    for _ in range(3):
        c = rng.binomial(c, 0.5)
        c2 = c[c > 0]
        if c2.sum() < 2:
            lc += [0.0, 0.0]
        else:
            v2, m2 = fingerprint(c2)
            lc += [h_ml(v2, m2, int(c2.sum())), np.log(m2.sum())]
    lc = np.array(lc)
    F = np.r_[
        np.log(n),
        np.log(Kobs),
        Kobs / n,
        f / n,
        f / Kobs,
        mass,
        spp,
        np.log(vals.max() / n),
        np.log(simpson + 1e-12),
        np.log(chao1(vals, mult, n)),
        1 - f[0] / n,
        E[0] - lc[0],
        lc[0] - lc[2],
        lc[2] - lc[4],
        np.log(Kobs) - lc[1],
        lc[1] - lc[3],
        lc[3] - lc[5],
    ]
    return F, E


# ---------- prior over discrete distributions ----------
BASE_FAMILIES = ["dirichlet", "zipf", "geom", "lognormal", "uniform", "twolevel", "pareto", "mix"]


def sample_p(rng, fam=None, S=None):
    fam = fam or BASE_FAMILIES[rng.choice(len(BASE_FAMILIES), p=[0.16, 0.2, 0.1, 0.14, 0.08, 0.08, 0.1, 0.14])]
    S = S or int(np.exp(rng.uniform(np.log(5), np.log(2e5))))
    i = np.arange(1, S + 1, dtype=float)
    if fam == "dirichlet":
        a = np.exp(rng.uniform(np.log(0.02), np.log(5)))
        p = rng.gamma(a, size=S) + 1e-300
    elif fam == "zipf":
        s = rng.uniform(0.4, 2.2)
        q = np.exp(rng.uniform(np.log(0.1), np.log(30))) if rng.random() < 0.5 else 0.0
        p = (i + q) ** (-s)
    elif fam == "geom":
        r = 1 - 1 / np.exp(rng.uniform(np.log(2), np.log(max(S, 3))))
        p = np.exp((i - 1) * np.log(r)) + 1e-300
    elif fam == "lognormal":
        p = np.exp(rng.uniform(0.3, 3.0) * rng.standard_normal(S))
    elif fam == "uniform":
        p = np.ones(S)
    elif fam == "twolevel":
        h = max(1, int(S * np.exp(rng.uniform(np.log(1e-3), np.log(0.5)))))
        w = rng.uniform(0.1, 0.9)
        p = np.r_[np.full(h, w / h), np.full(max(S - h, 1), (1 - w) / max(S - h, 1))]
    elif fam == "pareto":
        p = rng.random(S) ** (-1 / rng.uniform(0.6, 3.0))
    else:
        f1, f2 = [BASE_FAMILIES[k] for k in rng.choice(7, 2)]
        p1, _ = sample_p(rng, f1, max(2, S // 2))
        p2, _ = sample_p(rng, f2, max(2, S - S // 2))
        w = rng.uniform(0.1, 0.9)
        p = np.r_[w * p1, (1 - w) * p2]
    p = p / p.sum()
    return p, fam


def true_H(p):
    q = p[p > 0]
    return float(-(q * np.log(q)).sum())


def sample_task(rng, fam=None, S=None, n=None):
    p, fam = sample_p(rng, fam, S)
    n = n or int(np.exp(rng.uniform(np.log(30), np.log(3e4))))
    counts = rng.multinomial(n, p)
    F, E = features(counts, rng)
    return F, E, true_H(p), dict(fam=fam, S=len(p), n=n, Seff=float(np.exp(true_H(p))))


def make_batch(seed, m):
    rng = np.random.default_rng(seed)
    Fs, Es, Hs, Ms = [], [], [], []
    for _ in range(m):
        F, E, H, M = sample_task(rng)
        Fs.append(F)
        Es.append(E)
        Hs.append(H)
        Ms.append(M)
    return np.array(Fs), np.array(Es), np.array(Hs), Ms
