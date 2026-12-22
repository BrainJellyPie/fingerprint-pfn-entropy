"""Expected thinning features: the six thinning features of base.features with the average over all random thinnings, computed from the counts.
A category seen c times is seen B times after thinning with probability q, where B is binomial(c, q). With m = q n, the expected plug-in entropy is
log m - sum_k E[B_k log B_k] / m to first order in 1/m, and the expected number of categories is sum_k (1 - (1 - q)^c_k), for q = 1/2, 1/4 and 1/8.
"""

import numpy as np
from scipy.special import gammaln

Q = (0.5, 0.25, 0.125)
CACHE = {}


def expected_b_log_b(c, q):
    """E[B log B] for a binomial(c, q) count B."""
    if (c, q) not in CACHE:
        s = 12 * np.sqrt(c * q * (1 - q)) + 12
        b = np.arange(max(1, int(c * q - s)), min(c, int(c * q + s)) + 1)
        CACHE[c, q] = float(
            (
                np.exp(gammaln(c + 1) - gammaln(b + 1) - gammaln(c - b + 1) + b * np.log(q) + (c - b) * np.log1p(-q))
                * b
                * np.log(b)
            ).sum()
        )
    return CACHE[c, q]


def expected_thinning_features(vals, mult):
    """The six expected thinning features of a fingerprint (counts and the numbers of categories with these counts)."""
    v, m = np.asarray(vals, np.int64), np.asarray(mult, float)
    n, K = (v * m).sum(), m.sum()
    h, k = [np.log(n) - (m * v * np.log(v)).sum() / n], [np.log(K)]
    for q in Q:
        h.append(np.log(q * n) - (m * np.array([expected_b_log_b(int(c), q) for c in v])).sum() / (q * n))
        k.append(np.log((m * -np.expm1(v * np.log1p(-q))).sum()))
    return np.r_[-np.diff(h), -np.diff(k)]
