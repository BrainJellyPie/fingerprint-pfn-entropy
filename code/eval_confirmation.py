"""Confirmation set: k-mer distributions of B. subtilis and yeast."""

import os
import re
import numpy as np
import pandas as pd
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
from paths import DATA, WORK
import core, evalsets
from concurrent.futures import ProcessPoolExecutor


def seq(fn):
    return "".join(l.strip() for l in open(f"{DATA}/{fn}") if not l.startswith(">"))


def prots(fn):
    return [s.replace("\n", "") for s in re.split(r">[^\n]*\n", open(f"{DATA}/{fn}").read()) if s]


def confirmation_sets():
    bs, ye = seq("bsub_genome.fasta"), seq("yeast_chrIV.fasta")
    pb, py = prots("bsub_proteome.fasta"), prots("yeast_proteome.fasta")
    pk = lambda P, k: np.concatenate([evalsets._kmer_tokens(p, k, evalsets.AA) for p in P if len(p) >= k])
    d = {
        "B. subtilis genome 8-mers": (evalsets._kmer_tokens(bs, 8, "ACGT"), 4**8),
        "B. subtilis genome 11-mers": (evalsets._kmer_tokens(bs, 11, "ACGT"), 4**11),
        "Yeast chr. IV 7-mers": (evalsets._kmer_tokens(ye, 7, "ACGT"), 4**7),
        "Yeast chr. IV 10-mers": (evalsets._kmer_tokens(ye, 10, "ACGT"), 4**10),
        "B. subtilis protein 3-mers": (pk(pb, 3), 20**3),
        "Yeast protein 3-mers": (pk(py, 3), 20**3),
        "Yeast protein 2-mers": (pk(py, 2), 20**2),
    }
    out = {}
    for k, (t, A) in d.items():
        c = np.bincount(t).astype(float)
        c = c[c > 0]
        out[k] = (c / c.sum(), A)
    return out


def compute(args):
    name, seed = args
    p, A = confirmation_sets()[name]
    rng = np.random.default_rng(seed)
    H = core.true_H(p)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    out = []
    for n in [100, 300, 1000, 3000, 10000, 30000]:
        for r in range(20):
            tok = core._draw(cdf, rng, n)
            _, t2 = np.unique(tok, return_inverse=True)
            F, E = core.features(t2, rng)
            c = np.bincount(t2)
            v, m = core.fingerprint(c)
            out.append(
                (
                    F,
                    E,
                    core.base.h_nsb(v, m, n, len(p)),
                    core.base.h_nsb(v, m, n, A),
                    dict(data=name, mode="iid sample", n=n, rep=r, H=H, K=len(p), A=A),
                )
            )
    return out


if __name__ == "__main__":
    names = list(confirmation_sets().keys())
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(compute, [(nm, 45000 + i) for i, nm in enumerate(names)]))
    rows = [x for r in res for x in r]
    np.savez(
        f"{WORK}/eval_confirmation.npz",
        F=np.array([x[0] for x in rows]),
        E=np.array([x[1] for x in rows]),
        nsb_true_k=np.array([x[2] for x in rows]),
        nsb_alphabet_k=np.array([x[3] for x in rows]),
        segments=np.zeros((len(rows), 10)),
    )
    pd.DataFrame([x[4] for x in rows]).to_pickle(f"{WORK}/eval_confirmation_meta.pkl")
    print("confirmation", len(rows), "samples")
