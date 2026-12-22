"""Collect the outputs of the robustness analyses into results.json, from which tables.py prints Supplementary Tables 32-41.

Inputs, written by the earlier steps of README.md:
  models/fingerprint_pfn.pkl, models/fingerprint_pfn_k.pkl                      code/train.py
  work/tasks/heldout.npz, work/tasks/heldout_meta.pkl                           code/generate_tasks.py
  work/eval_<set>.npz, work/eval_<set>_meta.pkl for the sets dev_iid, test_iid,
    dev_stream, test_stream, confirmation and lang                              code/eval_samples.py, code/eval_confirmation.py, code/eval_zipf_languages_kmers.py
  work/pym_<set>.npy for the same sets, work/pym_added_singletons.npy and
    work/pym_removed_singletons.npy                                             additional/pym_estimates.py
  work/predictions.pkl                                                          code/evaluate.py
  work/robustness_perturbed_iid.pkl, work/robustness_perturbed_windows.pkl      robustness/perturbed_samples.py
  work/robustness_nsb_fixed_k.pkl                                               robustness/nsb_fixed_k.py
  work/robustness_models_all.pkl (or _inputs.pkl and _prior.pkl)                robustness/input_groups_and_priors.py
  work/robustness_large_samples.pkl                                             robustness/large_samples.py
  data/                                                                         test corpora, for the reference entropy of Supplementary Table 37

python robustness/summarize.py [output]   writes robustness/results.json, or the file given as argument.
"""

import os, sys, json, pickle, warnings, numpy as np, pandas as pd

warnings.filterwarnings("ignore")
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (
    WORK,
    core,
    pfn,
    evalsets,
    evaluate,
    analysis,
    base,
    PROPOSED,
    main_models,
    load_eval,
    predict_known_k,
    rmse,
    predictions,
    confirmation_predictions,
    word_list_predictions,
)

SAMPLE_SETS = ("dev_iid", "test_iid", "dev_stream", "test_stream", "confirmation", "lang")
CMP = ["Unseen", "CWJ", "Chao–Shen", "NSB (true K)"]  # Supplementary Table 32
WEST = ["Unseen", "CWJ", "Chao–Shen", "PYM", "JVHW", "NSB (Chao1 K)", "NSB (true K)"]  # Supplementary Table 34
SAMPLE_ONLY = [
    "Unseen",
    "CWJ",
    "Chao–Shen",
    "PYM",
    "JVHW",
    "NSB (Chao1 K)",
    "Grassberger",
    "Jackknife",
    "Zhang",
    "Miller–Madow",
    "James–Stein",
    "Plug-in",
]
SAME_KIND = {
    "Words (Arabic)",
    "Words (French)",
    "Words (Russian)",
    "Words (Turkish)",
    "Fashion-MNIST 4x4 patches",
}  # same kind of source as a development set
SOURCE = {
    "BCI tree species": "BCI",
    "Bach chorale chords": "Bach",
    "E. coli genome 11-mers": "Ecoli",
    "E. coli genome 8-mers": "Ecoli",
    "E. coli protein 3-mers": "Ecoli",
    "Fashion-MNIST 4x4 patches": "Fashion",
    "Words (Arabic)": "Subtitles",
    "Words (French)": "Subtitles",
    "Words (Russian)": "Subtitles",
    "Words (Turkish)": "Subtitles",
}
DEV_TEST_LANGS = {"en", "de", "ko", "ar", "fr", "ru", "tr"}  # word lists that also enter the development and test sets
LANG_EST = [PROPOSED, "Unseen", "CWJ", "PYM", "NSB", "Chao-Shen"]


def missing_inputs():
    need = [
        "predictions.pkl",
        "tasks/heldout.npz",
        "tasks/heldout_meta.pkl",
        "robustness_perturbed_iid.pkl",
        "robustness_perturbed_windows.pkl",
        "robustness_nsb_fixed_k.pkl",
        "robustness_large_samples.pkl",
    ]
    need += [f"eval_{s}{x}" for s in SAMPLE_SETS for x in (".npz", "_meta.pkl")]
    out = [f for f in need if not os.path.exists(f"{WORK}/{f}")]
    if not any(os.path.exists(f"{WORK}/robustness_models_{w}.pkl") for w in ("all", "inputs", "prior")):
        out.append("robustness_models_all.pkl")
    return out


# ---------- samples and data sets ----------
def coincident_pairs(F):
    """Number of coincident pairs sum_k c_k(c_k-1)/2, from log n (input 0) and the log collision rate (input 40)"""
    n = np.exp(F[:, 0])
    simp = np.maximum(np.exp(F[:, 40]) - 1e-12, 0)
    return np.round(simp * n * (n - 1) / 2)


def with_pairs(R, F):
    R = R.copy().reset_index(drop=True)
    R["pairs"] = coincident_pairs(F)
    R["no_repeated_category"] = R["pairs"] < 0.5
    return R


def by_coincident_pairs(R, F, ests):
    R = R.copy().reset_index(drop=True)
    R["pairs"] = coincident_pairs(F)
    rows = []
    for lab, m in (
        ("all samples", np.ones(len(R), bool)),
        ("at least 1 coincident pair", R["pairs"] >= 0.5),
        ("at least 10 coincident pairs", R["pairs"] >= 10),
    ):
        g = R[m]
        rows.append(
            dict(
                subset=lab,
                N=int(m.sum()),
                proposed=rmse(g[PROPOSED] - g["H"]),
                **{b: rmse(g[PROPOSED] - g["H"]) / rmse(g[b] - g["H"]) for b in ests},
            )
        )
    return rows


def leave_one_out(R, o, b):
    out = {}
    for d in sorted(R["data"].unique()):
        g = R[R["data"] != d]
        out[d] = round(rmse(g[o] - g["H"]) / rmse(g[b] - g["H"]), 3)
    return out


def share_closer(R, o, b):
    return float(((R[o] - R["H"]).abs() < (R[b] - R["H"]).abs()).mean())


def settings_with_lower_rmse(R, o, b):
    c = R.groupby(["data", "n"]).apply(lambda g: pd.Series({"o": rmse(g[o] - g["H"]), "b": rmse(g[b] - g["H"])}))
    return int((c["o"] < c["b"]).sum()), len(c)


def rmse_per_setting(R):
    """RMSE per combination of data set and sample size, with log10(n/e^H)"""
    eH = np.exp(R.groupby("data")["H"].first())
    c = (
        R.groupby(["data", "n"])
        .apply(
            lambda g: pd.Series(
                {
                    "o": rmse(g[PROPOSED] - g["H"]),
                    "u": rmse(g["Unseen"] - g["H"]),
                    "c": rmse(g["CWJ"] - g["H"]),
                    "best": min(rmse(g[b] - g["H"]) for b in SAMPLE_ONLY),
                }
            )
        )
        .reset_index()
    )
    c["lr"] = np.log10(c["n"] / eH.loc[c["data"]].values)
    c["same_kind"] = c["data"].isin(SAME_KIND)
    return c


def corpus():
    rows = []
    for nm, tok in evalsets.stream_sets("test").items():
        c = np.bincount(tok)
        c = c[c > 0]
        N = int(c.sum())
        K = len(c)
        rows.append(dict(data=nm, N=N, K=K, mm=(K - 1) / (2 * N)))
    return pd.DataFrame(rows).set_index("data")


# ---------- word-frequency lists ----------
def same_language_difference(Lg, n1, n2):
    a = Lg[Lg.n == n1].set_index(["data", "rep"])
    b = Lg[Lg.n == n2].set_index(["data", "rep"])
    return {e: round(float(np.mean(np.abs(b[e] - a[e]))), 3) for e in LANG_EST}


def difference_rmse(Lg, n):
    g = Lg[Lg.n == n]
    out = {}
    for e in LANG_EST:
        errs = []
        for r, gg in g.groupby("rep"):
            v = gg[e].values - gg["H"].values
            errs.append((v[:, None] - v[None, :])[np.triu_indices(len(v), 1)])
        out[e] = round(rmse(np.concatenate(errs)), 3)
    return out


def reversed_pairs(Lg, Hs, ns, nl):
    """Share of language pairs in reversed order when the language with the higher entropy is sampled at ns and the other at nl"""
    a = Lg[Lg.n == ns]
    b = Lg[Lg.n == nl]
    out = {}
    langs = list(Hs.index)
    for e in LANG_EST:
        wr, tot = 0, 0
        for r in range(12):
            ea = a[a.rep == r].set_index("data")[e]
            eb = b[b.rep == r].set_index("data")[e]
            for i in langs:
                for j in langs:
                    if i == j or Hs[i] <= Hs[j]:
                        continue
                    tot += 1
                    wr += int(ea[i] - eb[j] <= 0)
        out[e] = round(wr / tot, 3)
    return out


def words_needed(g, col, thr=0.1):
    """Smallest n with RMSE <= thr nats, log-log interpolated between the sample sizes"""
    r = g.groupby("n").apply(lambda x: np.sqrt(((x[col] - x["H"]) ** 2).mean()))
    ns_ = np.array(r.index, float)
    v = r.values
    if v[0] <= thr:
        return float(ns_[0]), "below"
    for i in range(1, len(v)):
        if v[i] <= thr:
            return (
                float(
                    np.exp(
                        np.log(ns_[i - 1])
                        + (np.log(thr) - np.log(v[i - 1]))
                        * (np.log(ns_[i]) - np.log(ns_[i - 1]))
                        / (np.log(v[i]) - np.log(v[i - 1]))
                    )
                ),
                "",
            )
    return float(ns_[-1]), "above"


def further_word_lists(Lg):
    """Words needed for RMSE <= 0.1 nats on the 16 word lists outside the development and test sets"""
    LN = {l: {c: words_needed(g, c) for c in (PROPOSED, "Unseen", "NSB")} for l, g in Lg.groupby("data")}
    other = [l for l in sorted(LN) if l not in DEV_TEST_LANGS]
    oo = np.array([LN[l][PROPOSED][0] for l in other])
    uu = np.array([LN[l]["Unseen"][0] for l in other])
    q = uu / oo
    whole = lambda x: int(np.round(x))
    two = lambda x: float(np.round(x, 2))
    return {
        "proposed_median": whole(np.median(oo)),
        "proposed_range": [whole(oo.min()), whole(oo.max())],
        "unseen_median": whole(np.median(uu)),
        "ratio_median": two(np.median(q)),
        "ratio_range": [two(q.min()), two(q.max())],
        "nsb_reached": int(sum(LN[l]["NSB"][1] != "above" for l in other)),
    }


# ---------- checks of the classical estimators ----------
def simulated_checks():
    """NSB given the true K on symmetric Dirichlet distributions and Unseen on uniform distributions"""
    rng = np.random.default_rng(777)
    rows = []
    for t in range(300):
        K = int(np.exp(rng.uniform(np.log(50), np.log(20000))))
        a = np.exp(rng.uniform(np.log(0.05), np.log(2)))
        p = rng.dirichlet(np.full(K, a))
        p = p[p > 0]
        H = core.true_H(p)
        n = int(np.exp(rng.uniform(np.log(100), np.log(10000))))
        c = rng.multinomial(n, p)
        c = c[c > 0]
        v, m = core.fingerprint(c)
        rows.append(dict(H=H, nsb_true_k=base.h_nsb(v, m, n, K), cwj=base.h_cwj(v, m, n)))
    NB = pd.DataFrame(rows)
    e = NB[["nsb_true_k", "cwj"]].sub(NB["H"], axis=0)
    rng = np.random.default_rng(778)
    rows = []
    for t in range(120):
        K = int(np.exp(rng.uniform(np.log(1000), np.log(100000))))
        n = int(K * np.exp(rng.uniform(np.log(0.1), np.log(2))))
        p = np.full(K, 1.0 / K)
        c = rng.multinomial(n, p)
        c = c[c > 0]
        v, m = core.fingerprint(c)
        rows.append(dict(H=np.log(K), unseen=base.h_unseen(v, m, n), cwj=base.h_cwj(v, m, n)))
    UU = pd.DataFrame(rows)
    u = UU[["unseen", "cwj"]].sub(UU["H"], axis=0)
    r3 = lambda x: round(float(x), 3)
    return {
        "nsb_dirichlet": {
            "bias": r3(e["nsb_true_k"].mean()),
            "rmse": r3(np.sqrt((e["nsb_true_k"] ** 2).mean())),
            "cwj_rmse": r3(np.sqrt((e["cwj"] ** 2).mean())),
        },
        "unseen_uniform": {
            "bias": r3(u["unseen"].mean()),
            "rmse": r3(np.sqrt((u["unseen"] ** 2).mean())),
            "cwj_rmse": r3(np.sqrt((u["cwj"] ** 2).mean())),
        },
    }


def raw_negative(ens, F, E):
    """Samples whose uncorrected estimate m + delta is negative, before the clip at zero"""
    raw = np.mean([np.median(E[:, mm.center], axis=1) + mm.reg.predict(mm._X(F, E)[0]) for mm in ens.members], 0)
    return int((raw < 0).sum())


def input_group_results():
    """input_groups_and_priors.py: one file for all variants, or one per part; entries of later files replace those of the same key"""
    out = {}
    for w in ("all", "inputs", "prior"):
        f = f"{WORK}/robustness_models_{w}.pkl"
        if os.path.exists(f):
            out.update(pickle.load(open(f, "rb")))
    return {"|".join(map(str, k)): v for k, v in out.items()}


def builtin_types(o):
    if isinstance(o, dict):
        return {(k.item() if isinstance(k, np.generic) else k): builtin_types(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [builtin_types(v) for v in o]
    return o.item() if isinstance(o, np.generic) else o


def summarize():
    P = predictions()
    RFC = confirmation_predictions()
    Lg = word_list_predictions()
    Pt = P[P["set"] == "test_iid"]
    Pd = P[P["set"] == "dev_iid"]
    Ps = P[P["set"] == "test_stream"].reset_index(drop=True)
    Pw = Ps[Ps["mode"] == "contiguous window"].reset_index(drop=True)
    Rr = P[(P["set"] == "test_stream") & (P["mode"] == "random tokens")]
    z, Mt = load_eval("test_iid")
    zf, Mf = load_eval("confirmation")
    zs, Ms = load_eval("test_stream")
    assert Pt[["data", "n", "rep"]].reset_index(drop=True).equals(Mt[["data", "n", "rep"]].reset_index(drop=True))
    assert RFC[["data", "n", "rep"]].reset_index(drop=True).equals(Mf[["data", "n", "rep"]].reset_index(drop=True))
    assert Ps[["data", "mode", "n", "rep"]].equals(Ms[["data", "mode", "n", "rep"]].reset_index(drop=True))
    cw = (Ms["mode"] == "contiguous window").values
    Rt = with_pairs(Pt, z["F"])
    Rf = with_pairs(RFC, zf["F"])
    Rw = with_pairs(Ps[cw], zs["F"][cw])
    S = {}
    # Supplementary Table 32 and the shares of samples without a repeated category
    S["coincident_pairs_test"] = by_coincident_pairs(Pt, z["F"], CMP)
    S["coincident_pairs_confirmation"] = by_coincident_pairs(RFC, zf["F"], CMP)
    S["share_without_repeats_by_n"] = Rt.groupby("n")["no_repeated_category"].mean().to_dict()
    S["share_without_repeats_by_data"] = Rt.groupby("data")["no_repeated_category"].mean().to_dict()
    # Supplementary Table 33
    S["one_data_set_removed"] = {
        "test_unseen": leave_one_out(Rt, PROPOSED, "Unseen"),
        "test_nsb": leave_one_out(Rt, PROPOSED, "NSB (true K)"),
        "win_cwj": leave_one_out(Rw, PROPOSED, "CWJ"),
        "win_nsb": leave_one_out(Rw, PROPOSED, "NSB (true K)"),
        "conf_cs": leave_one_out(Rf, PROPOSED, "Chao–Shen"),
        "rand_unseen": leave_one_out(Rr, PROPOSED, "Unseen"),
    }
    # Supplementary Table 34 and the mean rank
    WR = {"test i.i.d.": Pt, "test windows": Rw, "test random order": Rr, "confirmation": RFC}
    S["share_closer"] = {s: {b: share_closer(R, PROPOSED, b) for b in WEST} for s, R in WR.items()}
    S["settings_with_lower_rmse"] = {
        s: {b: list(settings_with_lower_rmse(R, PROPOSED, b)) for b in WEST} for s, R in WR.items()
    }
    S["rank"] = {s: float(evaluate.mean_rank(R, [PROPOSED] + analysis.BASELINES)[PROPOSED]) for s, R in WR.items()}
    # Supplementary Table 35, upper block
    C = pd.concat([rmse_per_setting(Rt), rmse_per_setting(Rf)])
    u = C.lr < 0
    S["kind_of_source"] = {
        "same_kind_ratio": float(
            np.sqrt((C[C.same_kind & u]["o"] ** 2).sum() / (C[C.same_kind & u]["best"] ** 2).sum())
        ),
        "same_kind_settings": int((C.same_kind & u).sum()),
        "other_kind_ratio": float(
            np.sqrt((C[~C.same_kind & u]["o"] ** 2).sum() / (C[~C.same_kind & u]["best"] ** 2).sum())
        ),
        "other_kind_settings": int((~C.same_kind & u).sum()),
    }
    # Supplementary Table 36: the two modes, the selection rule (stream mode when the largest absolute order z-score exceeds 3) and shuffled windows
    modes = {}
    for nm, R in (
        ("test i.i.d.", Pt),
        ("test random order", Rr),
        ("test windows", Pw),
        ("development i.i.d.", Pd),
        ("development random order", P[(P["set"] == "dev_stream") & (P["mode"] == "random tokens")]),
        ("development windows", P[(P["set"] == "dev_stream") & (P["mode"] == "contiguous window")]),
    ):
        a3 = np.where(R["zmax"] > 3, R["stream"], R["iid"])
        modes[nm] = dict(
            iid=rmse(R["iid"] - R["H"]),
            stream=rmse(R["stream"] - R["H"]),
            auto=rmse(a3 - R["H"]),
            bias_stream=float((R["stream"] - R["H"]).mean()),
            share_stream=float((R["zmax"] > 3).mean()),
        )
    S["modes"] = modes
    S["modes_by_data_set"] = (
        Pt.groupby("data")
        .apply(lambda g: {"iid": rmse(g["iid"] - g["H"]), "stream": rmse(g["stream"] - g["H"])})
        .to_dict()
    )
    W = pickle.load(open(f"{WORK}/robustness_perturbed_windows.pkl", "rb"))
    Wd = pd.DataFrame([{k: v for k, v in r.items() if k not in ("F", "Fs")} for r in W])
    assert Wd[["data", "n", "rep"]].equals(Pw[["data", "n", "rep"]])
    Fst, Est = zs["F"][cw], pfn.fill_missing(zs["E"][cw])
    Fsh = np.array([r["Fs"] for r in W])
    p_orig = main_models["stream"].predict(Fst, Est)
    p_shuf = main_models["stream"].predict(Fsh, Est)
    d = pd.DataFrame({"n": Pw["n"], "o": p_orig - Pw["H"], "s": p_shuf - Pw["H"], "i": Pw["iid"] - Pw["H"]})
    S["shuffle"] = {
        "given_order": rmse(p_orig - Pw["H"]),
        "shuffled": rmse(p_shuf - Pw["H"]),
        "iid": rmse(Pw["iid"] - Pw["H"]),
        "mean_drop": float((p_orig - p_shuf).mean()),
        "by_n": d.groupby("n")
        .apply(
            lambda g: {
                "given_order": rmse(g.o),
                "shuffled": rmse(g.s),
                "iid": rmse(g.i),
                "bias_given_order": float(g.o.mean()),
                "bias_shuffled": float(g.s.mean()),
            }
        )
        .to_dict(),
    }
    # Supplementary Table 37 and the reference entropy of the token streams (Miller-Madow corrected or plug-in), at three decimals
    SS = corpus()
    ts = {}
    for key, mode, best in (("windows", "contiguous window", "CWJ"), ("random", "random tokens", "Unseen")):
        R = P[(P["set"] == "test_stream") & (P["mode"] == mode)].copy()
        R["H2"] = R["H"] - SS.loc[R["data"], "mm"].values
        ts[key] = [
            round(rmse(R[PROPOSED] - R["H"]), 3),
            round(rmse(R[best] - R["H"]), 3),
            round(rmse(R[PROPOSED] - R["H2"]), 3),
            round(rmse(R[best] - R["H2"]), 3),
        ]
    S["reference_entropy"] = ts
    S["corpus"] = SS.reset_index().to_dict("list")
    # Supplementary Table 38
    Rk = Pt.copy()
    Rk["K+"] = predict_known_k(z["F"], pfn.fill_missing(z["E"]), Rk["K"].values)
    Rk["logK"] = np.log(Rk["K"])
    Rc = RFC.copy()
    Rc["logA"] = np.log(Rc["A"])
    S["logK"] = {
        "test": {
            "proposed+K": rmse(Rk["K+"] - Rk["H"]),
            "NSB": rmse(Rk["NSB (true K)"] - Rk["H"]),
            "logK": rmse(Rk["logK"] - Rk["H"]),
        },
        "conf": {
            "proposed+K": rmse(Rc[PROPOSED + "+K"] - Rc["H"]),
            "NSB-A": rmse(Rc["NSB (alphabet K)"] - Rc["H"]),
            "logA": rmse(Rc["logA"] - Rc["H"]),
        },
        "test_by_data_set": Rk.groupby("data")
        .apply(
            lambda g: {
                "proposed+K": rmse(g["K+"] - g["H"]),
                "NSB": rmse(g["NSB (true K)"] - g["H"]),
                "logK": rmse(g["logK"] - g["H"]),
            }
        )
        .to_dict(),
    }
    # Supplementary Table 35, lower block: held-out simulated i.i.d. tasks by log10(n/e^H) (count, then RMSE of Fingerprint-PFN, Chao-Shen, CWJ and Unseen)
    FH, EH, HH, MH = pfn.load_tasks(("heldout",))
    iidH = (MH["mode"] == "iid").values
    yH = HH[iidH]
    lr = np.log10(MH[iidH]["n"].values / np.exp(yH))
    pH = main_models["iid"].predict(FH[iidH], EH[iidH])
    EHi = EH[iidH]
    S["heldout_by_n_ratio"] = {
        key: [int(m.sum()), rmse(pH[m] - yH[m])]
        + [rmse(EHi[m, pfn.ESTIMATOR_INDEX[b]] - yH[m]) for b in ("Chao-Shen", "Chao-Wang-Jost", "Unseen")]
        for key, m in (
            ("all", np.ones_like(lr, bool)),
            ("log10_ratio_below_-3", lr < -3),
            ("log10_ratio_above_3", lr > 3),
        )
    }
    C2 = rmse_per_setting(Rt)
    gt = C2[(C2["lr"] >= -2) & (C2["lr"] < np.log10(0.3))]
    S["moderate_undersampling"] = {
        "settings": len(gt),
        "ratio_cwj": float(np.sqrt((gt.o**2).sum() / (gt.c**2).sum())),
        "ratio_unseen": float(np.sqrt((gt.o**2).sum() / (gt.u**2).sum())),
        "lower_than_cwj": int((gt.o < gt.c).sum()),
        "lower_than_unseen": int((gt.o < gt.u).sum()),
    }
    # Supplementary Table 39 and the word lists outside the development and test sets
    Hs = Lg.groupby("data")["H"].first()
    pw = np.abs((Hs.values[:, None] - Hs.values[None, :])[np.triu_indices(len(Hs), 1)])
    S["word_list_comparisons"] = {
        "same_language_difference": {
            f"{a}-{b}": same_language_difference(Lg, a, b)
            for a, b in ((100, 1000), (200, 2000), (500, 5000), (1000, 10000), (2000, 20000))
        },
        "reversed_pairs": {
            f"{a}-{b}": reversed_pairs(Lg, Hs, a, b) for a, b in ((200, 2000), (500, 5000), (1000, 10000))
        },
        "difference_rmse": {n: difference_rmse(Lg, n) for n in (200, 500, 1000, 2000)},
        "H_sd": float(Hs.std()),
        "H_median_difference": float(np.median(pw)),
    }
    S["further_word_lists"] = further_word_lists(Lg)
    # checks of the classical estimators and of the clip at zero
    chk = simulated_checks()
    Et = pfn.fill_missing(z["E"])
    chk["unseen_undefined"] = int(
        sum(
            (~np.isfinite(load_eval(s)[0]["E"][:, pfn.ESTIMATOR_INDEX["Unseen"]])).sum()
            for s in ("test_iid", "test_stream", "confirmation", "dev_iid", "dev_stream")
        )
    )
    chk["n_negative_before_clipping"] = raw_negative(main_models["iid"], z["F"], Et) + raw_negative(
        main_models["stream"], Fst, Est
    )
    g = Rt[Rt["pairs"] >= 1]
    chk["pym_rmse_pairs_ge1"] = round(rmse(g["PYM"] - g["H"]), 3)
    S["classical_estimators"] = chk
    # added and removed singletons, further random features and NSB with a large K (perturbed_samples.py)
    Rg = pickle.load(open(f"{WORK}/robustness_perturbed_iid.pkl", "rb"))
    Gd = pd.DataFrame(
        [
            {k: v for k, v in r.items() if k in ("data", "n", "rep", "H", "nsb_large_k", "n_without_singletons")}
            for r in Rg
        ]
    )
    assert Gd[["data", "n", "rep"]].equals(Pt[["data", "n", "rep"]].reset_index(drop=True))
    H_ = Pt["H"].values
    preds = np.array(
        [main_models["iid"].predict(np.array([r["redrawn"][j] for r in Rg]), Et) for j in range(len(Rg[0]["redrawn"]))]
    )
    sd = preds.std(0, ddof=1)
    avg = np.r_[[Pt[PROPOSED].values], preds].mean(0)
    Fa = np.array([r["Fa"] for r in Rg])
    Ea = pfn.fill_missing(np.array([r["Ea"] for r in Rg]))
    okd = np.array([r["Fd"] is not None for r in Rg])
    Fd = np.array([r["Fd"] for r in Rg if r["Fd"] is not None])
    Ed = pfn.fill_missing(np.array([r["Ed"] for r in Rg if r["Fd"] is not None]))
    cols = {
        "Chao-Shen": pfn.ESTIMATOR_INDEX["Chao-Shen"],
        "CWJ": pfn.ESTIMATOR_INDEX["Chao-Wang-Jost"],
        "Unseen": pfn.ESTIMATOR_INDEX["Unseen"],
        "NSB Chao1": pfn.ESTIMATOR_INDEX["NSB (Chao1 K)"],
        "PYM": pfn.ESTIMATOR_INDEX["PYM"],
    }
    Ec, Ea2, Ed2 = Et.copy(), Ea.copy(), Ed.copy()
    j = pfn.ESTIMATOR_INDEX["PYM"]
    Ec[:, j] = Pt["PYM"].values
    Ea2[:, j] = analysis.pym_estimates("added_singletons", Ea[:, j])
    Ed2[:, j] = analysis.pym_estimates("removed_singletons", Ed[:, j])

    def rep(p, Ex, Hx):
        out = {"proposed": rmse(p - Hx)}
        out.update({k: rmse(Ex[:, i] - Hx) for k, i in cols.items()})
        return out

    S["perturbed_samples"] = {
        "unchanged": rep(Pt[PROPOSED].values, Ec, H_),
        "added_singletons": rep(main_models["iid"].predict(Fa, Ea), Ea2, H_),
        "removed_singletons": rep(main_models["iid"].predict(Fd, Ed), Ed2, H_[okd]),
        "unchanged_same_samples": rep(Pt[PROPOSED].values[okd], Ec[okd], H_[okd]),
        "n_removed_singletons": int(okd.sum()),
    }
    S["random_features"] = {
        "sd_median": float(np.median(sd)),
        "sd_by_n": pd.Series(sd).groupby(Pt["n"].values).median().to_dict(),
        "rmse_each": [rmse(p - H_) for p in preds],
        "rmse_average": rmse(avg - H_),
    }
    S["nsb_large_k"] = {
        "K": 1e7,
        "rmse": rmse(Gd["nsb_large_k"] - H_),
        "by_n": pd.Series((Gd["nsb_large_k"] - H_).values).groupby(Pt["n"].values).apply(rmse).to_dict(),
    }
    # Supplementary Table 40: NSB with a fixed K (nsb_fixed_k.py)
    nk = pickle.load(open(f"{WORK}/robustness_nsb_fixed_k.pkl", "rb"))
    df = pd.DataFrame(nk["rows"])
    out = []
    refs = {"test_iid": Pt, "windows": Ps[Ps["mode"] == "contiguous window"], "conf": RFC}
    for s, ref in refs.items():
        m = df[df.set == s].merge(
            ref[["data", "n", "rep", "H", PROPOSED, "NSB (Chao1 K)"]], on=["data", "n", "rep"], suffixes=("", "_r")
        )
        assert len(m) == (df.set == s).sum() and float(np.abs(m.H - m.H_r).max()) == 0.0
        nsb = np.vstack(m.nsb.values)
        for j, K in enumerate(nk["KS"]):
            out.append(
                dict(
                    set=s,
                    K=K,
                    rmse=float(np.sqrt(((nsb[:, j] - m.H) ** 2).mean())),
                    bias=float((nsb[:, j] - m.H).mean()),
                )
            )
        out.append(dict(set=s, K="proposed", rmse=float(np.sqrt(((m[PROPOSED] - m.H) ** 2).mean()))))
        out.append(dict(set=s, K="Chao1", rmse=float(np.sqrt(((m["NSB (Chao1 K)"] - m.H) ** 2).mean()))))
    S["nsb_fixed_k"] = pd.DataFrame(out).to_dict("records")
    # Supplementary Table 41: three models per input group and models on changed task priors (input_groups_and_priors.py)
    S["input_groups_and_priors"] = input_group_results()
    # samples larger than any training sample (large_samples.py)
    LG = pickle.load(open(f"{WORK}/robustness_large_samples.pkl", "rb"))
    full = [r for r in LG if r["kind"] == "full"]
    Ff = np.vstack([r["F"] for r in full])
    Ef = pfn.fill_missing(np.vstack([r["E"] for r in full]))
    pred = main_models["iid"].predict(Ff, Ef)
    LGN = pd.DataFrame(
        [
            dict(
                data=r["data"],
                n=r["n"],
                error_proposed=pred[i] - r["H"],
                error_unseen=Ef[i, pfn.ESTIMATOR_INDEX["Unseen"]] - r["H"],
                error_cwj=Ef[i, pfn.ESTIMATOR_INDEX["Chao-Wang-Jost"]] - r["H"],
                error_nsb=r["nsb_true_k"] - r["H"],
            )
            for i, r in enumerate(full)
        ]
    )
    U = pd.DataFrame([r for r in LG if r["kind"] == "unseen"])
    U["e"] = U.unseen - U.H
    S["large_samples"] = {
        "rmse": LGN.groupby("n")[["error_proposed", "error_unseen", "error_cwj", "error_nsb"]]
        .agg(lambda e: float(np.sqrt((e**2).mean())))
        .to_dict(),
        "unseen_20_samples": U.groupby("n").e.apply(lambda e: float(np.sqrt((e**2).mean()))).to_dict(),
    }
    # Supplementary Table 33, last row, and the bootstrap over sources
    Pi = Pt.copy()
    Pi["src"] = Pi["data"].map(SOURCE)
    S["bootstrap_over_sources"] = [float(x) for x in analysis.bootstrap_ratio(Pi, PROPOSED, "Unseen", cluster="src")]
    S["bootstrap_over_data_sets"] = [float(x) for x in analysis.bootstrap_ratio(Pi, PROPOSED, "Unseen", cluster="data")]
    rm2 = lambda R, c: np.sqrt(((R[c] - R.H) ** 2).mean())
    S["one_source_removed"] = {
        g: float(rm2(Pi[Pi.src != g], PROPOSED) / rm2(Pi[Pi.src != g], "Unseen")) for g in sorted(set(SOURCE.values()))
    }
    return S


if __name__ == "__main__":
    miss = missing_inputs()
    if miss:
        sys.exit(f"missing in {WORK}: " + ", ".join(miss))
    dst = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "results.json")
    json.dump(builtin_types(summarize()), open(dst, "w"))
    print(f"results written to {dst}")
