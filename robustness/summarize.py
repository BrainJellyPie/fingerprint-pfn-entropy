"""Collect the outputs of the robustness analyses into results.json, from which tables.py prints Supplementary Tables 32-41.

Inputs, written by the earlier steps of README.md:
  models/fingerprint_pfn.pkl, models/fingerprint_pfn_k.pkl                     code/train.py
  work/tasks/holdout.npz, work/tasks/holdout_meta.pkl                           code/generate_tasks.py
  work/eval_<set>.npz, work/eval_<set>_meta.pkl for the sets dev_iid, test_iid,
    dev_stream, test_stream, confirmation and lang                              code/eval_samples.py, code/eval_confirmation.py, code/eval_extra.py
  work/predictions.pkl                                                          code/evaluate.py
  work/robustness_regen_iid.pkl, work/robustness_regen_win.pkl                  robustness/regenerate.py
  work/robustness_nsbK.pkl                                                      robustness/nsb_fixed_k.py
  work/robustness_retrain_all.pkl (or _abl.pkl and _prior.pkl)                  robustness/retrain.py
  work/robustness_largen.pkl                                                    robustness/large_n.py
  data/                                                                         test corpora, for the reference entropy of Supplementary Table 37

python robustness/summarize.py [output]   writes robustness/results.json, or the file given as argument.
"""
import os, sys, json, pickle, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import pathlib; HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from common import WORK, core, MD, ED, FE, AN, ENT, OURS, FM, load_eval, predK, rmse, predictions, confirmation_predictions, language_predictions

EVAL_SETS = ("dev_iid", "test_iid", "dev_stream", "test_stream", "confirmation", "lang")
CMP = ["Unseen (VV)", "CWJ", "Chao–Shen", "NSB (oracle K)"]                                   # Supplementary Table 32
WEST = ["Unseen (VV)", "CWJ", "Chao–Shen", "PYM", "JVHW", "NSB (Chao1 K)", "NSB (oracle K)"]  # Supplementary Table 34
SAMPLE_ONLY = ["Unseen (VV)", "CWJ", "Chao–Shen", "PYM", "JVHW", "NSB (Chao1 K)", "Grassberger", "Jackknife", "Zhang", "Miller–Madow", "James–Stein", "Plug-in"]
SIB = {"Words (Arabic)", "Words (French)", "Words (Russian)", "Words (Turkish)", "Fashion-MNIST 4x4 patches"}   # same kind of source as a development set
SOURCE = {"BCI tree species": "BCI", "Bach chorale chords": "Bach", "E. coli genome 11-mers": "Ecoli", "E. coli genome 8-mers": "Ecoli", "E. coli protein 3-mers": "Ecoli",
          "Fashion-MNIST 4x4 patches": "Fashion", "Words (Arabic)": "Subtitles", "Words (French)": "Subtitles", "Words (Russian)": "Subtitles", "Words (Turkish)": "Subtitles"}
DEV_TEST_LANGS = {"en", "de", "ko", "ar", "fr", "ru", "tr"}                                    # word lists that also enter the development and test sets
LANG_EST = [OURS, "Unseen", "CWJ", "PYM", "NSB", "Chao-Shen"]


def missing_inputs():
    need = ["predictions.pkl", "tasks/holdout.npz", "tasks/holdout_meta.pkl", "robustness_regen_iid.pkl", "robustness_regen_win.pkl", "robustness_nsbK.pkl", "robustness_largen.pkl"]
    need += [f"eval_{s}{x}" for s in EVAL_SETS for x in (".npz", "_meta.pkl")]
    out = [f for f in need if not os.path.exists(f"{WORK}/{f}")]
    if not any(os.path.exists(f"{WORK}/robustness_retrain_{w}.pkl") for w in ("all", "abl", "prior")): out.append("robustness_retrain_all.pkl")
    return out


# ---------- samples and data sets ----------
def coinc(F):
    """number of coincident pairs sum_k c_k(c_k-1)/2, from log n (input 0) and the log collision rate (input 40)"""
    n = np.exp(F[:, 0]); simp = np.maximum(np.exp(F[:, 40]) - 1e-12, 0); return simp * n * (n - 1) / 2


def with_pairs(R, F):
    R = R.copy().reset_index(drop=True); R["pairs"] = coinc(F); R["singleton_only"] = (R["pairs"] < 0.5); return R


def ident(R, F, ests):
    R = R.copy().reset_index(drop=True); R["pairs"] = coinc(F); rows = []
    for lab, m in (("all samples", np.ones(len(R), bool)), ("at least 1 coincident pair", R["pairs"] >= 0.5), ("at least 10 coincident pairs", R["pairs"] >= 10)):
        g = R[m]; rows.append(dict(subset=lab, N=int(m.sum()), ours=rmse(g[OURS] - g["H"]), **{b: rmse(g[OURS] - g["H"]) / rmse(g[b] - g["H"]) for b in ests}))
    return rows


def loo(R, o, b):
    out = {}
    for d in sorted(R["data"].unique()):
        g = R[R["data"] != d]; out[d] = round(rmse(g[o] - g["H"]) / rmse(g[b] - g["H"]), 3)
    return out


def winrate(R, o, b):
    return float(((R[o] - R["H"]).abs() < (R[b] - R["H"]).abs()).mean())


def cells(R, o, b):
    c = R.groupby(["data", "n"]).apply(lambda g: pd.Series({"o": rmse(g[o] - g["H"]), "b": rmse(g[b] - g["H"])}))
    return int((c["o"] < c["b"]).sum()), len(c)


def cellr(R):
    """RMSE per combination of data set and sample size, with log10(n/e^H)"""
    eH = np.exp(R.groupby("data")["H"].first())
    c = R.groupby(["data", "n"]).apply(lambda g: pd.Series({"o": rmse(g[OURS] - g["H"]), "u": rmse(g["Unseen (VV)"] - g["H"]), "c": rmse(g["CWJ"] - g["H"]),
                                                            "best": min(rmse(g[b] - g["H"]) for b in SAMPLE_ONLY)})).reset_index()
    c["lr"] = np.log10(c["n"] / eH.loc[c["data"]].values); c["sib"] = c["data"].isin(SIB); return c


def corpus():
    rows = []
    for nm, tok in ED.stream_sets("test").items():
        c = np.bincount(tok); c = c[c > 0]; N = int(c.sum()); K = len(c); rows.append(dict(data=nm, N=N, K=K, mm=(K - 1) / (2 * N)))
    return pd.DataFrame(rows).set_index("data")


# ---------- word-frequency lists ----------
def spurious(Lg, n1, n2):
    a = Lg[Lg.n == n1].set_index(["data", "rep"]); b = Lg[Lg.n == n2].set_index(["data", "rep"])
    return {e: round(float(np.mean(np.abs(b[e] - a[e]))), 3) for e in LANG_EST}


def pairdiff(Lg, n):
    g = Lg[Lg.n == n]; out = {}
    for e in LANG_EST:
        errs = []
        for r, gg in g.groupby("rep"):
            v = gg[e].values - gg["H"].values; errs.append((v[:, None] - v[None, :])[np.triu_indices(len(v), 1)])
        out[e] = round(rmse(np.concatenate(errs)), 3)
    return out


def wrong_sign(Lg, Hs, ns, nl):
    """share of language pairs in reversed order when the language with the higher entropy is sampled at ns and the other at nl"""
    a = Lg[Lg.n == ns]; b = Lg[Lg.n == nl]; out = {}; langs = list(Hs.index)
    for e in LANG_EST:
        wr, tot = 0, 0
        for r in range(12):
            ea = a[a.rep == r].set_index("data")[e]; eb = b[b.rep == r].set_index("data")[e]
            for i in langs:
                for j in langs:
                    if i == j or Hs[i] <= Hs[j]: continue
                    tot += 1; wr += int(ea[i] - eb[j] <= 0)
        out[e] = round(wr / tot, 3)
    return out


def n_needed(g, col, thr=0.1):
    """smallest n with RMSE <= thr nats, log-log interpolated between the sample sizes"""
    r = g.groupby("n").apply(lambda x: np.sqrt(((x[col] - x["H"]) ** 2).mean())); ns_ = np.array(r.index, float); v = r.values
    if v[0] <= thr: return float(ns_[0]), "below"
    for i in range(1, len(v)):
        if v[i] <= thr: return float(np.exp(np.log(ns_[i - 1]) + (np.log(thr) - np.log(v[i - 1])) * (np.log(ns_[i]) - np.log(ns_[i - 1])) / (np.log(v[i]) - np.log(v[i - 1])))), ""
    return float(ns_[-1]), "above"


def lang_other16(Lg):
    """words needed for RMSE <= 0.1 nats on the 16 word lists outside the development and test sets"""
    LN = {l: {c: n_needed(g, c) for c in (OURS, "Unseen", "NSB")} for l, g in Lg.groupby("data")}
    other = [l for l in sorted(LN) if l not in DEV_TEST_LANGS]
    oo = np.array([LN[l][OURS][0] for l in other]); uu = np.array([LN[l]["Unseen"][0] for l in other]); q = uu / oo
    whole = lambda x: int(np.round(x)); two = lambda x: float(np.round(x, 2))
    return {"ours_median": whole(np.median(oo)), "ours_range": [whole(oo.min()), whole(oo.max())], "unseen_median": whole(np.median(uu)),
            "ratio_median": two(np.median(q)), "ratio_range": [two(q.min()), two(q.max())], "nsb_reached": int(sum(LN[l]["NSB"][1] != "above" for l in other))}


# ---------- checks of the classical estimators ----------
def simulated_checks():
    """NSB given the true K on symmetric Dirichlet distributions and Unseen on uniform distributions"""
    rng = np.random.default_rng(777); rows = []
    for t in range(300):
        K = int(np.exp(rng.uniform(np.log(50), np.log(20000)))); a = np.exp(rng.uniform(np.log(0.05), np.log(2))); p = rng.dirichlet(np.full(K, a)); p = p[p > 0]
        H = core.true_H(p); n = int(np.exp(rng.uniform(np.log(100), np.log(10000)))); c = rng.multinomial(n, p); c = c[c > 0]; v, m = core.fingerprint(c)
        rows.append(dict(H=H, nsbK=ENT.h_nsb(v, m, n, K), cwj=ENT.h_cwj(v, m, n)))
    NB = pd.DataFrame(rows); e = NB[["nsbK", "cwj"]].sub(NB["H"], axis=0)
    rng = np.random.default_rng(778); rows = []
    for t in range(120):
        K = int(np.exp(rng.uniform(np.log(1000), np.log(100000)))); n = int(K * np.exp(rng.uniform(np.log(0.1), np.log(2))))
        p = np.full(K, 1.0 / K); c = rng.multinomial(n, p); c = c[c > 0]; v, m = core.fingerprint(c)
        rows.append(dict(H=np.log(K), unseen=ENT.h_unseen(v, m, n), cwj=ENT.h_cwj(v, m, n)))
    UU = pd.DataFrame(rows); u = UU[["unseen", "cwj"]].sub(UU["H"], axis=0)
    r3 = lambda x: round(float(x), 3)
    return {"nsb_dirichlet": {"bias": r3(e["nsbK"].mean()), "rmse": r3(np.sqrt((e["nsbK"] ** 2).mean())), "cwj_rmse": r3(np.sqrt((e["cwj"] ** 2).mean()))},
            "unseen_uniform": {"bias": r3(u["unseen"].mean()), "rmse": r3(np.sqrt((u["unseen"] ** 2).mean())), "cwj_rmse": r3(np.sqrt((u["cwj"] ** 2).mean()))}}


def raw_negative(ens, F, E):
    """samples whose uncorrected estimate m + delta is negative, before the clip at zero"""
    raw = np.mean([np.median(E[:, mm.centre], axis=1) + mm.reg.predict(mm._X(F, E)[0]) for mm in ens.members], 0); return int((raw < 0).sum())


def retrain_runs():
    """retrain.py: one file for all variants, or one per part; entries of later files replace those of the same key"""
    out = {}
    for w in ("all", "abl", "prior"):
        f = f"{WORK}/robustness_retrain_{w}.pkl"
        if os.path.exists(f): out.update(pickle.load(open(f, "rb")))
    return {"|".join(map(str, k)): v for k, v in out.items()}


def native(o):
    if isinstance(o, dict): return {(k.item() if isinstance(k, np.generic) else k): native(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [native(v) for v in o]
    return o.item() if isinstance(o, np.generic) else o


def summarize():
    P = predictions(); RFC = confirmation_predictions(); Lg = language_predictions()
    Pt = P[P["set"] == "test_iid"]; Pd = P[P["set"] == "dev_iid"]
    Ps = P[P["set"] == "test_stream"].reset_index(drop=True); Pw = Ps[Ps["mode"] == "contiguous window"].reset_index(drop=True)
    Rr = P[(P["set"] == "test_stream") & (P["mode"] == "random tokens")]
    z, Mt = load_eval("test_iid"); zf, Mf = load_eval("confirmation"); zs, Ms = load_eval("test_stream")
    assert Pt[["data", "n", "rep"]].reset_index(drop=True).equals(Mt[["data", "n", "rep"]].reset_index(drop=True))
    assert RFC[["data", "n", "rep"]].reset_index(drop=True).equals(Mf[["data", "n", "rep"]].reset_index(drop=True))
    assert Ps[["data", "mode", "n", "rep"]].equals(Ms[["data", "mode", "n", "rep"]].reset_index(drop=True))
    cw = (Ms["mode"] == "contiguous window").values
    Rt = with_pairs(Pt, z["F"]); Rf = with_pairs(RFC, zf["F"]); Rw = with_pairs(Ps[cw], zs["F"][cw])
    S = {}
    # Supplementary Table 32 and the shares of samples without a repeated category
    S["ident_test"] = ident(Pt, z["F"], CMP); S["ident_conf"] = ident(RFC, zf["F"], CMP)
    S["singleton_share_test_by_n"] = Rt.groupby("n")["singleton_only"].mean().to_dict()
    S["singleton_share_test_by_data"] = Rt.groupby("data")["singleton_only"].mean().to_dict()
    # Supplementary Table 33
    S["loo"] = {"test_unseen": loo(Rt, OURS, "Unseen (VV)"), "test_nsb": loo(Rt, OURS, "NSB (oracle K)"), "win_cwj": loo(Rw, OURS, "CWJ"), "win_nsb": loo(Rw, OURS, "NSB (oracle K)"),
                "conf_cs": loo(Rf, OURS, "Chao–Shen"), "rand_unseen": loo(Rr, OURS, "Unseen (VV)")}
    # Supplementary Table 34 and the mean rank
    WR = {"test i.i.d.": Pt, "test windows": Rw, "test random order": Rr, "confirmation": RFC}
    S["winrate"] = {s: {b: winrate(R, OURS, b) for b in WEST} for s, R in WR.items()}
    S["cells"] = {s: {b: list(cells(R, OURS, b)) for b in WEST} for s, R in WR.items()}
    S["rank"] = {s: float(FE.mean_rank(R, [OURS] + AN.BASELINES)[OURS]) for s, R in WR.items()}
    # Supplementary Table 35, upper block
    C = pd.concat([cellr(Rt), cellr(Rf)]); u = C.lr < 0
    S["sibling"] = {"sib_under": float(np.sqrt((C[C.sib & u]["o"] ** 2).sum() / (C[C.sib & u]["best"] ** 2).sum())), "sib_cells": int((C.sib & u).sum()),
                    "nonsib_under": float(np.sqrt((C[~C.sib & u]["o"] ** 2).sum() / (C[~C.sib & u]["best"] ** 2).sum())), "nonsib_cells": int((~C.sib & u).sum())}
    # Supplementary Table 36: the two modes, the selection rule (stream mode when the largest absolute order z-score exceeds 3) and shuffled windows
    modes = {}
    for nm, R in (("test i.i.d.", Pt), ("test random order", Rr), ("test windows", Pw), ("development i.i.d.", Pd),
                  ("development random order", P[(P["set"] == "dev_stream") & (P["mode"] == "random tokens")]), ("development windows", P[(P["set"] == "dev_stream") & (P["mode"] == "contiguous window")])):
        a3 = np.where(R["zmax"] > 3, R["stream"], R["exch"])
        modes[nm] = dict(iid=rmse(R["exch"] - R["H"]), stream=rmse(R["stream"] - R["H"]), auto=rmse(a3 - R["H"]), bias_stream=float((R["stream"] - R["H"]).mean()), share_stream=float((R["zmax"] > 3).mean()))
    S["modes"] = modes
    S["mode_perdata_test"] = Pt.groupby("data").apply(lambda g: {"iid": rmse(g["exch"] - g["H"]), "stream": rmse(g["stream"] - g["H"])}).to_dict()
    W = pickle.load(open(f"{WORK}/robustness_regen_win.pkl", "rb")); Wd = pd.DataFrame([{k: v for k, v in r.items() if k not in ("F", "Fs")} for r in W])
    assert Wd[["data", "n", "rep"]].equals(Pw[["data", "n", "rep"]])
    Fst, Est = zs["F"][cw], MD.clean_E(zs["E"][cw]); Fsh = np.array([r["Fs"] for r in W])
    p_orig = FM["STRM"].predict(Fst, Est); p_shuf = FM["STRM"].predict(Fsh, Est)
    d = pd.DataFrame({"n": Pw["n"], "o": p_orig - Pw["H"], "s": p_shuf - Pw["H"], "i": Pw["exch"] - Pw["H"]})
    S["shuffle"] = {"orig": rmse(p_orig - Pw["H"]), "shuffled": rmse(p_shuf - Pw["H"]), "iid": rmse(Pw["exch"] - Pw["H"]), "mean_drop": float((p_orig - p_shuf).mean()),
                    "by_n": d.groupby("n").apply(lambda g: {"orig": rmse(g.o), "shuffled": rmse(g.s), "iid": rmse(g.i), "bias_o": float(g.o.mean()), "bias_s": float(g.s.mean())}).to_dict()}
    # Supplementary Table 37 and the reference entropy of the token streams (Miller-Madow corrected or plug-in), at three decimals
    SS = corpus(); ts = {}
    for key, mode, best in (("windows", "contiguous window", "CWJ"), ("random", "random tokens", "Unseen (VV)")):
        R = P[(P["set"] == "test_stream") & (P["mode"] == mode)].copy(); R["H2"] = R["H"] - SS.loc[R["data"], "mm"].values
        ts[key] = [round(rmse(R[OURS] - R["H"]), 3), round(rmse(R[best] - R["H"]), 3), round(rmse(R[OURS] - R["H2"]), 3), round(rmse(R[best] - R["H2"]), 3)]
    S["target_sens"] = ts
    S["corpus"] = SS.reset_index().to_dict("list")
    # Supplementary Table 38
    Rk = Pt.copy(); Rk["K+"] = predK(z["F"], MD.clean_E(z["E"]), Rk["K"].values); Rk["logK"] = np.log(Rk["K"])
    Rc = RFC.copy(); Rc["logA"] = np.log(Rc["A"])
    S["logK"] = {"test": {"ours+K": rmse(Rk["K+"] - Rk["H"]), "NSB": rmse(Rk["NSB (oracle K)"] - Rk["H"]), "logK": rmse(Rk["logK"] - Rk["H"])},
                 "conf": {"ours+K": rmse(Rc[OURS + "+K"] - Rc["H"]), "NSB-A": rmse(Rc["NSB (alphabet K)"] - Rc["H"]), "logA": rmse(Rc["logA"] - Rc["H"])},
                 "test_perdata": Rk.groupby("data").apply(lambda g: {"ours+K": rmse(g["K+"] - g["H"]), "NSB": rmse(g["NSB (oracle K)"] - g["H"]), "logK": rmse(g["logK"] - g["H"])}).to_dict()}
    # Supplementary Table 35, lower block: held-out simulated i.i.d. tasks by log10(n/e^H) (count, then RMSE of Fingerprint-PFN, Chao-Shen, CWJ and Unseen)
    FH, EH, HH, MH = MD.load_pool(("holdout",)); iidH = (MH["mode"] == "iid").values
    yH = HH[iidH]; lr = np.log10(MH[iidH]["n"].values / np.exp(yH)); pH = FM["EXCH"].predict(FH[iidH], EH[iidH]); EHi = EH[iidH]
    S["heldout_extra"] = {key: [int(m.sum()), rmse(pH[m] - yH[m])] + [rmse(EHi[m, MD.IB[b]] - yH[m]) for b in ("Chao-Shen", "Chao-Wang-Jost", "VV unseen")]
                          for key, m in (("all", np.ones_like(lr, bool)), ("below-3", lr < -3), ("above3", lr > 3))}
    C2 = cellr(Rt); gt = C2[(C2["lr"] >= -2) & (C2["lr"] < np.log10(0.3))]
    S["midband"] = {"test_cells": len(gt), "test_ratio_cwj": float(np.sqrt((gt.o ** 2).sum() / (gt.c ** 2).sum())), "test_ratio_unseen": float(np.sqrt((gt.o ** 2).sum() / (gt.u ** 2).sum())),
                    "test_wins_cwj": int((gt.o < gt.c).sum()), "test_wins_unseen": int((gt.o < gt.u).sum())}
    # Supplementary Table 39 and the word lists outside the development and test sets
    Hs = Lg.groupby("data")["H"].first(); pw = np.abs((Hs.values[:, None] - Hs.values[None, :])[np.triu_indices(len(Hs), 1)])
    S["lang_cmp"] = {"spurious": {f"{a}-{b}": spurious(Lg, a, b) for a, b in ((100, 1000), (200, 2000), (500, 5000), (1000, 10000), (2000, 20000))},
                     "wrong_sign": {f"{a}-{b}": wrong_sign(Lg, Hs, a, b) for a, b in ((200, 2000), (500, 5000), (1000, 10000))},
                     "pairdiff": {n: pairdiff(Lg, n) for n in (200, 500, 1000, 2000)}, "H_sd": float(Hs.std()), "H_median_pairdiff": float(np.median(pw))}
    S["lang_new16"] = lang_other16(Lg)
    # checks of the classical estimators and of the clip at zero
    chk = simulated_checks()
    Et = MD.clean_E(z["E"])
    chk["unseen_undefined"] = int(sum((~np.isfinite(load_eval(s)[0]["E"][:, MD.IB["VV unseen"]])).sum() for s in ("test_iid", "test_stream", "confirmation", "dev_iid", "dev_stream")))
    chk["clip_active"] = raw_negative(FM["EXCH"], z["F"], Et) + raw_negative(FM["STRM"], Fst, Est)
    g = Rt[Rt["pairs"] >= 1]; chk["pym_rmse_pairs_ge1"] = round(rmse(g["PYM"] - g["H"]), 3)
    S["checks"] = chk
    # perturbed samples, redrawn random features and NSB with a large K (test i.i.d. samples regenerated by regenerate.py)
    Rg = pickle.load(open(f"{WORK}/robustness_regen_iid.pkl", "rb")); Gd = pd.DataFrame([{k: v for k, v in r.items() if k in ("data", "n", "rep", "H", "nsb_big", "n_del")} for r in Rg])
    assert Gd[["data", "n", "rep"]].equals(Pt[["data", "n", "rep"]].reset_index(drop=True))
    H_ = Pt["H"].values
    preds = np.array([FM["EXCH"].predict(np.array([r["red"][j] for r in Rg]), Et) for j in range(len(Rg[0]["red"]))])
    sd = preds.std(0, ddof=1); avg = np.r_[[Pt[OURS].values], preds].mean(0)
    Fa = np.array([r["Fa"] for r in Rg]); Ea = MD.clean_E(np.array([r["Ea"] for r in Rg]))
    okd = np.array([r["Fd"] is not None for r in Rg]); Fd = np.array([r["Fd"] for r in Rg if r["Fd"] is not None]); Ed = MD.clean_E(np.array([r["Ed"] for r in Rg if r["Fd"] is not None]))
    cols = {"Chao-Shen": MD.IB["Chao-Shen"], "CWJ": MD.IB["Chao-Wang-Jost"], "Unseen": MD.IB["VV unseen"], "NSB Chao1": MD.IB["NSB (Chao1 K)"], "PYM": MD.IB["PYM"]}
    def rep(p, Ex, Hx):
        out = {"ours": rmse(p - Hx)}; out.update({k: rmse(Ex[:, i] - Hx) for k, i in cols.items()}); return out
    S["perturb"] = {"clean": rep(Pt[OURS].values, Et, H_), "add1pct": rep(FM["EXCH"].predict(Fa, Ea), Ea, H_), "del_singletons": rep(FM["EXCH"].predict(Fd, Ed), Ed, H_[okd]),
                    "clean_same_as_del": rep(Pt[OURS].values[okd], Et[okd], H_[okd]), "n_del_samples": int(okd.sum())}
    S["redraw"] = {"sd_median": float(np.median(sd)), "sd_by_n": pd.Series(sd).groupby(Pt["n"].values).median().to_dict(), "rmse_each": [rmse(p - H_) for p in preds], "rmse_avg6": rmse(avg - H_)}
    S["nsb_big"] = {"K": 1e7, "rmse": rmse(Gd["nsb_big"] - H_), "by_n": pd.Series((Gd["nsb_big"] - H_).values).groupby(Pt["n"].values).apply(rmse).to_dict()}
    # Supplementary Table 40: NSB with a fixed K (nsb_fixed_k.py)
    nk = pickle.load(open(f"{WORK}/robustness_nsbK.pkl", "rb")); df = pd.DataFrame(nk["rows"]); out = []
    refs = {"test_iid": Pt, "windows": Ps[Ps["mode"] == "contiguous window"], "conf": RFC}
    for s, ref in refs.items():
        m = df[df.set == s].merge(ref[["data", "n", "rep", "H", OURS, "NSB (Chao1 K)"]], on=["data", "n", "rep"], suffixes=("", "_r"))
        assert len(m) == (df.set == s).sum() and float(np.abs(m.H - m.H_r).max()) == 0.0
        nsb = np.vstack(m.nsb.values)
        for j, K in enumerate(nk["KS"]): out.append(dict(set=s, K=K, rmse=float(np.sqrt(((nsb[:, j] - m.H) ** 2).mean())), bias=float((nsb[:, j] - m.H).mean())))
        out.append(dict(set=s, K="ours", rmse=float(np.sqrt(((m[OURS] - m.H) ** 2).mean()))))
        out.append(dict(set=s, K="Chao1", rmse=float(np.sqrt(((m["NSB (Chao1 K)"] - m.H) ** 2).mean()))))
    S["nsbK_grid"] = pd.DataFrame(out).to_dict("records")
    # Supplementary Table 41: three models per input group and models on changed task priors (retrain.py)
    S["retrain"] = retrain_runs()
    # samples larger than any training sample (large_n.py)
    LG = pickle.load(open(f"{WORK}/robustness_largen.pkl", "rb")); full = [r for r in LG if r["kind"] == "full"]
    Ff = np.vstack([r["F"] for r in full]); Ef = MD.clean_E(np.vstack([r["E"] for r in full])); pred = FM["EXCH"].predict(Ff, Ef)
    LGN = pd.DataFrame([dict(data=r["data"], n=r["n"], e_ours=pred[i] - r["H"], e_unseen=Ef[i, MD.IB["VV unseen"]] - r["H"], e_cwj=Ef[i, MD.IB["Chao-Wang-Jost"]] - r["H"], e_nsb=r["nsbK"] - r["H"]) for i, r in enumerate(full)])
    U = pd.DataFrame([r for r in LG if r["kind"] == "unseen"]); U["e"] = U.unseen - U.H
    S["largen"] = {"rmse": LGN.groupby("n")[["e_ours", "e_unseen", "e_cwj", "e_nsb"]].agg(lambda e: float(np.sqrt((e ** 2).mean()))).to_dict(),
                   "unseen20": U.groupby("n").e.apply(lambda e: float(np.sqrt((e ** 2).mean()))).to_dict()}
    # Supplementary Table 33, last row, and the bootstrap over sources
    Pi = Pt.copy(); Pi["src"] = Pi["data"].map(SOURCE)
    S["boot_source"] = [float(x) for x in AN.boot_ratio(Pi, OURS, "Unseen (VV)", cluster="src")]
    S["boot_data"] = [float(x) for x in AN.boot_ratio(Pi, OURS, "Unseen (VV)", cluster="data")]
    rm2 = lambda R, c: np.sqrt(((R[c] - R.H) ** 2).mean())
    S["loo_source"] = {g: float(rm2(Pi[Pi.src != g], OURS) / rm2(Pi[Pi.src != g], "Unseen (VV)")) for g in sorted(set(SOURCE.values()))}
    return S


if __name__ == "__main__":
    miss = missing_inputs()
    if miss: sys.exit(f"missing in {WORK}: " + ", ".join(miss))
    dst = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "results.json")
    json.dump(native(summarize()), open(dst, "w")); print("written", dst)
