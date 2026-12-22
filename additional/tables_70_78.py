"""Print Supplementary Tables 70-78 as LaTeX from the files in results/.
Usage: python tables_70_78.py"""

import sys, pathlib, pickle, numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import RESULTS

R = pathlib.Path(RESULTS)
PROPOSED, WINDOW, NSBT, NS = (
    "Fingerprint-PFN",
    "contiguous window",
    "NSB (true K)",
    (100, 300, 1000, 3000, 10000, 30000),
)
CLASSICAL = [
    "Plug-in",
    "Miller–Madow",
    "Jackknife",
    "Chao–Shen",
    "Grassberger",
    "James–Stein",
    "Zhang",
    "CWJ",
    "NSB (Chao1 K)",
    "PYM",
    "JVHW",
    "Unseen",
]
NAME = {
    "Unseen": "Unseen",
    "Chao–Shen": "Chao--Shen",
    "Miller–Madow": "Miller--Madow",
    "James–Stein": "James--Stein",
    NSBT: "NSB, true $K$",
    "NSB (Chao1 K)": "NSB, Chao1 $K$",
}
nm = lambda e: NAME.get(e, e)
f3 = lambda x: "%.3f" % x
num = lambda n: f"{int(n):,}" if n < 1000 else f"{int(n):,}".replace(",", "{,}")
row = lambda *c: " & ".join(str(x) for x in c) + " \\\\"


def e(g, c):
    d = (g[c] - g["H"]).to_numpy(float)
    return float(np.sqrt(np.mean(d[np.isfinite(d)] ** 2)))


best = lambda g: min(CLASSICAL, key=lambda c: e(g, c))
bestcell = lambda g: f"{nm(best(g))}, {f3(e(g, best(g)))}"
share = lambda g, lo, hi: "%.0f\\%% (%.2f)" % (
    100 * ((g[lo] <= g["H"]) & (g["H"] <= g[hi])).mean(),
    (g[hi] - g[lo]).median(),
)
S = pd.read_pickle(R / "estimates_streams.pkl")
D = pd.read_pickle(R / "estimates_tables.pkl")
V = pd.read_pickle(R / "library_variation.pkl")
Z = pd.read_pickle(R / "zipf_mandelbrot_sizes.pkl")
Q = pickle.load(open(R / "equal_coverage.pkl", "rb"))
U = pd.read_pickle(R / "natural_units.pkl")
W = S[S["mode"] == WINDOW]
T = []


def table(label, caption, spec, head, rows, size="small"):
    T.append(
        "\\begin{table}[!htbp]\n\\centering\n\\caption{%s}\n\\label{%s}\n\\%s\n\\setlength{\\tabcolsep}{4pt}\n\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}{%s}\n\\toprule\n%s\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n\\FloatBarrier\n"
        % (caption, label, size, spec, head, "\n".join(rows))
    )


def pairs(G, c, a, b, keep=None):
    """RMSE of the difference between two sources and share of reversed pairs in per cent, over all pairs and both assignments of the two sizes."""
    H = G.groupby("data")["H"].first()
    A, B = [{d: g[c].values for d, g in G[G["n"] == n].groupby("data")} for n in (a, b)]
    q, bad = [], []
    for hi in H.index:
        for lo in H.index:
            if H[hi] > H[lo] and (keep is None or keep(hi, lo)):
                for x, y in ((A, B), (B, A)):
                    d = x[hi][:, None] - y[lo][None]
                    q.append(((d - H[hi] + H[lo]) ** 2).mean())
                    bad.append((d < 0).mean())
    return float(np.sqrt(np.mean(q))), 100 * float(np.mean(bad))


# ---- 70: windows of different length
SZ = ((100, 1000), (300, 3000), (1000, 10000), (3000, 30000))
SE = tuple((n, n) for n in (300, 1000, 3000, 10000))
C = [PROPOSED, "Plug-in", "Unseen", "CWJ", "Chao–Shen", "PYM", "JVHW", NSBT]
prose = W["data"].str.contains("Austen|Bryant|Edgeworth|Parliament|Reuters|reviews|Brown")
assert W[prose]["data"].nunique() == 11
PROSE = set(W[prose]["data"])
between = lambda x, y: (x in PROSE) != (y in PROSE)
P = {(c, a, b): pairs(W, c, a, b) for c in CLASSICAL + [PROPOSED, NSBT] for a, b in SZ + SE}
rows = []
for j, lab in ((0, "RMSE of the difference (nats), all pairs"), (1, "Share in reversed order, all pairs")):
    rows += (["\\midrule"] if j else []) + ["\\multicolumn{9}{l}{\\textit{%s}}\\\\" % lab]
    for c in C:
        rows.append(row(nm(c), *[f3(P[(c, a, b)][j]) if j == 0 else "%.1f\\%%" % P[(c, a, b)][j] for a, b in SZ + SE]))
for lab, g, keep in (
    ("one corpus of prose and one other corpus", W, between),
    ("two corpora of prose", W[prose], None),
    ("two other corpora", W[~prose], None),
):
    rows += ["\\midrule", "\\multicolumn{9}{l}{\\textit{Share in reversed order, %s}}\\\\" % lab]
    for c in (PROPOSED, "Unseen", "CWJ", "Chao–Shen", "PYM"):
        rows.append(row(nm(c), *["%.1f\\%%" % pairs(g, c, a, b, keep)[1] for a, b in SZ + SE]))
table(
    "tab:s_window_pairs",
    "\\textbf{Windows of different length.} Differences between the entropies of two sources, each sampled by a contiguous window, over all pairs of 23 sources and both assignments of the two lengths to a pair. The sources are the nine test corpora, the 11 corpora of the second confirmation set and the three corpora of Supplementary Table~69. Eleven of the sources are prose, and the other 12 are source code, genomes or proteins. The last three blocks separate the pairs by the kinds of the two sources.",
    "lrrrrrrrr",
    " & \\multicolumn{4}{c}{Different length} & \\multicolumn{4}{c}{Equal length} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nShorter window & 100 & 300 & 1,000 & 3,000 & 300 & 1,000 & 3,000 & 10,000 \\\\\nLonger window & 1,000 & 3,000 & 10,000 & 30,000 & 300 & 1,000 & 3,000 & 10,000 \\\\",
    rows,
    size="footnotesize",
)

# ---- 71: simulated streams with weak bursts
rows = []
for g, lab in (
    (W[prose], "Windows of 11 prose corpora"),
    (W[~prose], "Windows of 12 corpora of code, genomes and proteins"),
):
    rows += (["\\midrule"] if rows else []) + ["\\multicolumn{8}{l}{\\textit{%s}}\\\\" % lab]
    for c, l in (
        (PROPOSED, PROPOSED),
        ("with weak bursts", "Fingerprint-PFN with weakly bursty streams"),
        ("PYM", "PYM"),
        ("CWJ", "CWJ"),
        ("Unseen", "Unseen"),
    ):
        rows.append(row(l, *[f3(e(g[g["n"] == n], c)) for n in NS], f3(e(g, c))))
table(
    "tab:s_weak",
    "\\textbf{Simulated streams with weak bursts.} RMSE in nats on contiguous windows by window length. The second row of each block gives the stream mode trained on all tasks of the task prior and on 12,000 further multi-scale streams of 1,000 to 30,000 tokens, in which 60 to 98\\% of the tokens come from the global distribution and no tokens are copied. The other rows give three classical estimators.",
    "lrrrrrrr",
    " & \\multicolumn{6}{c}{Window length $n$} & \\\\\n\\cmidrule(lr){2-7}\nEstimator & 100 & 300 & 1,000 & 3,000 & 10,000 & 30,000 & All \\\\",
    rows,
)

# ---- 72: thinning features and samples without repeated categories
SETS = (
    ("heldout", "Held-out simulated tasks"),
    ("test_iid", "Test, i.i.d."),
    ("confirmation", "Confirmation, i.i.d."),
    ("second_iid", "Second confirmation, i.i.d."),
)
G4 = [D[D["set"] == st] for st, _ in SETS]
rows = []
INP = (
    ("one thinning", "One random thinning (main analysis)"),
    ("expected thinning", "Expected thinning"),
    ("without draws", "Expected thinning, curve for samples without repeats"),
    ("without thinning", "Without thinning features"),
    ("classical only", "Classical estimates only"),
)
for lab, sel in (
    ("All samples", lambda g: g),
    ("Samples with at least one repeated category", lambda g: g[g["repeats"].astype(bool)]),
    ("Samples in which every category occurs once", lambda g: g[~g["repeats"].astype(bool)]),
):
    g4 = [sel(g) for g in G4]
    rows += (["\\midrule"] if rows else []) + [
        "\\multicolumn{5}{l}{\\textit{%s}}\\\\" % lab,
        row("Number of samples", *[num(len(g)) for g in g4]),
    ]
    for c, l in INP:
        rows.append(row(l, *[f3(e(g, c)) for g in g4]))
    rows.append(row("Best classical estimator", "", *[bestcell(g) for g in g4[1:]]))
table(
    "tab:s_expected",
    "\\textbf{Thinning features and samples without repeated categories.} RMSE in nats of the i.i.d.\\ mode with different inputs, for all samples and separately for samples with and without repeated categories. Expected thinning replaces the thinning features by the expected entropy and the expected number of categories over all random thinnings. The curve gives the mean entropy of the simulated samples in which every category occurs once as a quadratic function of $\\log n$ and replaces the output of the trees for such samples, whose counts depend only on $n$. The third row uses no random draws. All models average four regressors.",
    "lrrrr",
    "Inputs & Simulated tasks & Test & Confirmation & Second confirmation \\\\",
    rows,
)

# ---- 73: task prior with few categories
few = lambda st: D[(D["set"] == st) & (D["K"].astype(float) <= 20000)]
G5 = [few(st) for st in ("test_iid", "confirmation", "second_iid", "communities", "repertoires")]
rows = [row("Distributions", 3, 4, 2, 26, 12), row("Samples", *[num(len(g)) for g in G5])]
for lab, sel in (
    ("RMSE, all samples", lambda g: g),
    ("RMSE, $n\\le300$", lambda g: g[g["n"] <= 300]),
    ("RMSE, $n\\ge1{,}000$", lambda g: g[g["n"] >= 1000]),
):
    g5 = [sel(g) for g in G5]
    rows += ["\\midrule", "\\multicolumn{6}{l}{\\textit{%s}}\\\\" % lab]
    for c, l in (
        (PROPOSED, "Fingerprint-PFN, full task prior"),
        ("few categories", "Fingerprint-PFN, restricted task prior"),
        ("NSB, few categories", "NSB, averaged over $K\\le20{,}000$"),
    ):
        rows.append(row(l, *[f3(e(g, c)) for g in g5]))
    rows.append(row("Best classical estimator", *[bestcell(g) for g in g5]))
rows += [
    "\\midrule",
    "\\multicolumn{6}{l}{\\textit{Coverage of the 90\\% intervals (median width in nats)}}\\\\",
    row("Full task prior", *[share(g, "interval low", "interval high") for g in G5]),
    row("Restricted task prior", *[share(g, "few low", "few high") for g in G5]),
]
table(
    "tab:s_few",
    "\\textbf{Training on distributions with few categories.} RMSE in nats and coverage of the 90\\% intervals on the i.i.d.\\ distributions with at most 20,000 categories. The restricted task prior contains the 30,534 i.i.d.\\ tasks whose distributions have at most 20,000 categories. NSB is averaged over numbers of categories $K$ of up to 20,000 with the weights of Supplementary Table~56. The best classical estimator is the most accurate of the 12 that use only the sample.",
    "lrrrrr",
    " & Test set & Confirmation & Second confirmation & Communities & Repertoires \\\\",
    rows,
    size="footnotesize",
)

# ---- 74: unseen part and variation between libraries
rows = []
for d, k, sd, lab in (
    ("unseen", "communities", 0.0, "Communities, unseen taxa"),
    ("unseen", "repertoires", 0.0, "Repertoires, unseen receptors"),
    ("variable", "communities", 0.25, "Communities, variation 0.25"),
    ("variable", "communities", 0.5, "Communities, variation 0.5"),
    ("variable", "communities", 1.0, "Communities, variation 1"),
):
    g = V[(V["design"] == d) & (V["kind"] == k) & (V["sd"] == sd)]
    lo, hi = g[g["n"] <= 1000], g[g["n"] >= 3000]
    rows.append(
        row(
            lab,
            num(len(g)),
            f3(e(g, PROPOSED)),
            bestcell(g),
            f3(e(g, NSBT)),
            share(g, "interval low", "interval high"),
            f3(e(lo, PROPOSED)),
            bestcell(lo),
            f3(e(hi, PROPOSED)),
            bestcell(hi),
        )
    )
table(
    "tab:s_variation",
    "\\textbf{Unseen categories and variation between libraries.} RMSE in nats for the 26 microbial communities and the 12 T-cell receptor repertoires. In the first two rows, the unseen categories of each community or repertoire are estimated by the method of Chao, Wang and Jost and added to the distribution before the samples are taken. In the other rows, the taxon frequencies are multiplied for each sample by independent log-normal factors with the given standard deviation of the logarithm, and the target remains the entropy of the community. The coverage refers to the 90\\% intervals of Fingerprint-PFN, with their median width in nats in parentheses.",
    "lrrlrrrlrl",
    " & & \\multicolumn{4}{c}{All samples} & \\multicolumn{2}{c}{$n\\le1{,}000$} & \\multicolumn{2}{c}{$n\\ge3{,}000$} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\nDistributions & $N$ & FP-PFN & Best classical & NSB, true $K$ & Coverage & FP-PFN & Best classical & FP-PFN & Best classical \\\\",
    rows,
    size="footnotesize",
)

# ---- 75: equal size and equal coverage
L = pd.read_pickle(R / "predictions_languages.pkl")
G = {"lang": L, "communities": U[U["set"] == "communities"], "repertoires": U[U["set"] == "repertoires"]}
rows = []
for st, lab in (
    ("lang", "Word lists of 23 languages"),
    ("communities", "26 microbial communities"),
    ("repertoires", "12 T-cell receptor repertoires"),
):
    rows += (["\\midrule"] if rows else []) + ["\\multicolumn{10}{l}{\\textit{%s}}\\\\" % lab]
    for (k, a, b), v in Q.items():
        if k == st:
            x = [pairs(G[st], c, a, b) for c in (PROPOSED, "CWJ")] + [pairs(G[st], "Plug-in", a, a), v]
            rows.append(row(num(a), num(b), *[f3(y[0]) for y in x], *["%.1f\\%%" % y[1] for y in x]))
table(
    "tab:s_eqcov",
    "\\textbf{Standardization to equal size and to equal coverage.} Differences between the entropies of two sources with samples of different size, over all pairs and both assignments of the two sizes to a pair. Fingerprint-PFN and CWJ use all observations of both samples. The other two columns give the plug-in entropy after the larger sample is reduced to the size of the smaller one, and the expected plug-in entropy after both samples are rarefied to the lower of their two estimated coverages\\cite{chao2014}. All differences are compared with the difference between the entropies of the two full distributions.",
    "rrrrrrrrrr",
    "\\multicolumn{2}{c}{Sample size} & \\multicolumn{4}{c}{RMSE of the difference (nats)} & \\multicolumn{4}{c}{Pairs in reversed order} \\\\\n\\cmidrule(lr){1-2}\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\nSmaller & Larger & Fingerprint-PFN & CWJ & Equal size & Equal coverage & Fingerprint-PFN & CWJ & Equal size & Equal coverage \\\\",
    rows,
    size="footnotesize",
)

# ---- 76: Zipf-Mandelbrot laws at three sample sizes
rows = []
for n, g in Z.groupby("n"):
    rows.append(
        row(
            num(n),
            num(len(g)),
            f3(e(g, "full prior")),
            f3(e(g, "without Zipf-Mandelbrot")),
            f3(e(g, "without power laws")),
            bestcell(g),
            f3(e(g, NSBT)),
        )
    )
table(
    "tab:s_zipf_sizes",
    "\\textbf{Zipf--Mandelbrot laws at three sample sizes.} RMSE in nats over the grid of exponents and undersampling ratios of Figure~3(a) of the main text. The first model is the i.i.d.\\ mode. The second is trained without the Zipf--Mandelbrot family, and the third without all four families with power-law tails, namely Zipf--Mandelbrot, Pareto, Pitman--Yor and the power law with exponential cut-off. Mixtures that contain an omitted family are omitted as well.",
    "rrrrrlr",
    " & & \\multicolumn{3}{c}{Fingerprint-PFN, by training families} & & \\\\\n\\cmidrule(lr){3-5}\n$n$ & Samples & All & No Zipf--Mandelbrot & No power laws & Best classical, RMSE & NSB, true $K$ \\\\",
    rows,
)

# ---- 77: learners
rows = []
SS = {
    "Test, windows": W[W["set"] == "test_stream"],
    "Second confirmation, windows": W[W["set"] == "second_stream"],
    "Large corpora, windows": W[W["set"] == "corpora"],
}
for k, g in SS.items():
    lo, hi = g[g["n"] <= 3000], g[g["n"] >= 10000]
    rows.append(
        row(
            k,
            *[f3(e(g, c)) for c in (PROPOSED, "lgbm", "hgb", "mlp", "linear by size")],
            bestcell(g),
            *[f3(e(x, c)) for x in (lo, hi) for c in (PROPOSED, "linear by size")],
        )
    )
rows.append("\\midrule")
for st, lab in SETS[1:]:
    g = D[D["set"] == st]
    lo, hi = g[g["n"] <= 3000], g[g["n"] >= 10000]
    rows.append(
        row(
            lab,
            f3(e(g, PROPOSED)),
            "",
            "",
            "",
            f3(e(g, "linear by size")),
            bestcell(g),
            *[f3(e(x, c)) for x in (lo, hi) for c in (PROPOSED, "linear by size")],
        )
    )
table(
    "tab:s_learners_stream",
    "\\textbf{Learners of the stream mode and regression by sample size.} RMSE in nats of Fingerprint-PFN, of single models with three learners that receive the inputs of the stream mode, and of a ridge regression whose coefficients vary with the logarithm of the sample size and with its square. The regression receives the differences between the classical estimates and the robust center, the robust center and the ratios $f_1/n$ and $f_2/n$, and for windows also the order features. The last columns separate the samples by size.",
    "lrrrrrlrrrr",
    " & & \\multicolumn{3}{c}{Single models} & & & \\multicolumn{2}{c}{$n\\le3{,}000$} & \\multicolumn{2}{c}{$n\\ge10{,}000$} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\nSet & FP-PFN & LightGBM & HistGB & MLP & Linear & Best classical & FP-PFN & Linear & FP-PFN & Linear \\\\",
    rows,
    size="scriptsize",
)

# ---- 78: E. coli k-mers
KM = pd.read_pickle(R / "predictions_kmers.pkl")
C = [PROPOSED, "Fingerprint-PFN+K", NSBT, "Chao–Shen", "CWJ", "Unseen", "JVHW", "PYM"]
rows = []
for n in (1000, 10000):
    rows += (["\\midrule"] if rows else []) + ["\\multicolumn{9}{l}{\\textit{$n=%s$}}\\\\" % num(n)]
    for k, g in KM[KM["n"] == n].groupby("k"):
        rows.append(row(int(k), *[f3(e(g, c)) for c in C]))
table(
    "tab:s_kmer_rmse",
    "\\textbf{RMSE on \\textit{E. coli} genome \\textit{k}-mers.} RMSE in nats over 15 samples of $n$ \\textit{k}-mers for each word length $k$. The samples are the samples of Supplementary Table~31. Fingerprint-PFN+\\textit{K} receives $K=4^{k}$.",
    "rrrrrrrrr",
    "$k$ & Fingerprint-PFN & Fingerprint-PFN+\\textit{K} & NSB, true $K$ & Chao--Shen & CWJ & Unseen & JVHW & PYM \\\\",
    rows,
)

if __name__ == "__main__":
    print("\n".join(T))
