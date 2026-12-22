"""Print Supplementary Tables 55-69 as LaTeX from the files in results/.
Usage: python tables_55_69.py"""

import sys, pathlib, numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import RESULTS

R = pathlib.Path(RESULTS)
PROPOSED, WINDOW = "Fingerprint-PFN", "contiguous window"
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
NSBT = "NSB (true K)"
NAME = {
    "Unseen": "Unseen",
    "Chao–Shen": "Chao--Shen",
    "Miller–Madow": "Miller--Madow",
    "James–Stein": "James--Stein",
    NSBT: "NSB, true $K$",
    "NSB (Chao1 K)": "NSB, Chao1 $K$",
}
nm = lambda e: NAME.get(e, e)
rmse = lambda e: float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
f3 = lambda x: "%.3f" % x
num = lambda n: f"{int(n):,}" if n < 1000 else f"{int(n):,}".replace(",", "{,}")
X = pd.read_pickle(R / "predictions_all_samples.pkl")
U = pd.read_pickle(R / "natural_units.pkl")
w = X["mode"] == WINDOW
SETS = {
    "Test, i.i.d.": X[X["set"] == "test_iid"],
    "Test, windows": X[(X["set"] == "test_stream") & w],
    "Test, random order": X[(X["set"] == "test_stream") & ~w],
    "Confirmation, i.i.d.": X[X["set"] == "confirmation"],
    "Second confirmation, i.i.d.": X[X["set"] == "second_iid"],
    "Second confirmation, windows": X[(X["set"] == "second_stream") & w],
    "Second confirmation, random order": X[(X["set"] == "second_stream") & ~w],
}
T = []


def table(label, caption, spec, head, rows, size="small", tail=True):
    T.append(
        "\\begin{table}[!htbp]\n\\centering\n\\caption{%s}\n\\label{%s}\n\\%s\n\\setlength{\\tabcolsep}{4pt}\n\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}{%s}\n\\toprule\n%s\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n\\FloatBarrier\n"
        % (caption, label, size, spec, head, "\n".join(rows))
    )


row = lambda *c: " & ".join(str(x) for x in c) + " \\\\"
e = lambda g, c: rmse(g[c] - g["H"])
best = lambda g: min(CLASSICAL, key=lambda c: e(g, c))

# ---- 55: rarefaction, both assignments of the sizes
L = pd.read_pickle(R / "predictions_languages.pkl").reset_index(drop=True)
L["rep"] = L.groupby(["data", "n"]).cumcount()
HL = L.groupby("data")["H"].first()


def pairs(c, small, large):
    a, b = [L[L["n"] == n].pivot(index="data", columns="rep", values=c) for n in (small, large)]
    q, bad = [], []
    for hi, lo in ((a, b), (b, a)):
        for x in HL.index:
            for y in HL.index:
                if HL[x] > HL[y]:
                    d = hi.loc[x].values[:, None] - lo.loc[y].values[None, :]
                    bad.append((d < 0).mean())
                    q.append(((d - (HL[x] - HL[y])) ** 2).mean())
    return np.sqrt(np.mean(q)), 100 * np.mean(bad)


C5 = [PROPOSED, "PYM", "Unseen", "CWJ", "Chao–Shen", NSBT, "Plug-in"]
SZ = ((500, 5000), (1000, 10000), (2000, 20000))
rows = []
Q5 = {(c, a, b): pairs(c, a, b) for c in C5 for a, b in SZ + tuple((a, a) for a, _ in SZ)}
for j, lab in ((0, "RMSE of the difference (nats)"), (1, "Share of language pairs in reversed order")):
    rows += (["\\midrule"] if j else []) + ["\\multicolumn{7}{l}{\\textit{%s}}\\\\" % lab]
    for c in C5:
        v = [Q5[(c, a, b)][j] for a, b in SZ] + [Q5[(c, a, a)][j] for a, _ in SZ]
        rows.append(row(nm(c), *[f3(x) if j == 0 else "%.1f\\%%" % x for x in v]))
table(
    "tab:s_rare",
    "\\textbf{Comparison with rarefaction.} Differences between the entropies of two languages with samples of different size, over all pairs of the 23 languages and both assignments of the two sizes to a pair. The left columns use all words of both samples. The right columns use a random sample of the smaller size for both languages, as rarefaction does.",
    "lrrrrrr",
    " & \\multicolumn{3}{c}{Full samples} & \\multicolumn{3}{c}{After rarefaction} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nSmaller sample & 500 & 1,000 & 2,000 & 500 & 1,000 & 2,000 \\\\\nLarger sample & 5,000 & 10,000 & 20,000 & 5,000 & 10,000 & 20,000 \\\\",
    rows,
)

# ---- 56: NSB without knowledge of K
rows = []
for k, g in SETS.items():
    b = best(g)
    o = e(g, PROPOSED)
    rows.append(
        row(
            k,
            f3(o),
            f"{nm(b)}, {f3(e(g, b))}",
            f3(e(g, "NSB (Chao1 K)")),
            f3(e(g, "NSB fixed")),
            f3(e(g, "NSB averaged")),
            f3(e(g, NSBT)),
            "%.2f" % (o / e(g, "NSB fixed")),
            "%.2f" % (o / e(g, "NSB averaged")),
        )
    )
table(
    "tab:s_nsb_all",
    "\\textbf{NSB without the number of categories.} RMSE in nats. The fixed value $K=500{,}000$ gives NSB its lowest RMSE on the held-out simulated tasks, among 14 values between 100 and $10^{8}$. The averaged estimate weights the NSB estimates for 25 values of $K$ by the evidence of the counts and by the distribution of $K$ in the task prior. The last two columns give the ratio of the RMSE of Fingerprint-PFN to the RMSE of each version.",
    "lrlrrrrrr",
    " & & & \\multicolumn{4}{c}{NSB} & \\multicolumn{2}{c}{RMSE ratio to NSB} \\\\\n\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}\nSet & Fingerprint-PFN & Best classical, RMSE & Chao1 $K$ & Fixed $K$ & Averaged & True $K$ & Fixed $K$ & Averaged \\\\",
    rows,
)

# ---- 57: samples with repeated categories
rows = []
for k, g in SETS.items():
    z = g["pairs"] == 0
    g1 = g[~z]
    b = best(g1)
    q = (g[PROPOSED] - g["H"]) ** 2
    rows.append(
        row(
            k,
            num(len(g)),
            int(z.sum()),
            "%.0f\\%%" % (100 * q[z].sum() / q.sum()),
            f3(e(g1, PROPOSED)),
            f"{nm(b)}, {f3(e(g1, b))}",
            "%.2f" % (e(g1, PROPOSED) / e(g1, b)),
            f3(e(g1, "NSB fixed")),
            f3(e(g1, NSBT)),
        )
    )
table(
    "tab:s_repeat",
    "\\textbf{Samples with repeated categories.} Number $N$ of samples in each set, number of samples in which every category occurs once and the share of these samples in the squared error of Fingerprint-PFN. The other columns give the RMSE in nats on the remaining samples, in which at least one category repeats, and the ratio of the RMSE of Fingerprint-PFN to the RMSE of the best classical estimator on these samples.",
    "lrrrrlrrr",
    " & & \\multicolumn{2}{c}{No repeated category} & \\multicolumn{5}{c}{At least one repeated category} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-9}\nSet & $N$ & Samples & Error share & Fingerprint-PFN & Best classical, RMSE & Ratio & NSB, fixed $K$ & NSB, true $K$ \\\\",
    rows,
)

# ---- 58: windows against randomly ordered samples
S = X[X["set"].isin(["test_stream", "second_stream"])]


def design(c, nw, nr):
    a, b = S[(S["mode"] == WINDOW) & (S["n"] == nw)], S[(S["mode"] != WINDOW) & (S["n"] == nr)]
    H = S.groupby("data")["H"].first()
    A, B = {x: g[c].values for x, g in a.groupby("data")}, {x: g[c].values for x, g in b.groupby("data")}
    q, bad = [], []
    for x in H.index:
        for y in H.index:
            if H[x] > H[y]:
                for u in (A[x][:, None] - B[y][None], B[x][:, None] - A[y][None]):
                    q.append(((u - H[x] + H[y]) ** 2).mean())
                    bad.append((u < 0).mean())
    return np.sqrt(np.mean(q)), 100 * np.mean(bad)


C8 = [PROPOSED, "Plug-in", "Unseen", "CWJ", "Chao–Shen", "PYM", "JVHW", NSBT]
SZ8 = [(n, n) for n in (300, 1000, 3000, 10000, 30000)] + [(1000, 10000), (10000, 1000)]
D8 = {(a, b): {c: design(c, a, b) for c in [PROPOSED, NSBT, "NSB fixed"] + CLASSICAL} for a, b in SZ8}
rows = []
for j, lab in ((0, "RMSE of the difference (nats)"), (1, "Share of corpus pairs in reversed order")):
    rows += (["\\midrule"] if j else []) + ["\\multicolumn{10}{l}{\\textit{%s}}\\\\" % lab]
    for a, b in SZ8:
        rows.append(
            row(num(a), num(b), *[f3(D8[(a, b)][c][j]) if j == 0 else "%.1f\\%%" % D8[(a, b)][c][j] for c in C8])
        )
table(
    "tab:s_windows_random",
    "\\textbf{Windows against randomly ordered samples.} Differences between the entropies of two corpora, one sampled by a contiguous window and the other by randomly ordered tokens, over all pairs of the nine test corpora and the 11 corpora of the second confirmation set and over both assignments of the two sampling designs to a pair. Fingerprint-PFN uses the stream mode for the window and the i.i.d.\\ mode for the other sample.",
    "rrrrrrrrrr",
    "\\multicolumn{2}{c}{Tokens} & & & & & & & & \\\\\n\\cmidrule(lr){1-2}\nWindow & Random & Fingerprint-PFN & Plug-in & Unseen & CWJ & Chao--Shen & PYM & JVHW & NSB, true $K$ \\\\",
    rows,
    size="scriptsize",
)

# ---- 59: natural sampling units and complete vocabularies
rows = []
LAB = {
    "languages": "Complete word lists of 23 languages",
    "communities": "26 microbial communities",
    "repertoires": "12 T-cell receptor repertoires",
}


def line(lab, g):
    b = best(g)
    cov = 100 * ((g["interval low"] <= g["H"]) & (g["H"] <= g["interval high"])).mean()
    return row(
        lab,
        num(len(g)),
        f3(e(g, PROPOSED)),
        f"{nm(b)}, {f3(e(g, b))}",
        "%.2f" % (e(g, PROPOSED) / e(g, b)),
        *[f3(e(g, c)) for c in ("Unseen", "CWJ", "PYM", NSBT)],
        "%.0f\\%%" % cov,
    )


for k, lab in LAB.items():
    g = U[U["set"] == k]
    rows.append(line(lab, g))
    rows.append(line("\\quad $n\\le1{,}000$", g[g["n"] <= 1000]))
    rows.append(line("\\quad $n\\ge3{,}000$", g[g["n"] >= 3000]))
rows.append("\\midrule")
G = U[U["set"] == "plots"]
for k in (1, 2, 5, 10, 20):
    g = G[G["data"] == f"{k} plots"]
    rows.append(line(f"{k} forest plot{'s' if k > 1 else ''}, {num(round(g['n'].mean()))} trees", g))
table(
    "tab:s_units",
    "\\textbf{Complete vocabularies and natural sampling units.} RMSE in nats, ratio of the RMSE of Fingerprint-PFN to the RMSE of the best classical estimator and coverage of the 90\\% intervals. Each language, community and repertoire is a distribution of its own, with 12 samples per size for the languages and 10 for the others. The lower block uses all trees of one to 20 randomly chosen one-hectare plots of the BCI forest, with the entropy of all 50 plots as the target and 40 samples per number of plots; the numbers of trees are means.",
    "lrrlrrrrrr",
    "Distributions & $N$ & Fingerprint-PFN & Best classical, RMSE & Ratio & Unseen & CWJ & PYM & NSB, true $K$ & Coverage \\\\",
    rows,
    size="scriptsize",
)

# ---- 60: linear regression and order-aware coverage
rows = []
for k, g in SETS.items():
    lo, hi = g[g["n"] <= 1000], g[g["n"] >= 3000]
    b = best(g)
    rows.append(
        row(
            k,
            f3(e(g, PROPOSED)),
            f3(e(g, "linear")),
            f3(e(g, b)),
            f3(e(lo, PROPOSED)),
            f3(e(lo, "linear")),
            f3(e(hi, PROPOSED)),
            f3(e(hi, "linear")),
            "%.0f\\%%" % (100 * ((g[PROPOSED] - g["H"]).abs() < (g["linear"] - g["H"]).abs()).mean()),
        )
    )
table(
    "tab:s_linear",
    "\\textbf{Linear regression on the same simulated tasks.} RMSE in nats of Fingerprint-PFN and of a ridge regression that predicts $H-m$ from the differences between the 12 classical estimates and the robust center $m$, from $m$ and from $\\log n$. For windows, the regression also receives the order features and is trained on all tasks. The last column gives the share of samples on which Fingerprint-PFN has the smaller absolute error.",
    "lrrrrrrrr",
    " & \\multicolumn{3}{c}{All samples} & \\multicolumn{2}{c}{$n\\le1{,}000$} & \\multicolumn{2}{c}{$n\\ge3{,}000$} & \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\nSet & Fingerprint-PFN & Linear & Best classical & Fingerprint-PFN & Linear & Fingerprint-PFN & Linear & Closer \\\\",
    rows,
)

# ---- 61: coverage between blocks
rows = []
NS = (100, 300, 1000, 3000, 10000, 30000)
for k in ("Test, windows", "Second confirmation, windows"):
    g = SETS[k]
    rows += (["\\midrule"] if rows else []) + ["\\multicolumn{8}{l}{\\textit{%s}}\\\\" % k]
    for c, lab in (
        ("Chao–Shen", "Chao--Shen"),
        ("Chao–Shen, blocks", "Chao--Shen, coverage between blocks"),
        (PROPOSED, PROPOSED),
    ):
        rows.append(row(lab, *[f3(e(g[g["n"] == n], c)) for n in NS], f3(e(g, c))))
table(
    "tab:s_blocks",
    "\\textbf{Coverage estimated between blocks of a window.} RMSE in nats on contiguous windows by window length. The second estimator divides a window into ten blocks of equal length and replaces the coverage in the estimator of Chao and Shen by the share of tokens whose category also occurs in another block, which does not assume independent tokens.",
    "lrrrrrrr",
    " & \\multicolumn{6}{c}{Window length $n$} & \\\\\n\\cmidrule(lr){2-7}\nEstimator & 100 & 300 & 1,000 & 3,000 & 10,000 & 30,000 & All \\\\",
    rows,
)

# ---- 62: intervals
rows = []
z = 1.6448536


def score(lo, hi, H):
    return (hi - lo) + 20 * np.maximum(lo - H, 0) + 20 * np.maximum(H - hi, 0)


I62 = {}
for k in SETS:
    g = SETS[k]
    H = g["H"].values
    for lab, lo, hi in (
        (PROPOSED, g["interval low"], g["interval high"]),
        ("NSB, true $K$", g[NSBT] - z * g["NSB true sd"], g[NSBT] + z * g["NSB true sd"]),
        ("NSB, fixed $K$", g["NSB fixed"] - z * g["NSB fixed sd"], g["NSB fixed"] + z * g["NSB fixed sd"]),
        ("CWJ, bootstrap", g["CWJ"] - z * g["CWJ sd"], g["CWJ"] + z * g["CWJ sd"]),
    ):
        lo, hi = lo.values, hi.values
        I62[(k, lab)] = (100 * np.mean((lo <= H) & (H <= hi)), np.median(hi - lo), np.mean(score(lo, hi, H)))
METH = [PROPOSED, "NSB, true $K$", "NSB, fixed $K$", "CWJ, bootstrap"]
for k in SETS:
    rows.append(row(k, *["%.0f\\%% (%.2f)" % I62[(k, m)][:2] for m in METH], *["%.2f" % I62[(k, m)][2] for m in METH]))
table(
    "tab:s_int",
    "\\textbf{Comparison of 90\\% intervals.} Share of samples whose interval contains the true or reference entropy, with the median interval width in nats in parentheses, and mean interval score in nats. The interval score adds to the width a penalty of 20 times the distance by which the interval misses the entropy, and lower values are better. The NSB intervals use the posterior standard deviation of the entropy, and the CWJ intervals use the standard deviation over 50 bootstrap samples from the distribution estimated by the method of Chao, Wang and Jost. FP-PFN denotes Fingerprint-PFN.",
    "lcccccccc",
    " & \\multicolumn{4}{c}{Coverage (median width)} & \\multicolumn{4}{c}{Mean interval score} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nSet & FP-PFN & NSB, true $K$ & NSB, fixed $K$ & CWJ & FP-PFN & NSB, true $K$ & NSB, fixed $K$ & CWJ \\\\",
    rows,
    size="scriptsize",
)

# ---- 63: spurious singletons and counts without singletons
rows = ["\\multicolumn{7}{l}{\\textit{Added categories seen once, all 1,200 samples}}\\\\"]
g0 = SETS["Test, i.i.d."]
c6 = [PROPOSED, "Unseen", "CWJ", "Chao–Shen", "PYM", "NSB (Chao1 K)"]
big = lambda g, c="n": g[g[c] >= 3000]
rows.append(row("None", *[f3(e(g0, c)) for c in c6]))
G = U[U["set"] == "singletons"]
for q in (0.01, 0.03, 0.10):
    rows.append(row("%d\\%%" % round(100 * q), *[f3(e(G[G["share"] == q], c)) for c in c6]))
rows += [
    "\\midrule",
    "\\multicolumn{7}{l}{\\textit{Added categories seen once, samples with $n\\ge3{,}000$}}\\\\",
    row("None", *[f3(e(big(g0), c)) for c in c6]),
]
for q in (0.01, 0.03, 0.10):
    rows.append(row("%d\\%%" % round(100 * q), *[f3(e(big(G[G["share"] == q], "n0"), c)) for c in c6]))
if (R / "singleton_free.pkl").exists():
    V = pd.read_pickle(R / "singleton_free.pkl")
    rows += ["\\midrule", "\\multicolumn{7}{l}{\\textit{Counts without the categories seen once}}\\\\"]
    for st, lab in (("test_iid", "Test"), ("confirmation", "Confirmation"), ("second_iid", "Second confirmation")):
        g = V[V["set"] == st]
        rows.append(row(lab, *[f3(e(g, c)) for c in ["trained without singletons"] + c6[1:]]))
        rows.append(
            row(
                "\\quad with estimated singletons",
                "",
                *[f3(e(g, c + ", estimated singletons")) for c in c6[1:4]],
                "",
                "",
            )
        )
table(
    "tab:s_singletons",
    "\\textbf{Spurious and missing singletons.} RMSE in nats. The upper blocks add categories that occur once to the test i.i.d.\\ samples, in the given proportion to the sample size. The lower block removes all categories that occur once from every sample and covers the samples that keep at least two categories. Fingerprint-PFN is then the version of the i.i.d.\\ mode that is trained on simulated samples after the same removal. The rows with estimated singletons give the classical estimates after the number of categories seen once is estimated from the numbers of categories seen two, three and four times\\cite{chiu2016}.",
    "lrrrrrr",
    "Samples & Fingerprint-PFN & Unseen & CWJ & Chao--Shen & PYM & NSB, Chao1 $K$ \\\\",
    rows,
)

# ---- 64: known K with NSB as an input
KN = pd.read_pickle(R / "known_k_nsb.pkl")
rows = []
LABK = {
    "dev_iid": "Development, true $K$",
    "test_iid": "Test, true $K$",
    "confirmation": "Confirmation, true $K$",
    "second_iid": "Second confirmation, true $K$",
    "confirmation, alphabet": "Confirmation, alphabet size",
}
for st, lab in LABK.items():
    g = KN[KN["set"] == st]
    for i, (c, l2) in enumerate(
        (("Fingerprint-PFN+K, NSB input", "Fingerprint-PFN+\\textit{K} with NSB"), ("NSB", "NSB"))
    ):
        rows.append(row(lab if i == 0 else "", l2, *[f3(e(g[g["n"] == n], c)) for n in NS], f3(e(g, c))))
table(
    "tab:s_knsb",
    "\\textbf{NSB as an input of the known-alphabet variant.} RMSE in nats by sample size. The variant receives the inputs of Fingerprint-PFN+\\textit{K} and the difference between the NSB estimate for the given number of categories and the robust center.",
    "llrrrrrrr",
    " & & \\multicolumn{6}{c}{Sample size $n$} & \\\\\n\\cmidrule(lr){3-8}\nSet & Estimator & 100 & 300 & 1,000 & 3,000 & 10,000 & 30,000 & All \\\\",
    rows,
)
# ---- 65: calibration within families
FC = pd.read_pickle(R / "family_calibration.pkl")
rows = []
LAB65 = {
    "test_iid": "Test, i.i.d.",
    "test_stream, windows": "Test, windows",
    "test_stream": "Test, random order",
    "confirmation": "Confirmation, i.i.d.",
    "second_iid": "Second confirmation, i.i.d.",
    "second_stream, windows": "Second confirmation, windows",
    "second_stream": "Second confirmation, random order",
    "languages": "Complete word lists of 23 languages",
    "communities": "26 microbial communities",
    "repertoires": "12 T-cell receptor repertoires",
    "plots": "Forest plots",
}
cov = lambda g, a, b: "%.0f" % (100 * ((g[a] <= g["H"]) & (g["H"] <= g[b])).mean()) if len(g) else ""
for st, lab in LAB65.items():
    g = FC[FC["set"] == st]
    one = lambda a, b: [cov(g[g["n"] == n], a, b) if st != "plots" else "" for n in NS] + [
        cov(g, a, b),
        "%.2f" % (g[b] - g[a]).median(),
    ]
    rows.append(row(lab, "pooled", *one("low0", "high0")))
    rows.append(row("", "by family", *one("low", "high")))
table(
    "tab:s_family",
    "\\textbf{Calibration within the families of the task prior.} Share of samples in per cent whose 90\\% interval contains the true or reference entropy, by sample size and over all samples, and median interval width in nats. The pooled calibration uses one correction for all held-out simulated tasks of a mode. The calibration by family determines the correction within each family of distributions, separately for sample sizes of up to 300, up to 3,000 and more than 3,000 observations, and uses the largest correction. The numbers of trees in the forest plots vary, and their coverage is given over all samples.",
    "llrrrrrrrr",
    " & & \\multicolumn{6}{c}{Sample size $n$} & & \\\\\n\\cmidrule(lr){3-8}\nSet & Calibration & 100 & 300 & 1,000 & 3,000 & 10,000 & 30,000 & All & Width \\\\",
    rows,
    size="scriptsize",
)

# ---- 66: communities at different depths
G = U[U["set"] == "communities"]
HC = G.groupby("data")["H"].first()
SC = ((100, 1000), (300, 3000), (1000, 10000), (3000, 30000))


def depth(c, small, large):
    a, b = [G[G["n"] == n].pivot(index="data", columns="rep", values=c) for n in (small, large)]
    q, bad = [], []
    for hi, lo in ((a, b), (b, a)):
        for x in HC.index:
            for y in HC.index:
                if HC[x] > HC[y]:
                    d = hi.loc[x].values[:, None] - lo.loc[y].values[None, :]
                    bad.append((d < 0).mean())
                    q.append(((d - (HC[x] - HC[y])) ** 2).mean())
    return np.sqrt(np.mean(q)), 100 * np.mean(bad)


rows = []
C6 = [PROPOSED, "PYM", "Unseen", "CWJ", "Chao–Shen", "JVHW", NSBT, "Plug-in"]
Q6 = {(c, a, b): depth(c, a, b) for c in CLASSICAL + [PROPOSED, NSBT] for a, b in SC + tuple((a, a) for a, _ in SC)}
for j, lab in ((0, "RMSE of the difference (nats)"), (1, "Share of pairs in reversed order")):
    rows += (["\\midrule"] if j else []) + ["\\multicolumn{9}{l}{\\textit{%s}}\\\\" % lab]
    for c in C6:
        rows.append(
            row(
                nm(c),
                *[
                    (f3(Q6[(c, a, b)][j]) if j == 0 else "%.1f\\%%" % Q6[(c, a, b)][j])
                    for a, b in SC + tuple((a, a) for a, _ in SC)
                ],
            )
        )
table(
    "tab:s_depth",
    "\\textbf{Microbial communities at different sequencing depths.} Differences between the entropies of two of the 26 communities, one with the smaller and one with the larger number of reads, over all pairs and both assignments of the two depths to a pair. The left columns use all reads, and the right columns use a random sample of the smaller size for both communities, as rarefaction does.",
    "lrrrrrrrr",
    " & \\multicolumn{4}{c}{Full samples} & \\multicolumn{4}{c}{After rarefaction} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nSmaller sample & 100 & 300 & 1,000 & 3,000 & 100 & 300 & 1,000 & 3,000 \\\\\nLarger sample & 1,000 & 3,000 & 10,000 & 30,000 & 1,000 & 3,000 & 10,000 & 30,000 \\\\",
    rows,
)

# ---- 67: upper limit of the number of categories
WP = pd.read_pickle(R / "wider_prior.pkl")
L7 = ["at most 200,000", "at most 2,000,000", "at most 20,000,000"]
rows = []
est = {(l, s): v for l, s, v in zip(WP["limit"], WP["set"], WP["estimate"])}
for k, g in SETS.items():
    if "windows" in k:
        continue
    st = g["set"].iloc[0]
    b = best(g)
    rows.append(
        row(
            k,
            *[f3(rmse(est[(l, st)][g.index - X.index[X["set"] == st][0]] - g["H"].values)) for l in L7],
            f"{nm(b)}, {f3(e(g, b))}",
        )
    )
DV = pd.read_pickle(R / "predictions.pkl")
DV = DV[DV["set"] == "dev_iid"].reset_index(drop=True)
b = best(DV)
rows.insert(
    0,
    row(
        "Development, i.i.d.", *[f3(rmse(est[(l, "dev_iid")] - DV["H"].values)) for l in L7], f"{nm(b)}, {f3(e(DV, b))}"
    ),
)
table(
    "tab:s_limit",
    "\\textbf{Upper limit of the number of categories in the task prior.} RMSE in nats of the i.i.d.\\ mode trained on simulated distributions with at most 200,000, 2,000,000 or 20,000,000 categories. The share of tasks with more than 200,000 categories is 12\\% in the second and in the third column, and the number of categories of these tasks is log-uniform up to the limit.",
    "lrrrl",
    " & \\multicolumn{3}{c}{Largest number of categories} & \\\\\n\\cmidrule(lr){2-4}\nSet & 200,000 & 2,000,000 & 20,000,000 & Best classical, RMSE \\\\",
    rows,
)

# ---- 68: averages over random thinnings
AT = pd.read_pickle(R / "averaged_thinning.pkl")
T32 = [f"thinning {r + 1}" for r in range(32)]
rows = []
ATS = {
    "Test, i.i.d.": ("test_iid", 0),
    "Test, windows": ("test_stream", 1),
    "Test, random order": ("test_stream", 2),
    "Confirmation, i.i.d.": ("confirmation", 0),
    "Second confirmation, i.i.d.": ("second_iid", 0),
    "Second confirmation, windows": ("second_stream", 1),
    "Second confirmation, random order": ("second_stream", 2),
}
for k, (st, m) in ATS.items():
    g = AT[AT["set"] == st]
    g = g if m == 0 else g[(g["mode"] == WINDOW) == (m == 1)]
    s1 = [rmse(g[t] - g["H"]) for t in T32]
    sp = lambda q: ["%.3f" % g.loc[g["n"] == n, "spread"].quantile(q) for n in NS]
    rows.append(
        row(k, "%.3f (%.3f--%.3f)" % (np.mean(s1), min(s1), max(s1)), f3(rmse(g["average"] - g["H"])), *sp(0.5))
    )
table(
    "tab:s_average",
    "\\textbf{Averages over random thinnings.} RMSE in nats of Fingerprint-PFN with one random thinning of each sample, as the mean and range over 32 independent thinnings, and RMSE of the average of the 32 estimates. The last columns give the median over samples of the standard deviation of the 32 estimates of one sample. The main analysis uses one further thinning, whose RMSE is given in Table~1 of the main text.",
    "llrrrrrrr",
    " & \\multicolumn{2}{c}{RMSE} & \\multicolumn{6}{c}{Standard deviation over thinnings, by $n$} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-9}\nSet & One thinning & Average of 32 & 100 & 300 & 1,000 & 3,000 & 10,000 & 30,000 \\\\",
    rows,
    size="scriptsize",
)

# ---- 69: large corpora
LC = pd.read_pickle(R / "large_corpora.pkl")
rows = []
C9 = [PROPOSED, "PYM", "Unseen", "CWJ", "Chao–Shen", "JVHW", NSBT]
for md, lab in ((WINDOW, "Contiguous windows"), ("random tokens", "Randomly ordered tokens")):
    g = LC[LC["mode"] == md]
    rows += (["\\midrule"] if md != WINDOW else []) + ["\\multicolumn{8}{l}{\\textit{%s}}\\\\" % lab]
    for c in C9:
        rows.append(row(nm(c), *[f3(e(g[g["n"] == n], c)) for n in NS], f3(e(g, c))))
g = X[w & X["data"].str.contains("Austen|Bryant|Edgeworth|Parliament")]
rows += ["\\midrule", "\\multicolumn{8}{l}{\\textit{Contiguous windows of the eight smaller prose corpora}}\\\\"]
assert g["data"].nunique() == 8
for c in C9:
    rows.append(row(nm(c), *[f3(e(g[g["n"] == n], c)) for n in NS], f3(e(g, c))))
table(
    "tab:s_corpora",
    "\\textbf{Prose corpora.} RMSE in nats on three corpora that together contain 3.6 million words, namely the Reuters news corpus, the film reviews and the Brown corpus, with 20 contiguous windows and 20 randomly ordered samples for each corpus and sample size. The last block gives the windows of the four works of fiction in the test set and of the parliamentary debates in four languages in the second confirmation set. Fingerprint-PFN uses the stream mode for the windows and the i.i.d.\\ mode for the other samples.",
    "lrrrrrrr",
    " & \\multicolumn{6}{c}{Sample size $n$} & \\\\\n\\cmidrule(lr){2-7}\nEstimator & 100 & 300 & 1,000 & 3,000 & 10,000 & 30,000 & All \\\\",
    rows,
)
if __name__ == "__main__":
    print("\n".join(T))
