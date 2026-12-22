"""LaTeX of Supplementary Tables 32-42 from the results of the robustness analyses.

build(res, input_groups, nsb_fixed_k, large_samples) returns the tables as one LaTeX string:
res            dictionary of summary results (results.json, written by summarize.py)
input_groups   dictionary of i.i.d.-mode models, keys (kind, variant, seed) -> RMSE by set (input_groups_and_priors.py)
nsb_fixed_k    DataFrame of NSB with fixed K, columns K, setord, rmse, chao1, proposed (nsb_fixed_k.py)
large_samples  DataFrame of samples larger than any training sample, columns data, n, error_proposed, error_unseen, error_cwj, error_nsb (large_samples.py), or None

python robustness/tables.py [results.json] prints Supplementary Tables 32-41 from results.json.
"""

import numpy as np, pandas as pd

FP = "Fingerprint-PFN"
NMX = {
    "Unseen": "Unseen",
    "CWJ": "CWJ",
    "Chao–Shen": "Chao--Shen",
    "NSB (true K)": "NSB, true $K$",
    "PYM": "PYM",
    "JVHW": "JVHW",
    "NSB (Chao1 K)": "NSB, Chao1 $K$",
}
DSN = {
    "BCI tree species": "BCI tree species",
    "Bach chorale chords": "Bach chorale chords",
    "E. coli genome 11-mers": "\\textit{E. coli} 11-mers",
    "E. coli genome 8-mers": "\\textit{E. coli} 8-mers",
    "E. coli protein 3-mers": "\\textit{E. coli} protein 3-mers",
    "Fashion-MNIST 4x4 patches": "Fashion-MNIST patches",
    "Words (Arabic)": "Arabic words",
    "Words (French)": "French words",
    "Words (Russian)": "Russian words",
    "Words (Turkish)": "Turkish words",
    "B. subtilis genome 11-mers": "\\textit{B. subtilis} 11-mers",
    "B. subtilis genome 8-mers": "\\textit{B. subtilis} 8-mers",
    "B. subtilis protein 3-mers": "\\textit{B. subtilis} protein 3-mers",
    "Yeast chr. IV 10-mers": "Yeast 10-mers",
    "Yeast chr. IV 7-mers": "Yeast 7-mers",
    "Yeast protein 2-mers": "Yeast protein 2-mers",
    "Yeast protein 3-mers": "Yeast protein 3-mers",
    "Austen, Persuasion": "Austen, \\textit{Persuasion}",
    "Austen, Sense and Sensibility": "Austen, \\textit{Sense and Sensibility}",
    "Bryant, Stories": "Bryant, \\textit{Stories}",
    "E. coli genome 8-mer stream": "\\textit{E. coli} genome, 8-mers",
    "E. coli proteome 3-mer stream": "\\textit{E. coli} proteome, 3-mers",
    "Edgeworth, Parent's Assistant": "Edgeworth, \\textit{The Parent's Assistant}",
    "matplotlib identifiers": "matplotlib identifiers",
    "pandas identifiers": "pandas identifiers",
    "scikit-learn identifiers": "scikit-learn identifiers",
}
SRC = {
    "Ecoli": "\\textit{E. coli}",
    "Subtitles": "Subtitle word lists",
    "BCI": "BCI tree census",
    "Bach": "Bach chorales",
    "Fashion": "Fashion-MNIST",
}


def s3(x):
    return f"${x:.3f}$" if x < 0 else f"{x:.3f}"


def thou(s):
    return s.replace(",", "{,}")


def setname(a):
    """'test i.i.d.' -> 'Test, i.i.d.'"""
    first, _, rest = a.partition(" ")
    return first.capitalize() + (", " + rest if rest else "")


def table(label, caption, colspec, header, rows, size="\\small", adjust=True):
    L = ["\\begin{table}[!htbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size]
    if adjust:
        L.append("\\begin{adjustbox}{max width=\\textwidth}")
    L += (
        [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header, "\\midrule"]
        + rows
        + ["\\bottomrule", "\\end{tabular}"]
    )
    if adjust:
        L.append("\\end{adjustbox}")
    L.append("\\end{table}")
    return "\n".join(L)


def build(res, input_groups, nsb_fixed_k, large_samples):
    T = []
    # Supplementary Table 32: samples by number of coincident pairs
    rows = []
    for setn, key in (("Test", "coincident_pairs_test"), ("Confirmation", "coincident_pairs_confirmation")):
        for i, r in enumerate(res[key]):
            rows.append(
                f"{setn if i == 0 else ''} & {r['subset']} & {r['N']:,} & {r['proposed']:.3f} & "
                + " & ".join(f"{r[b]:.2f}" for b in ("Unseen", "CWJ", "Chao–Shen", "NSB (true K)"))
                + " \\\\"
            )
        if setn == "Test":
            rows.append("\\midrule")
    T.append(
        table(
            "tab:s_ident",
            "\\textbf{Samples by number of coincident pairs.} RMSE of Fingerprint-PFN in nats and its ratio to the RMSE of each estimator on the same samples, for all samples and for the samples with at least one or at least ten coincident pairs $\\sum_k c_k(c_k-1)/2$.",
            "llrrcccc",
            f"& & & & \\multicolumn{{4}}{{c}}{{RMSE ratio, {FP} to}} \\\\\n\\cmidrule(lr){{5-8}}\nSet & Samples & $N$ & {FP} (nats) & Unseen & CWJ & Chao--Shen & NSB, true $K$ \\\\",
            rows,
        )
    )
    # Supplementary Table 33: one data set or source removed
    L = res["one_data_set_removed"]
    keys = [
        ("test_unseen", "Test i.i.d., Unseen"),
        ("test_nsb", "Test i.i.d., NSB, true $K$"),
        ("rand_unseen", "Test random order, Unseen"),
        ("win_cwj", "Test windows, CWJ"),
        ("win_nsb", "Test windows, NSB, true $K$"),
        ("conf_cs", "Confirmation, Chao--Shen"),
    ]
    rows = []
    for k, lab in keys:
        v = L[k]
        worst = max(v, key=v.get)
        rows.append(f"{lab} & {min(v.values()):.3f} & {max(v.values()):.3f} & {DSN.get(worst, worst)} \\\\")
    sv = res["one_source_removed"]
    rows += [
        "\\midrule",
        f"Test i.i.d., Unseen, one source removed & {min(sv.values()):.3f} & {max(sv.values()):.3f} & {SRC[max(sv, key=sv.get)]} \\\\",
    ]
    T.append(
        table(
            "tab:s_loo",
            "\\textbf{Pooled ratios with one data set or source removed.} Smallest and largest ratio of the RMSE of Fingerprint-PFN to the RMSE of the comparator when one data set or corpus is removed, and the data set whose removal gives the largest ratio. The last row removes one of the five sources of the test distributions (\\textit{E. coli}, subtitle word lists, the tree census, the chorales and Fashion-MNIST).",
            "lccl",
            "Set and comparator & Smallest ratio & Largest ratio & Removed at the largest ratio \\\\",
            rows,
        )
    )
    # Supplementary Table 34: pairwise comparisons
    W = res["share_closer"]
    Cc = res["settings_with_lower_rmse"]
    ests = ["Unseen", "CWJ", "Chao–Shen", "PYM", "JVHW", "NSB (Chao1 K)", "NSB (true K)"]
    rows = [
        f"{setname(s)} & " + " & ".join(f"{100 * W[s][b]:.0f} ({Cc[s][b][0]}/{Cc[s][b][1]})" for b in ests) + " \\\\"
        for s in W
    ]
    T.append(
        table(
            "tab:s_win",
            "\\textbf{Pairwise comparisons.} Percentage of samples on which Fingerprint-PFN has the smaller absolute error than each estimator, and in parentheses the number of combinations of data set and sample size in which Fingerprint-PFN has the smaller RMSE.",
            "l" + "c" * len(ests),
            "Set & " + " & ".join(NMX[b] for b in ests) + " \\\\",
            rows,
            size="\\scriptsize",
        )
    )
    # Supplementary Table 35: sources and degree of undersampling
    sb = res["kind_of_source"]
    mb = res["moderate_undersampling"]
    rows = [
        f"Same kind of source as a development data set, $n<e^{{H}}$ & {sb['same_kind_settings']} & {sb['same_kind_ratio']:.3f} \\\\",
        f"Other sources, $n<e^{{H}}$ & {sb['other_kind_settings']} & {sb['other_kind_ratio']:.3f} \\\\",
        "\\midrule",
        f"Test, $0.01\\le n/e^{{H}}<0.3$, against CWJ & {mb['settings']} & {mb['ratio_cwj']:.3f} ({mb['lower_than_cwj']} of {mb['settings']}) \\\\",
        f"Test, $0.01\\le n/e^{{H}}<0.3$, against Unseen & {mb['settings']} & {mb['ratio_unseen']:.3f} ({mb['lower_than_unseen']} of {mb['settings']}) \\\\",
        "\\midrule",
    ]
    he = res["heldout_by_n_ratio"]
    for key, lab in (
        ("all", "All held-out simulated i.i.d.\\ tasks"),
        ("log10_ratio_below_-3", "Held-out tasks with $\\log_{10}(n/e^{H})<-3$"),
        ("log10_ratio_above_3", "Held-out tasks with $\\log_{10}(n/e^{H})>3$"),
    ):
        v = he[key]
        rows.append(f"{lab}, against Chao--Shen & {thou(f'{v[0]:,}')} & {v[1] / v[2]:.3f} \\\\")
    T.append(
        table(
            "tab:s_sib",
            "\\textbf{Gains by source and degree of undersampling.} Ratio of the pooled RMSE of Fingerprint-PFN to the pooled RMSE of the comparator over combinations of data set and sample size. In the upper block the comparator is the estimator with the lowest RMSE in each combination among the 12 classical estimators that use only the sample, over the test and confirmation data sets. The data sets from the same kind of source as a development data set are the four subtitle word lists and the Fashion-MNIST patches. The lower block covers the intermediate band $0.01\\le n/e^{H}<0.3$ and the held-out simulated tasks.",
            "lrc",
            "Combinations & Number & RMSE ratio \\\\",
            rows,
        )
    )
    # Supplementary Table 36: the two modes, the selection rule and shuffled windows
    M = res["modes"]
    rows = [
        f"{setname(k)} & {v['iid']:.3f} & {v['stream']:.3f} & {v['auto']:.3f} & {100 * v['share_stream']:.0f}\\% & {s3(v['bias_stream'])} \\\\"
        for k, v in M.items()
    ]
    sh = res["shuffle"]
    rows += [
        "\\midrule",
        "\\multicolumn{6}{l}{\\textit{Test windows in stream mode, given order against shuffled tokens}}\\\\",
        " & Given order & Shuffled & i.i.d.\\ mode & & \\\\",
    ]
    for n, v in sorted(sh["by_n"].items(), key=lambda kv: int(kv[0])):
        rows.append(thou(f"$n={int(n):,}$ & {v['given_order']:.3f} & {v['shuffled']:.3f} & {v['iid']:.3f} & & \\\\"))
    rows.append(f"All windows & {sh['given_order']:.3f} & {sh['shuffled']:.3f} & {sh['iid']:.3f} & & \\\\")
    T.append(
        table(
            "tab:s_modes",
            "\\textbf{The two modes and the selection rule.} RMSE in nats of the i.i.d.\\ mode, the stream mode and a selection rule that applies the stream mode when the largest absolute order z-score exceeds 3, with the share of samples assigned to the stream mode by the rule and the mean bias of the stream mode. The lower block evaluates each test window again with the stream mode after shuffling its tokens, which keeps the counts, the fingerprint and the classical estimates and removes the order.",
            "lccccc",
            "Input & i.i.d.\\ mode & Stream mode & Selection rule & Stream share & Stream bias \\\\",
            rows,
        )
    )
    # Supplementary Table 37: test corpora and the reference entropy
    co = pd.DataFrame(res["corpus"]).set_index("data")
    rows = [
        thou(f"{DSN[d]} & {int(r['N']):,} & {int(r['K']):,} & {r['mm']:.3f} & {100 * 30000 / r['N']:.1f}\\% \\\\")
        for d, r in co.iterrows()
    ]
    T.append(
        table(
            "tab:s_corpus",
            "\\textbf{Test corpora and the reference entropy.} Number of tokens $N$ and of distinct tokens $K$ in each corpus, Miller--Madow correction $(K-1)/(2N)$ added to the plug-in entropy of the corpus, and share of the corpus covered by a window of 30,000 tokens.",
            "lrrrr",
            "Corpus & $N$ & $K$ & Correction (nats) & Window share \\\\",
            rows,
        )
    )
    # Supplementary Table 38: known number of categories
    lk = res["logK"]
    rows = [
        f"{DSN[d]} & {v['proposed+K']:.3f} & {v['NSB']:.3f} & {v['logK']:.3f} \\\\"
        for d, v in lk["test_by_data_set"].items()
    ]
    rows += [
        "\\midrule",
        f"Test, all & {lk['test']['proposed+K']:.3f} & {lk['test']['NSB']:.3f} & {lk['test']['logK']:.3f} \\\\",
        f"Confirmation, all (alphabet size) & {lk['conf']['proposed+K']:.3f} & {lk['conf']['NSB-A']:.3f} & {lk['conf']['logA']:.3f} \\\\",
    ]
    T.append(
        table(
            "tab:s_logk",
            "\\textbf{Use of the known number of categories.} RMSE in nats of Fingerprint-PFN+\\textit{K}, of NSB given the same $K$ and of the sample-independent baseline $\\hat H=\\log K$. On the test sets $K$ is the true number of categories, and on the confirmation set $K$ is the alphabet size.",
            "lccc",
            "Data set & Fingerprint-PFN+\\textit{K} & NSB & $\\log K$ \\\\",
            rows,
        )
    )
    # Supplementary Table 39: comparisons between word-frequency lists
    lc = res["word_list_comparisons"]
    ests = ["Fingerprint-PFN", "Unseen", "CWJ", "PYM", "NSB", "Chao-Shen"]
    hdr = [FP, "Unseen", "CWJ", "PYM", "NSB, true $K$", "Chao--Shen"]
    rows = [
        "\\multicolumn{7}{l}{\\textit{Mean absolute difference between two samples of the same language (nats)}}\\\\"
    ]
    for k, v in lc["same_language_difference"].items():
        a, b = k.split("-")
        rows.append(thou(f"{int(a):,} and {int(b):,} words & ") + " & ".join(f"{v[e]:.3f}" for e in ests) + " \\\\")
    rows += [
        "\\midrule",
        "\\multicolumn{7}{l}{\\textit{Share of language pairs in reversed order, higher-entropy language sampled smaller}}\\\\",
    ]
    for k, v in lc["reversed_pairs"].items():
        a, b = k.split("-")
        rows.append(
            thou(f"{int(a):,} against {int(b):,} words & ") + " & ".join(f"{100 * v[e]:.1f}\\%" for e in ests) + " \\\\"
        )
    rows += [
        "\\midrule",
        "\\multicolumn{7}{l}{\\textit{RMSE of the difference between two languages sampled at the same size (nats)}}\\\\",
    ]
    for n, v in lc["difference_rmse"].items():
        rows.append(thou(f"{int(n):,} words each & ") + " & ".join(f"{v[e]:.3f}" for e in ests) + " \\\\")
    T.append(
        table(
            "tab:s_langcmp",
            "\\textbf{Comparisons between word-frequency lists.} Differences estimated from samples of the 23 languages, 12 samples per size.",
            "lcccccc",
            "Comparison & " + " & ".join(hdr) + " \\\\",
            rows,
            size="\\scriptsize",
        )
    )
    # Supplementary Table 40: NSB with a fixed number of categories
    rows = [
        f"NSB, $K={thou(f'{int(K):,}')}$ & " + " & ".join(f"{v:.3f}" for v in g.sort_values("setord")["rmse"]) + " \\\\"
        for K, g in nsb_fixed_k.groupby("K")
    ]
    rows.append(
        "NSB, Chao1 $K$ & " + " & ".join(f"{v:.3f}" for v in nsb_fixed_k.groupby("setord")["chao1"].first()) + " \\\\"
    )
    rows.append(
        f"{FP} & " + " & ".join(f"{v:.3f}" for v in nsb_fixed_k.groupby("setord")["proposed"].first()) + " \\\\"
    )
    T.append(
        table(
            "tab:s_nsbk",
            "\\textbf{NSB with a fixed number of categories.} RMSE in nats of NSB with $K$ fixed in advance, of NSB with the Chao1 estimate of $K$ and of Fingerprint-PFN on the test i.i.d.\\ samples, the test windows and the confirmation set.",
            "lccc",
            "Estimator & Test, i.i.d. & Test, windows & Confirmation \\\\",
            rows,
        )
    )
    # Supplementary Table 41: inputs over three trained models and changes of the task prior
    var = [
        "full",
        "no thinning",
        "fingerprint only",
        "no PYM parameters",
        "no classical",
        "classical only",
        "no center",
    ]
    labs = {
        "full": "Full model",
        "no thinning": "Without thinning features",
        "fingerprint only": "Without thinning and PYM features",
        "no PYM parameters": "Without PYM parameters",
        "no classical": "Without classical estimators",
        "classical only": "Classical estimators only",
        "no center": "Without robust center",
    }
    rows = []
    for v in var:
        vals = {
            sk: [input_groups[("inputs", v, run)][sk] for run in (0, 1, 2)] for sk in ("sim", "dev", "test", "conf")
        }
        big = [input_groups[("inputs", v, run)]["test_n>=10k"] for run in (1, 2)]
        rows.append(
            labs[v]
            + " & "
            + " & ".join(
                f"{np.mean(vals[sk]):.3f} ({min(vals[sk]):.3f}--{max(vals[sk]):.3f})"
                for sk in ("sim", "dev", "test", "conf")
            )
            + f" & {np.mean(big):.3f} \\\\"
        )
    rows += ["\\midrule", "\\multicolumn{6}{l}{\\textit{Changes of the task prior}}\\\\"]
    PL = {
        "no power-law families": "Without power-law families",
        "support <= 20,000": "At most 20{,}000 categories",
        "n <= 3,000": "Samples up to 3{,}000 only",
        "reference": "Full prior",
    }
    for key in [k for k in input_groups if k[0] == "prior"]:
        r = input_groups[key]
        lab = PL.get(
            key[1],
            f"Random family weights {int(key[1].split()[-1]) + 1}" if key[1].startswith("reweighted") else key[1],
        )
        rows.append(
            f"{lab} &{r['sim']:.3f} & {r['dev']:.3f} & {r['test']:.3f} & {r['conf']:.3f} & {r['test_n>=10k']:.3f} \\\\"
        )
    T.append(
        table(
            "tab:s_abl3",
            "\\textbf{Inputs and task prior.} RMSE in nats of i.i.d.-mode models on held-out simulated tasks and on the development, test and confirmation sets, as the mean and range over three independently trained models, and on test samples with $n\\ge10{,}000$ as the mean over two of them. The lower block shows models trained with random family weights, without the four power-law families and the mixtures with these families, on distributions with at most 20,000 categories, or on samples of up to 3,000 observations.",
            "lccccc",
            "Variant & Simulated & Development & Test & Confirmation & Test, $n\\ge10{,}000$ \\\\",
            rows,
            size="\\scriptsize",
        )
    )
    # Supplementary Table 42: samples larger than any training sample
    if large_samples is not None:
        rows = []
        for d, g in large_samples.groupby("data"):
            rows.append(
                f"{DSN[d]} & "
                + " & ".join(
                    f"{s3(g[g.n == n][c].mean())}"
                    for n in (100000, 1000000)
                    for c in ("error_proposed", "error_unseen", "error_cwj", "error_nsb")
                )
                + " \\\\"
            )
        rows.append("\\midrule")
        rows.append(
            "RMSE, all & "
            + " & ".join(
                f"{np.sqrt((large_samples[large_samples.n == n][c] ** 2).mean()):.3f}"
                for n in (100000, 1000000)
                for c in ("error_proposed", "error_unseen", "error_cwj", "error_nsb")
            )
            + " \\\\"
        )
        T.append(
            table(
                "tab:s_largen",
                "\\textbf{Samples larger than any training sample.} Mean bias (estimate minus true entropy) in nats over three samples of $n=100{,}000$ and $n=1{,}000{,}000$ observations from each test distribution, for Fingerprint-PFN in i.i.d.\\ mode, Unseen, CWJ and NSB given the true $K$. The last row is the RMSE over all 30 samples of each size.",
                "l" + "r" * 8,
                f" & \\multicolumn{{4}}{{c}}{{$n=100{{,}}000$}} & \\multicolumn{{4}}{{c}}{{$n=1{{,}}000{{,}}000$}} \\\\\n\\cmidrule(lr){{2-5}}\\cmidrule(lr){{6-9}}\nData set & {FP} & Unseen & CWJ & NSB & {FP} & Unseen & CWJ & NSB \\\\",
                rows,
                size="\\scriptsize",
            )
        )
    out = "\n\\FloatBarrier\n\n".join(T) + "\n\\FloatBarrier\n"
    return out.replace("$-0.000$", "0.000")


def input_group_table(stored):
    """'inputs|full|1' -> ('inputs', 'full', 1)"""
    out = {}
    for k, v in stored.items():
        kind, variant, run = k.split("|")
        out[(kind, variant, int(run))] = v
    return out


def nsb_fixed_k_table(grid):
    """NSB grid of results.json (rows with numeric K, plus the Chao1 and Fingerprint-PFN rows) -> DataFrame for build."""
    g = pd.DataFrame(grid)
    special = g[g["K"].isin(["Chao1", "proposed"])]
    g = g[~g["K"].isin(["Chao1", "proposed"])].copy()
    g["K"] = g["K"].astype(float)
    g["setord"] = g["set"].map({"test_iid": 0, "windows": 1, "conf": 2})
    for k, col in (("Chao1", "chao1"), ("proposed", "proposed")):
        s = special[special["K"] == k]
        g[col] = g["set"].map(dict(zip(s["set"], s["rmse"])))
    return g


if __name__ == "__main__":
    import json, sys, pathlib

    here = pathlib.Path(__file__).resolve().parent
    res = json.load(open(sys.argv[1] if len(sys.argv) > 1 else here / "results.json"))
    print(build(res, input_group_table(res["input_groups_and_priors"]), nsb_fixed_k_table(res["nsb_fixed_k"]), None))
