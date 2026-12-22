"""Print the numbers of Supplementary Tables 48-54 from the files in results/; tables_55_69.py prints the further tables.
Usage: python tables_48_54.py"""

import sys, pathlib, numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import RESULTS
import analysis

PROPOSED = "Fingerprint-PFN"
BASE = analysis.BASELINES
CLASSICAL = [b for b in BASE if b != "NSB (true K)"]
pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 100)
read = lambda f: pd.read_pickle(f"{RESULTS}/{f}.pkl")
rmse = lambda e: float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))
errors = lambda g, cols: pd.Series({c: rmse(g[c] - g["H"]) for c in cols})
title = lambda k, s: print(f"\nSupplementary Table {k}. {s}")
N2, P = read("predictions_second_confirmation"), read("predictions")
window = "contiguous window"
SETS = {
    "frequency tables": N2[N2["set"] == "second_iid"],
    "windows": N2[(N2["set"] == "second_stream") & (N2["mode"] == window)],
    "random order": N2[(N2["set"] == "second_stream") & (N2["mode"] != window)],
}

title(48, "RMSE, mean rank and RMSE ratio with 95% confidence interval on the second confirmation set")
for k, g in SETS.items():
    s = analysis.summary(g, [PROPOSED] + BASE)[["RMSE", "rank"]]
    s["ratio [95% CI]"] = [
        "1" if e == PROPOSED else "%.2f [%.2f, %.2f]" % tuple(analysis.bootstrap_ratio(g, PROPOSED, e)) for e in s.index
    ]
    print(k, s.round(3), sep="\n")
title(49, "RMSE by data set")
for k, g in SETS.items():
    s = g.groupby("data").apply(lambda x: errors(x, [PROPOSED] + BASE))
    s["best competitor"] = s[CLASSICAL].idxmin(axis=1)
    print(
        k,
        s[[PROPOSED, "NSB (true K)", "Unseen", "CWJ", "Chao–Shen", "PYM", "JVHW", "best competitor"]].round(3),
        sep="\n",
    )
title(50, "RMSE and interval coverage by sample size")
for k, g in SETS.items():
    s = g.groupby("n").apply(lambda x: errors(x, [PROPOSED, "NSB (true K)", "Unseen", "CWJ", "Chao–Shen", "PYM"])).T
    if "interval low" in g:
        s.loc["coverage"] = ((g["H"] >= g["interval low"]) & (g["H"] <= g["interval high"])).groupby(g["n"]).mean()
    print(k, s.round(3), sep="\n")
title(51, "Profile maximum likelihood (PML) and the estimator of Wu and Yang (WY)")
F = read("further_estimators")
print(
    F.groupby(["set", "mode"])
    .apply(lambda g: errors(g, ["PML", "WY, Chao1 K", "WY, true K", "WY, alphabet K"]))
    .round(3)
)
title(52, "windows that keep every token or only every second, fourth or eighth token")
print(
    read("thinned_windows")
    .groupby(["gap", "n"])
    .apply(lambda g: errors(g, ["Chao–Shen", "CWJ", "Unseen"]))
    .unstack("gap")
    .T.round(3)
)
title(53, "training on upper bounds of the number of categories")
B = read("known_bounds")
c = [PROPOSED, PROPOSED + "+K", "trained on upper bounds"]
print(B[B["set"] != "kmer"].groupby("set").apply(lambda g: errors(g, c)).round(3))
print(
    "mean bias",
    B[(B["set"] == "kmer") & (B["k"] >= 10)]
    .groupby(["n", "k"])
    .apply(lambda g: pd.Series({x: (g[x] - g["H"]).mean() for x in c}))
    .round(3),
    sep="\n",
)
title(54, "RMSE of the selection rule by threshold of the order z-score")
inputs = {
    "test, i.i.d.": P[P["set"] == "test_iid"],
    "test, random order": P[(P["set"] == "test_stream") & (P["mode"] != window)],
    "test, windows": P[(P["set"] == "test_stream") & (P["mode"] == window)],
    **{"second confirmation, " + k: g for k, g in SETS.items()},
}
print(
    pd.DataFrame(
        {
            k: {
                **{h: rmse(np.where(g["zmax"] > h, g["stream"], g["iid"]) - g["H"]) for h in (2, 3, 4, 5, 6, 8, 10)},
                "matching mode": rmse(g[PROPOSED] - g["H"]),
            }
            for k, g in inputs.items()
        }
    ).T.round(3)
)
