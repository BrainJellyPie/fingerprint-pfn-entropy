"""Combine the estimates of the variants of the task prior, inputs and learners with the predictions and write them to results/, from which tables_70_78.py prints Supplementary Tables 70-78.
Usage: python collect_tables_70_78.py   (after collect_tables_55_69.py, window_pairs.py, weak_bursts.py, expected_thinning.py, without_draws.py, limited_intervals.py, few_categories_nsb.py, library_variation.py, equal_coverage.py, zipf_mandelbrot_grids.py, stream_learners.py and permutation_rule.py)
"""

import sys, pathlib, pickle, numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import WORK, MODELS, RESULTS
import model as pfn, analysis
from collect_tables_55_69 import CLASSICAL_ORDER, PROPOSED

load = lambda name: pickle.load(open(f"{WORK}/{name}.pkl", "rb"))
final = pickle.load(open(MODELS + "/fingerprint_pfn.pkl", "rb"))


def streams():
    """Windows and randomly ordered samples of the 23 sources with every learner of the stream mode."""
    weak, size, learn, rule, out = (
        load("weak_bursts"),
        load("linear_by_size"),
        load("stream_learners"),
        load("permutation_rule"),
        [],
    )
    for st in ("test_stream", "second_stream", "corpora"):
        R, F, E, _ = analysis.load_eval(st)
        R = R.reset_index(drop=True)
        R["set"] = st
        R[PROPOSED] = final["stream"].predict(F, E)
        R["i.i.d. mode"] = final["iid"].predict(F, E)
        R["with weak bursts"] = weak[st]
        R["linear by size"] = size[("stream", st)]
        for k in ("lgbm", "hgb", "mlp"):
            R[k] = learn[(k, st)]
        R["p"] = rule[st] if st in rule else np.nan
        out.append(R)
    return pd.concat(out, ignore_index=True)


def tables():
    """Samples from frequency tables with the variants of the i.i.d. mode."""
    thin, size, few, fint, nsb_fixed_k, out = (
        {**load("expected_thinning_estimates"), **load("without_draws")},
        load("linear_by_size"),
        load("limited_categories"),
        load("limited_intervals"),
        load("few_categories_nsb"),
        [],
    )
    for st in ("test_iid", "confirmation", "second_iid", "communities", "repertoires", "plots"):
        z = np.load(f"{WORK}/eval_{st}.npz")
        E = pfn.fill_missing(z["E"])
        if st in ("test_iid", "confirmation", "second_iid"):
            R = analysis.load_eval(st)[0].reset_index(drop=True)
        else:
            R = pd.read_pickle(f"{WORK}/eval_{st}_meta.pkl").reset_index(drop=True)
            R = R.assign(**{k: E[:, j] for j, k in enumerate(CLASSICAL_ORDER)})
            R["PYM"] = z["PYM"]
        R["set"] = st
        R[PROPOSED] = final["iid"].predict(z["F"], E)
        R["few categories"] = few[st]
        R["interval low"], R["interval high"] = final["interval_iid"].interval(z["F"], E)
        R["few low"], R["few high"] = fint[st]
        R["repeats"] = z["F"][:, 2] < 1 - 1e-9
        R["NSB, few categories"] = nsb_fixed_k[st]
        for k in ("one thinning", "expected thinning", "without thinning", "classical only", "without draws"):
            R[k] = thin.get((k, st), np.nan)
        R["linear by size"] = size.get(("iid", st), np.nan)
        out.append(R)
    F, E, H, M = pfn.load_tasks(("heldout",))
    i = (M["mode"] == "iid").values
    R = pd.DataFrame(
        {
            "set": "heldout",
            "H": H[i],
            PROPOSED: final["iid"].predict(F[i], E[i]),
            "repeats": F[i, 2] < 1 - 1e-9,
            "linear by size": size[("iid", "heldout")],
        }
    )
    for k in ("one thinning", "expected thinning", "without thinning", "classical only", "without draws"):
        R[k] = thin[(k, "heldout")]
    return pd.concat(out + [R], ignore_index=True)


def variation():
    z = np.load(f"{WORK}/eval_variation.npz")
    E = pfn.fill_missing(z["E"])
    R = (
        pd.read_pickle(f"{WORK}/eval_variation_meta.pkl")
        .reset_index(drop=True)
        .assign(**{k: E[:, j] for j, k in enumerate(CLASSICAL_ORDER)})
    )
    R["PYM"] = z["PYM"]
    R["NSB (true K)"] = z["nsb_true_k"]
    R[PROPOSED] = final["iid"].predict(z["F"], E)
    R["interval low"], R["interval high"] = final["interval_iid"].interval(z["F"], E)
    return R


def grids():
    v, out = load("grid_variants"), []
    for g, n in (("zipf_mandelbrot_100", 100), ("zipf_mandelbrot", 1000), ("zipf_mandelbrot_10000", 10000)):
        z = np.load(f"{WORK}/eval_{g}.npz")
        E = pfn.fill_missing(z["E"])
        R = (
            pd.read_pickle(f"{WORK}/eval_{g}_meta.pkl")
            .reset_index(drop=True)
            .assign(**{k: E[:, j] for j, k in enumerate(CLASSICAL_ORDER)})
        )
        R["PYM"] = np.load(f"{WORK}/pym_{g}.npy")
        R["NSB (true K)"] = z["nsb_true_k"]
        for k in ("full prior", "without Zipf-Mandelbrot", "without power laws"):
            R[k] = v[(k, g)]
        out.append(R)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    for name, f in (
        ("estimates_streams", streams),
        ("estimates_tables", tables),
        ("library_variation", variation),
        ("zipf_mandelbrot_sizes", grids),
    ):
        d = f()
        d.to_pickle(f"{RESULTS}/{name}.pkl")
        print(name, len(d), "rows")
    pickle.dump(load("equal_coverage"), open(f"{RESULTS}/equal_coverage.pkl", "wb"))
