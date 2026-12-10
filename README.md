# Fingerprint-PFN

Code for the article
"Accurate entropy estimation for undersampled data by learning from simulated distributions".

Fingerprint-PFN estimates the Shannon entropy (in nats) of the distribution behind a sample of categorical observations.
It describes the sample by its fingerprint, by the change of the observed entropy when the sample is randomly halved and,
for ordered data, by order features that detect bursts, and corrects the median of three classical estimates with
gradient-boosted trees trained on simulated samples with known entropy. A 90% interval comes with each estimate.

This repository holds the code only. Data sets are listed in `data/README.md`, and models and results are written
by the scripts below.

## Quick start

After training (step 3 below):

```python
import sys; sys.path.insert(0, "code")
import fingerprint_pfn as fp
models = fp.load_models("models/fingerprint_pfn.pkl", "models/fingerprint_pfn_k.pkl")
fp.estimate(counts=[12, 7, 3, 1, 1, 1], mode="iid", models=models)          # independent draws
fp.estimate(tokens=words, mode="auto", models=models)                       # ordered tokens, mode chosen from the order z-score
fp.estimate(counts=kmer_counts, mode="iid", models=models, K=4 ** 8)        # known alphabet size
```

The classical estimators include JVHW, whose code is loaded from `third_party/` (see `third_party/README.md`).

## Layout

| Folder | Content |
|---|---|
| `code/` | library and scripts (`paths.py` sets the data, work and model folders) |
| `robustness/` | scripts behind Supplementary Tables 32-42 |
| `data/` | input data (see `data/README.md`) |
| `third_party/` | JVHW code of its authors (see `third_party/README.md`) |
| `models/`, `results/` | output folders |

Main modules: `base.py` (classical estimators, fingerprint and thinning features), `core.py` (PYM, estimator bank, order features,
task prior and simulated streams), `model.py` (corrector, ensemble, known-alphabet variant and conformal interval),
`evalsets.py` (development and test sets), `analysis.py` and `evaluate.py` (summaries and bootstrap), `plot_figures.py` (figures).

## Reproducing the results

1. Place the data in `data/` and the JVHW code in `third_party/`.
2. Simulate the training and held-out tasks: `python code/generate_tasks.py` and `python code/generate_multiscale.py`.
3. Train the two modes, the known-alphabet variant and the 90% intervals: `python code/train.py`.
4. Compute features and classical estimates of the evaluation samples:
   `python code/eval_samples.py dev_iid,test_iid,dev_stream,test_stream`, `python code/eval_confirmation.py` and
   `python code/eval_extra.py phase,lang,kmer`.
5. Predict, summarize and compute interval coverage: `python code/evaluate.py`.
6. Draw the figures from the figure data of the article (`code/fig_data.json`, distributed with the Supplementary Software
   of the article): `python code/plot_figures.py code/fig_data.json`.
7. Robustness analyses: `python robustness/regenerate.py iid`, `python robustness/regenerate.py win`,
   `python robustness/nsb_fixed_k.py`, `python robustness/retrain.py` (three models for each input group and the models
   on changed task priors) and `python robustness/large_n.py`.
8. Collect the robustness results and print Supplementary Tables 32-41: `python robustness/summarize.py` writes
   `robustness/results.json` from the outputs of steps 2-7, and `python robustness/tables.py` prints the tables from it.
   Steps 1-7 regenerate every input of these tables.

Intermediate files are written to `work/` (or to the folder in the environment variable `FPPFN_WORK`).
All random draws use fixed seeds, so every step regenerates the same samples and models.

## Requirements

See `requirements.txt`.

## License

The code is released under the MIT License (see `LICENSE`).
