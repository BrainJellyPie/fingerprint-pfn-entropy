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
models = fp.load_models("models/fingerprint_pfn.pkl", "models/fingerprint_pfn_k.pkl", "models/fingerprint_pfn_singleton_free.pkl")
fp.estimate(counts=[12, 7, 3, 1, 1, 1], mode="iid", models=models)          # independent draws
words = open("README.md", encoding="utf8").read().lower().split()
fp.estimate(tokens=words, mode="auto", models=models)                       # ordered tokens, mode chosen from the order z-score
kmers = ["acgt"[i % 4] + "acgt"[i // 7 % 4] for i in range(300)]
fp.estimate(counts=[kmers.count(k) for k in set(kmers)], mode="iid", models=models, K=4 ** 2)   # known alphabet size
fp.estimate(counts=[90, 41, 23, 17, 9, 8, 6, 5, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2], mode="singleton_free", models=models)   # counts without the categories seen once
fp.estimate(counts=[12, 7, 3, 1, 1, 1], models=models, repeats=32, interval="family")   # average over 32 thinnings, wider interval
```

Before the first estimate, clone the JVHW code into `third_party/` (see `third_party/README.md`), because this estimate is one of the inputs of the model.

### Which mode and which model

| Data | Call |
|---|---|
| independent draws, or a table of counts | `mode="iid"` |
| a contiguous stretch of a text, program or genome | `mode="stream"` |
| ordered tokens with unknown sampling design | `mode="auto"` |
| independent draws with a known number of possible categories | `mode="iid", K=...` |
| counts without the categories seen once, for example after DADA2 | `mode="singleton_free"` |
| independent draws from a source with at most 20,000 categories | `mode="iid"` with `models/fingerprint_pfn_limited.pkl` in place of `models/fingerprint_pfn.pkl` |
| contiguous stretches of about 1,000 to 5,000 words of prose | `mode="stream"` with `models/fingerprint_pfn_weak_bursts.pkl` |
| contiguous stretches of 10,000 or more words of prose | PYM, `h_pym` in `additional/pym_analytic.py`, which has the lower error on most corpora |
| immune repertoires, 1,000 or more receptors | CWJ, `h_cwj` in `code/base.py`, which has the lower error |
| independent draws, same estimate for every seed | `mode="iid"` with `models/fingerprint_pfn_expected_thinning.pkl` |

PYM and CWJ take the fingerprint of the counts, that is, the observed counts and the number of categories with each count:

```python
import numpy as np, core, base; sys.path.insert(0, "additional"); import pym_analytic
counts = np.unique(words, return_counts=True)[1]; v, m = core.fingerprint(counts)
pym_analytic.h_pym(v, m)                                                    # infinite when no category repeats
base.h_cwj(v, m, counts.sum())
```

`counts` must be whole numbers of observations, not proportions. Samples of several plots, patients or documents are not independent draws from the pooled source,
and their intervals describe the sampling within the pooled data only. Intervals exist for the i.i.d. mode and the stream mode of the main models and for the
model for few categories. For the other variants, `interval` is `None`. The intervals are calibrated and tested for samples of 30 to 30,000 observations.
Estimates from fewer than about 100 observations vary by several tenths of a nat with the random thinning, and `repeats=32` averages over this variation.
`fingerprint_pfn_k_bound.pkl` is the variant for loose upper bounds of the number of categories (up to 100 times the true number), and `fingerprint_pfn_k_nsb.pkl` also
receives the NSB estimate for the given number of categories, which `additional/known_k_nsb.py` computes.

## Layout

| Folder | Content |
|---|---|
| `code/` | library and scripts (`paths.py` sets the data, work and model folders) |
| `robustness/` | scripts for Supplementary Tables 32-42 |
| `additional/` | PYM estimates used in all comparisons, second confirmation set and scripts for Supplementary Tables 48-78 |
| `data/` | input data (see `data/README.md`) |
| `third_party/` | code of further estimators by their authors (see `third_party/README.md`) |
| `models/`, `results/` | output folders |

Main modules: `base.py` (classical estimators, fingerprint and thinning features), `expected_features.py` (expected thinning features), `core.py` (PYM, classical estimates, order features,
task prior and simulated streams), `model.py` (regression model, average of several models, known-alphabet variant and 90% interval),
`evalsets.py` (development and test sets), `analysis.py` and `evaluate.py` (summaries and bootstrap), `plot_figures.py` (figures).

## Reproducing the results

1. Place the data in `data/` and the code of the other estimators in `third_party/`.
2. Simulate the training and held-out tasks: `python code/generate_tasks.py` and `python code/generate_multiscale.py`.
3. Train the two modes, the known-alphabet variant and the 90% intervals: `python code/train.py`.
4. Compute features and classical estimates of the evaluation samples:
   `python code/eval_samples.py dev_iid,test_iid,dev_stream,test_stream`, `python code/eval_confirmation.py` and
   `python code/eval_zipf_languages_kmers.py zipf_mandelbrot,lang,kmer`.
   The PYM estimates of all comparisons follow from `python additional/thinned_windows.py dev_iid,test_iid,dev_stream,test_stream,confirmation`,
   which stores the fingerprints of the samples, and
   `python additional/pym_estimates.py dev_iid,test_iid,dev_stream,test_stream,confirmation,zipf_mandelbrot,lang,kmer,heldout,added_singletons,removed_singletons`.
5. Predict, summarize and compute interval coverage: `python code/evaluate.py`.
6. Draw the figures from the figure data of the article (`code/fig_data.json`, distributed with the Supplementary Software
   of the article): `python code/plot_figures.py code/fig_data.json`.
7. Robustness analyses: `python robustness/perturbed_samples.py iid`, `python robustness/perturbed_samples.py windows`,
   `python robustness/nsb_fixed_k.py`, `python robustness/input_groups_and_priors.py` (three models for each input group and the models
   on changed task priors) and `python robustness/large_samples.py`.
8. Combine the robustness results and print Supplementary Tables 32-41: `python robustness/summarize.py` writes
   `robustness/results.json` from the outputs of steps 2-7, and `python robustness/tables.py` prints the tables from it.
9. Second confirmation set and further comparisons: `python additional/second_confirmation_samples.py streams`, `python additional/second_confirmation_samples.py tables`,
   `python additional/pym_estimates.py second_iid,second_stream`,
   `python additional/further_estimators.py test_iid,confirmation,test_stream,second_stream,second_iid` and `python additional/known_k_bounds.py`.
   `python additional/collect_tables_48_54.py` writes the results to `results/`, and `python additional/tables_48_54.py` prints Supplementary Tables 48-54 from them.
10. Further comparisons:
    - NSB without the number of categories and posterior intervals: `python additional/second_confirmation_samples.py corpora`, `python additional/pym_estimates.py corpora`
      and `python additional/nsb_over_k.py heldout,test_iid,test_stream,confirmation,second_iid,second_stream,corpora`
    - windows and intervals: `python additional/block_coverage.py test_stream,second_stream` and
      `python additional/bootstrap_intervals.py test_iid,confirmation,second_iid,test_stream,second_stream`
    - complete vocabularies, single communities, repertoires and plots, added singletons: `python additional/natural_units.py languages,communities,repertoires,plots,singletons`
    - NSB as an input of the known-alphabet variant: `python additional/training_fingerprints.py` and `python additional/known_k_nsb.py`
    - counts without singletons: `python additional/singleton_free.py features`, `python additional/singleton_free.py train` and
      `python additional/estimated_singletons.py dev_iid,test_iid,confirmation,second_iid`
    - upper limit of the number of categories: `python additional/wider_prior.py tasks` and `python additional/wider_prior.py train`
    - calibration by family and averages over thinnings: `python additional/family_calibration.py` and `python additional/averaged_thinning.py`

    `python additional/collect_tables_55_69.py` writes the results to `results/`, and `python additional/tables_55_69.py` prints Supplementary Tables 55-69 from them.

11. Variants of the task prior, inputs and learners:
    - windows of different length and weak bursts: `python additional/weak_bursts.py tasks`, `python additional/weak_bursts.py train` and `python additional/window_pairs.py`
    - thinning features without random draws: `python additional/expected_thinning.py features`, `python additional/expected_thinning.py train` and `python additional/without_draws.py`
    - task prior with at most 20,000 categories: `python additional/limited_categories.py`, `python additional/limited_intervals.py` and `python additional/few_categories_nsb.py`
    - unseen categories, variation between libraries and equal coverage: `python additional/library_variation.py` and `python additional/equal_coverage.py`
    - Zipf-Mandelbrot laws at further sample sizes: `python additional/zipf_mandelbrot_grids.py samples`, `python additional/pym_estimates.py zipf_mandelbrot_100,zipf_mandelbrot_10000` and `python additional/zipf_mandelbrot_grids.py models`
    - learners of the stream mode and selection of the mode: `python additional/stream_learners.py size`, `python additional/stream_learners.py stream` and `python additional/permutation_rule.py`

    `python additional/collect_tables_70_78.py` writes the results to `results/`, `python additional/tables_70_78.py` prints Supplementary Tables 70-78 from them, and
    `python additional/supplementary_note_values.py` prints the further values given in the Supplementary Notes.

Intermediate files are written to `work/` (or to the folder in the environment variable `FPPFN_WORK`).
All random draws use fixed seeds, so that repeated runs give the same samples and models. The windows of the Python libraries are the exception, because their order depends on the file system (see `data/README.md`).

## Requirements

See `requirements.txt`.

## License

The code is released under the MIT License (see `LICENSE`).
