# 6. 06_bad_data

- [6. 06\_bad\_data](#6-06_bad_data)
  - [6.1. The Dataset](#61-the-dataset)
  - [6.2. 1pl\_hp\_search](#62-1pl_hp_search)
  - [6.3. beta3\_hp\_search](#63-beta3_hp_search)
  - [6.4. 1pl\_fit\_diagnostics](#64-1pl_fit_diagnostics)
  - [6.5. beta3\_fit\_diagnostics](#65-beta3_fit_diagnostics)
  - [6.6. betabernoulli\_fit\_diagnostics](#66-betabernoulli_fit_diagnostics)
  - [6.7. beta3bernoulli\_fit\_diagnostics](#67-beta3bernoulli_fit_diagnostics)
  - [6.8. distribution\_compare](#68-distribution_compare)

How well do the off-the-shelf IRT recipes (1PL Rasch, Beta3-IRT) cope when the response matrix has a NavHard-style zero spike? This experiment fits each model against a synthetic Beta3-style matrix where 15% of cells are stamped to exactly 0 after the base draw, then asks the hyperparameter sweep to maximize the within-model fit.

## 6.1. The Dataset

A new Hydra config [synthetic_zero_inflated.yaml](../../alpasim_metric/configs/datasets/synthetic_zero_inflated.yaml) instantiates [SyntheticDataset](../../alpasim_metric/datasets/synthetic/dataset.py) with `mode=beta`, `n_subjects=30`, `n_items=120`, `seed=0`, and the new `zero_inflation_rate=0.15` knob. Each cell is independently stamped to 0 with probability 0.15 after the base Beta draw, which gives ~17% empirical zero mass (the baseline Beta has a small zero tail of its own). Ground-truth `theta` and `beta` are still saved on `metas_dict["ground_truth"]` so downstream recovery checks can use them.

## 6.2. 1pl_hp_search

[hp_sweep.sh](1pl_hp_search/hp_sweep.sh) sweeps `epochs x lr x lr_decay x priors x threshold` for [1pl_irt](../../alpasim_metric/ranking_algorithms/one_pl_irt.py). The binarization `threshold` is included because it interacts strongly with the zero spike: zeros land on the "fail" side at every threshold, but mid-band cells flip across thresholds and the loss landscape shifts with them. The notebook ([hp_search.py](1pl_hp_search/hp_search.py)) reads each job's `loss.txt` and resolved Hydra config, sorts by loss, and additionally reports the best config per threshold (the only fair within-target comparison).

## 6.3. beta3_hp_search

[hp_sweep.sh](beta3_hp_search/hp_sweep.sh) sweeps `epochs x lr x lr_decay x gamma_per_item` for [beta3_irt](../../alpasim_metric/ranking_algorithms/beta3_irt.py). The notebook ([hp_search.py](beta3_hp_search/hp_search.py)) sorts by Beta NLL and additionally reports the best config per `gamma_per_item` mode (per-item gamma_n vs the global scalar) so you can see whether per-item discrimination pulls its weight on zero-inflated data.

## 6.4. 1pl_fit_diagnostics

Once `1pl_hp_search` completes, copy its top row into [fit_diagnostics_sweep.sh](1pl_fit_diagnostics/fit_diagnostics_sweep.sh) (replace the `__BEST_*__` placeholders) and run it for a single seed at the chosen config. The notebook ([fit_diagnostics.py](1pl_fit_diagnostics/fit_diagnostics.py)) loads the result and reports headline classification metrics on the binarized response, predicted-probability split by target, a reliability diagram, and a Spearman recovery check against the synthetic ground-truth `theta`.

## 6.5. beta3_fit_diagnostics

Mirror of 6.4 for Beta3: copy the top row from `beta3_hp_search` into [fit_diagnostics_sweep.sh](beta3_fit_diagnostics/fit_diagnostics_sweep.sh) and run it. The notebook ([fit_diagnostics.py](beta3_fit_diagnostics/fit_diagnostics.py)) reports MAE / RMSE / mean log-lik against the Beta3 mean, residual and PIT histograms, predicted-vs-real, and a Spearman recovery check against the ground-truth `theta`.

## 6.6. betabernoulli_fit_diagnostics

Single-seed [BetaBernoulli (ZIB)](../../alpasim_metric/ranking_algorithms/beta_bernoulli.py) fit on the same dataset at the default `beta_bernoulli.yaml` config (no separate HP sweep, since the model's defaults were already tuned on real NavHard). The notebook ([fit_diagnostics.py](betabernoulli_fit_diagnostics/fit_diagnostics.py)) reports the same diagnostics as Beta3's fit_diagnostics plus per-route `phi_n` and `pi0_n` histograms, and ends on the apples-to-apples Spearman recovery against the synthetic ground truth.

## 6.7. beta3bernoulli_fit_diagnostics

Single-seed [Beta3BernoulliIrt](../../alpasim_metric/ranking_algorithms/beta3_bernoulli.py) fit on the same dataset at the default `beta3_bernoulli.yaml` config. The notebook ([fit_diagnostics.py](beta3bernoulli_fit_diagnostics/fit_diagnostics.py)) is the Beta3-equivalent of `betabernoulli_fit_diagnostics`: residuals against the ZIB mean `(1 - pi0_n) * α/(α+β)`, randomized PIT, predicted-vs-real, per-route `gamma_n` + `pi0_n` histograms, and ability + difficulty recovery against the synthetic ground truth.

**Recovery summary across all four models** (15% zero-inflated synthetic, 30 subjects × 120 items):

| model | theta Spearman ρ | difficulty Spearman ρ |
|---|---:|---:|
| 1PL | 0.983 | 0.958 |
| Beta3 | 0.931 | 0.961 |
| BetaBernoulli (ZIB) | 0.986 | 0.981 |
| Beta3Bernoulli (ZIB) | 0.984 | 0.981 |

Adding the ZIB Bernoulli-at-0 branch to Beta3 fixes the ability-recovery hit (0.931 → 0.984) and matches BetaBernoulli on both axes, so Beta3's per-item gamma doesn't add value over the ZIB fix on this dataset, but it's at least no longer being damaged by zero-inflation.

## 6.8. distribution_compare

A standalone marimo notebook ([distribution_compare.py](distribution_compare/distribution_compare.py)) that loads NavHard's response matrix and the synthetic zero-inflated dataset (both via their on-disk Hydra configs), then plots overlaid + side-by-side histograms and reports per-bucket boundary mass. Use it to sanity-check how representative the synthetic dataset is of NavHard's distribution shape before drawing conclusions from `06_bad_data` results. No sweep needed; just `marimo edit experiments/06_bad_data/distribution_compare/distribution_compare.py`.

## Comparing 1PL vs Beta3

Loss values are *not* directly comparable between the two sweeps: 1PL's loss is the negative Bernoulli log-likelihood after binarization, Beta3's is the negative Beta log-likelihood on the continuous data. To compare apples-to-apples, take each model's best config, fit a single seed at it, and compute a common metric on the original (continuous) response matrix, e.g. RMSE between `X_obs` and the model's predicted mean (`sigmoid(theta - b)` for 1PL; `sigmoid(theta_loc) / (sigmoid(theta_loc) + ...)` for Beta3 via its alpha/beta).
