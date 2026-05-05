# 3. 03_zero_one_inflated

- [3. 03\_zero\_one\_inflated](#3-03_zero_one_inflated)
  - [3.1. The Dataset](#31-the-dataset)
  - [3.2. 1pl\_fit\_diagnostics](#32-1pl_fit_diagnostics)
  - [3.3. beta3\_fit\_diagnostics](#33-beta3_fit_diagnostics)
  - [3.4. betabernoulli\_fit\_diagnostics](#34-betabernoulli_fit_diagnostics)
  - [3.5. beta3bernoulli\_fit\_diagnostics](#35-beta3bernoulli_fit_diagnostics)
  - [3.6. distribution\_compare](#36-distribution_compare)
  - [3.7. Recovery Summary](#37-recovery-summary)

How well do the off-the-shelf IRT recipes (1PL Rasch, Beta3-IRT) and the inflated variants (BetaBernoulli, Beta3Bernoulli) cope when the response matrix has both a zero spike and a one spike? This experiment fits each model on a synthetic Beta3-style matrix where 15% of cells are stamped to exactly 0 and 1% are stamped to exactly 1 after the base draw, then reports headline diagnostics and ability-recovery against the synthetic ground truth.

## 3.1. The Dataset

Hydra config [synthetic_zero_one_inflated.yaml](../../alpasim_metric/configs/datasets/synthetic_zero_one_inflated.yaml) instantiates [ZeroOneInflatedSyntheticDataset](../../alpasim_metric/datasets/synthetic/zero_one_inflated.py) at `n_subjects=30, n_items=120, seed=0`. Each cell is drawn from the Beta3 generator (boundary-hugging shape, `Beta(theta/beta, (1-theta)/(1-beta))`); a single uniform partition then stamps `zero_inflation_rate=0.15` of the cells to exactly 0 and `one_inflation_rate=0.01` to exactly 1, mutually exclusive. Ground-truth `theta` and `beta` (the pre-stamping latents) are saved on `metas_dict["ground_truth"]` so each fit_diagnostics notebook can run an apples-to-apples Spearman recovery check.

## 3.2. 1pl_fit_diagnostics

Single-seed [1pl_irt](../../alpasim_metric/ranking_algorithms/one_pl_irt.py) fit. The notebook ([fit_diagnostics.py](1pl_fit_diagnostics/fit_diagnostics.py)) reports headline classification metrics on the binarized response, predicted-probability split by target, a reliability diagram, and a Spearman recovery check against the synthetic ground-truth `theta`.

## 3.3. beta3_fit_diagnostics

Single-seed [beta3_irt](../../alpasim_metric/ranking_algorithms/beta3_irt.py) fit. The notebook ([fit_diagnostics.py](beta3_fit_diagnostics/fit_diagnostics.py)) reports MAE / RMSE / mean log-lik against the Beta3 mean, residual and PIT histograms, predicted-vs-real, and a Spearman recovery check against the ground-truth `theta`.

## 3.4. betabernoulli_fit_diagnostics

Single-seed [BetaBernoulli (ZIB)](../../alpasim_metric/ranking_algorithms/zoib.py) fit. The notebook ([fit_diagnostics.py](betabernoulli_fit_diagnostics/fit_diagnostics.py)) reports the same diagnostics as Beta3's plus per-route `phi_n`, `pi0_n`, and `pi1_n` histograms, and ends on the apples-to-apples Spearman recovery against the synthetic ground truth.

## 3.5. beta3bernoulli_fit_diagnostics

Single-seed [Zoib3](../../alpasim_metric/ranking_algorithms/zoib3.py) fit. The notebook ([fit_diagnostics.py](beta3bernoulli_fit_diagnostics/fit_diagnostics.py)) is the Beta3-equivalent of `betabernoulli_fit_diagnostics`: residuals against the ZOIB mean `(1 - pi0) * (pi1 + (1 - pi1) * α/(α+β))`, randomized PIT, predicted-vs-real, per-route `gamma_n`, `pi0_n`, and `pi1_n` histograms, and ability + difficulty recovery against the synthetic ground truth.

## 3.6. distribution_compare

A standalone marimo notebook ([distribution_compare.py](distribution_compare/distribution_compare.py)) that loads NavHard's response matrix and the zero-and-one-inflated synthetic dataset (both via their on-disk Hydra configs) and plots overlaid + side-by-side histograms with per-bucket boundary mass. Use it to sanity-check how representative the synthetic dataset is of NavHard's distribution shape before drawing conclusions from `03_zero_one_inflated` results. No sweep needed; just `marimo edit experiments/03_zero_one_inflated/distribution_compare/distribution_compare.py`.

## 3.7. Recovery Summary

Recovery numbers are pending: the previous numbers in this slot were measured on a NavHard-shaped Beta-1PL dataset with a zero spike only. The dataset has since been switched to the boundary-hugging Beta3 generator with both zero (15%) and one (1%) spikes, and the four fit_diagnostics notebooks need to be re-run before the table can be repopulated. Run each `fit_diagnostics_sweep.sh` for one seed, then read `theta` and `b` Spearman ρ off the diagnostics notebook.

| model                 | theta Spearman ρ | difficulty Spearman ρ |
| --------------------- | ---------------: | --------------------: |
| 1PL                   |              TBD |                   TBD |
| Beta3                 |              TBD |                   TBD |
| BetaBernoulli (ZIB)   |              TBD |                   TBD |
| Beta3Bernoulli (ZOIB) |              TBD |                   TBD |
