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

Single-seed [BetaBernoulli (ZIB)](../../alpasim_metric/ranking_algorithms/zoi_beta_irt.py) fit. The notebook ([fit_diagnostics.py](betabernoulli_fit_diagnostics/fit_diagnostics.py)) reports the same diagnostics as Beta3's plus per-route `phi_n`, `pi0_n`, and `pi1_n` histograms, and ends on the apples-to-apples Spearman recovery against the synthetic ground truth.

## 3.5. beta3bernoulli_fit_diagnostics

Single-seed [ZoiBeta3Irt](../../alpasim_metric/ranking_algorithms/zoi_beta3_irt.py) fit. The notebook ([fit_diagnostics.py](beta3bernoulli_fit_diagnostics/fit_diagnostics.py)) is the Beta3-equivalent of `betabernoulli_fit_diagnostics`: residuals against the ZOIB mean `(1 - pi0) * (pi1 + (1 - pi1) * α/(α+β))`, randomized PIT, predicted-vs-real, per-route `gamma_n`, `pi0_n`, and `pi1_n` histograms, and ability + difficulty recovery against the synthetic ground truth.

## 3.6. distribution_compare

A standalone marimo notebook ([distribution_compare.py](distribution_compare/distribution_compare.py)) that loads NavHard's response matrix and the zero-and-one-inflated synthetic dataset (both via their on-disk Hydra configs) and plots overlaid + side-by-side histograms with per-bucket boundary mass. Use it to sanity-check how representative the synthetic dataset is of NavHard's distribution shape before drawing conclusions from `03_zero_one_inflated` results. No sweep needed; just `marimo edit experiments/03_zero_one_inflated/distribution_compare/distribution_compare.py`.

## 3.7. Recovery Summary

Single-seed (seed=0) at the baked-in HP, on the 30 × 120 zero-and-one-inflated Beta3 dataset (15% zero spike, 1% one spike).

| model                 | theta Spearman ρ | difficulty Spearman ρ |
| --------------------- | ---------------: | --------------------: |
| 1PL                   |           0.9849 |                0.9566 |
| Beta3                 |           0.9604 |                0.9356 |
| BetaBernoulli (ZIB)   |           0.9875 |                0.9775 |
| Beta3Bernoulli (ZOIB) |           0.9902 |                0.9781 |

ZOIB tops both axes. BetaBernoulli (zero-spike only, no one-branch) is within noise of ZOIB on this dataset: the one-spike at 1% is small enough that the Beta tail can absorb it without much harm to ranking. Beta3 without an inflation branch is the worst on both axes, the expected pattern of $\gamma$ collapsing to fit the boundary mass. 1PL with threshold=0.7 stays competitive on the binary signal but trails the inflated-Beta variants on difficulty recovery.
