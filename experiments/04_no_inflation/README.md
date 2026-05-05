# 4. 04_no_inflation

- [4. 04\_no\_inflation](#4-04_no_inflation)
  - [4.1. The Dataset](#41-the-dataset)
  - [4.2. beta3\_fit\_diagnostics](#42-beta3_fit_diagnostics)
  - [4.3. beta\_fit\_diagnostics](#43-beta_fit_diagnostics)
  - [4.4. Recovery Summary](#44-recovery-summary)

How well do Beta3-IRT and the simpler Beta-1PL recover the synthetic ground truth on a clean, well-specified Beta3 response matrix with no zero spike and no one spike? This is the apples-to-apples sanity counterpart of `03_zero_one_inflated`: same `30 x 120` shape, same Beta3 base draw, just no boundary stamping. The two fit_diagnostics notebooks report headline diagnostics and ability + difficulty recovery against the synthetic ground truth.

## 4.1. The Dataset

Hydra config [synthetic_no_inflation.yaml](../../alpasim_metric/configs/datasets/synthetic_no_inflation.yaml) instantiates [IRTSyntheticDataset](../../alpasim_metric/datasets/synthetic/irt.py) at `n_subjects=30, n_items=120, seed=0, mode=beta`. Each cell is drawn from the 1PL Beta-IRT generator: `theta_s, b_n ~ Uniform(-1, 1)`, `mu = sigmoid(theta - b)`, `obs ~ Beta(mu * phi, (1 - mu) * phi)` at `phi = 30`. The bounded latent range and high `phi` together pin every per-cell Beta concentration above 3.6, so each Beta is strictly unimodal around its mean and the marginal histogram is a smooth bell with thin tails (no boundary spikes, every cell strictly in (0, 1)). Ground-truth `theta` and `b` are saved on `metas_dict["ground_truth"]["theta"]` and `["beta"]` so each fit_diagnostics notebook can run a Spearman recovery check. This is well-specified for Beta-1PL and misspecified-but-mild for Beta3 (no per-item gamma in the generator).

## 4.2. beta3_fit_diagnostics

Single-seed [beta3_irt](../../alpasim_metric/ranking_algorithms/beta3_irt.py) fit at the default config (per-item `gamma_n`, paper-faithful recipe). The notebook ([fit_diagnostics.py](beta3_fit_diagnostics/fit_diagnostics.py)) reports the response distribution, MAE / RMSE / mean log-lik against the Beta3 mean, residual and PIT histograms, predicted-vs-real, a per-item gamma histogram, and Spearman recovery against ground-truth `theta` and `b`. Beta3 is mildly misspecified here (the data has no per-item gamma); per-item gamma can absorb the extra slack so PIT should still look near uniform and Spearman near +1.

## 4.3. beta_fit_diagnostics

Single-seed [beta_irt](../../alpasim_metric/ranking_algorithms/beta_irt.py) fit at the default config (per-item `phi_n`, hierarchical priors). The notebook ([fit_diagnostics.py](beta_fit_diagnostics/fit_diagnostics.py)) reports the same diagnostics as Beta3's, plus a per-item phi histogram. Beta-1PL is the well-specified fit on this generator (matched mean `sigmoid(theta - b)` and matched Beta likelihood); fitted `phi_n` should cluster around the data-generating `phi = 10`.

## 4.4. Recovery Summary

Single-seed (seed=0) at the default HP, on the 30 x 120 clean 1PL Beta dataset (no zero spike, no one spike, every cell strictly in (0, 1)).

| model | theta Spearman ρ | difficulty Spearman ρ |
| ----- | ---------------: | --------------------: |
| Beta3 |           0.9920 |                0.9936 |
| Beta  |           0.9907 |                0.9938 |

Both models recover ranking near-perfectly. Beta is well-specified here and Beta3 is the mildly-misspecified fit (no per-item gamma in the data); per-item gamma still absorbs the slack so the two are within seed noise on Spearman. Where they actually diverge is in fit quality (PIT, residual-vs-predicted, mean log-lik): the per-cell diagnostics in each notebook are the place to read off the cost of Beta3's extra exponent on data that does not need it.
