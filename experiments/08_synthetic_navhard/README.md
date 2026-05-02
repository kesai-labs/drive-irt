# 8. 08_synthetic_navhard

- [8. 08\_synthetic\_navhard](#8-08_synthetic_navhard)
  - [8.1. The Dataset](#81-the-dataset)
  - [8.2. 1pl\_fit\_diagnostics](#82-1pl_fit_diagnostics)
  - [8.3. beta3\_fit\_diagnostics](#83-beta3_fit_diagnostics)
  - [8.4. betabernoulli\_fit\_diagnostics](#84-betabernoulli_fit_diagnostics)
  - [8.5. beta3bernoulli\_fit\_diagnostics](#85-beta3bernoulli_fit_diagnostics)
  - [8.6. distribution\_compare](#86-distribution_compare)
  - [8.7. Recovery Summary](#87-recovery-summary)

Same set of model fits and diagnostics as [06_bad_data](../06_bad_data/), but on a synthetic dataset whose response distribution mimics NavHard's (interior-concentrated unimodal mass with a small zero spike) instead of the boundary-hugging Beta3 generator that 06 used. Tests the same models on a more realistic distribution shape. No HP-search sub-experiments: each fit_diagnostics script bakes in the best HP found by a one-off sweep on this dataset (same grid as 06, results not preserved as a notebook).

## 8.1. The Dataset

A new Hydra config [synthetic_navhard.yaml](../../alpasim_metric/configs/datasets/synthetic_navhard.yaml) instantiates [SyntheticDataset](../../alpasim_metric/datasets/synthetic/dataset.py) in the new `mode="navhard"`: latent ability `theta_s ~ Normal(0, 1)` and difficulty `b_n ~ Normal(0, 1)` on the real line, cell mean `mu = sigmoid(theta - b)`, and response drawn from `Beta(mu * phi, (1 - mu) * phi)` with `phi=10`. Catastrophic-failure noise is layered on via `zero_inflation_rate=0.094` (matches NavHard's empirical zero rate).

The result is a 30 × 120 matrix with **mean 0.42, std 0.30, 9.5% zero rate**, with about 64% of mass in [0.2, 0.8], directly comparable to NavHard's own (mean 0.41, std 0.28, 9.4% zero rate, 65% in [0.2, 0.8]). See section 8.6 for the full bucket-level comparison.

## 8.2. 1pl_fit_diagnostics

Single-seed [1pl_irt](../../alpasim_metric/ranking_algorithms/one_pl_irt.py) fit at the best baked-in HP (`epochs=2000, lr=0.1, lr_decay=0.999, priors=vague, threshold=0.7`). The notebook ([fit_diagnostics.py](1pl_fit_diagnostics/fit_diagnostics.py)) reports headline classification metrics, predicted-probability split, reliability diagram, and ability + difficulty recovery against ground truth.

## 8.3. beta3_fit_diagnostics

Single-seed [beta3_irt](../../alpasim_metric/ranking_algorithms/beta3_irt.py) fit at the best baked-in HP (`epochs=1000, lr=0.01, lr_decay=0.999, gamma_per_item=false`). Reports MAE / RMSE / mean log-lik against the Beta3 mean, residual and PIT histograms, predicted-vs-real, and ability + difficulty recovery.

## 8.4. betabernoulli_fit_diagnostics

Single-seed [BetaBernoulli (ZIB)](../../alpasim_metric/ranking_algorithms/beta_bernoulli.py) fit at the default `beta_bernoulli.yaml` config. The notebook ([fit_diagnostics.py](betabernoulli_fit_diagnostics/fit_diagnostics.py)) reports the same diagnostics as Beta3's plus per-route `phi_n` and `pi0_n` histograms.

## 8.5. beta3bernoulli_fit_diagnostics

Single-seed [Beta3BernoulliIrt](../../alpasim_metric/ranking_algorithms/beta3_bernoulli.py) at the default `beta3_bernoulli.yaml` config. Beta3-equivalent of 8.4 with per-route `gamma_n` + `pi0_n` histograms.

## 8.6. distribution_compare

A standalone notebook ([distribution_compare.py](distribution_compare/distribution_compare.py)) that loads NavHard's response matrix and `synthetic_navhard` (both via their on-disk Hydra configs) and plots overlaid + side-by-side histograms with per-bucket boundary mass.

## 8.7. Recovery Summary

| model | theta Spearman ρ | difficulty Spearman ρ |
|---|---:|---:|
| 1PL | 0.986 | 0.955 |
| Beta3 | **0.839** | 0.938 |
| BetaBernoulli (ZIB) | 0.995 | 0.993 |
| Beta3Bernoulli (ZIB) | 0.996 | 0.993 |

**Compared to [06_bad_data](../06_bad_data/) (where Beta3 hit 0.931):** Beta3 collapses harder on the NavHard-like dataset (theta drops 0.93 → 0.84) because the interior-concentrated distribution gives Beta3's gamma-flattening trick less room to absorb the zero spike. The two ZIB models recover almost perfectly (≥ 0.99 on both axes) and are virtually indistinguishable, confirming that gamma adds no value over ZIB on top of the 1PL skeleton on this distribution shape. 1PL with threshold=0.7 stays robust (Spearman 0.986).

The takeaway: when the data really looks like NavHard rather than 06's bimodal-boundary stress test, plain Beta3 is the worst choice and ZIB-flavor models are the cleanest. 1PL is still the lowest-effort robust option.
