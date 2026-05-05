# 5. 05_navhard_beta

- [5. 05\_navhard\_beta](#5-05_navhard_beta)
  - [5.1. The Sweep](#51-the-sweep)
  - [5.2. seed\_stability](#52-seed_stability)
  - [5.3. vs\_baseline](#53-vs_baseline)
  - [5.4. fit\_accuracy](#54-fit_accuracy)
  - [5.5. Headline Numbers](#55-headline-numbers)

How do the four Beta-family fits (Beta-1PL, Beta3, ZIB, ZOIB) behave on the live NavHard leaderboard? This experiment runs them all (plus the dead-simple `avg_epdms` baseline) under one shared sweep and surfaces three diagnostics: cross-seed stability, agreement with the `avg_epdms` ranking, and per-cell fit accuracy of `X_pred` against `X_obs`.

## 5.1. The Sweep

[fits_sweep.sh](fits_sweep.sh) is the single multirun all three sub-notebooks read from. It fits the four Beta-family algorithms (`beta_irt`, `beta3_irt`, `zoi_beta_irt`, `zoi_beta3_irt`) and the deterministic `avg_epdms` baseline, each at its default config, on `navhard_leaderboard` (91 subjects × 225 items). Each algorithm runs 5 seeds (`range(0, 5)`); for `avg_epdms` the seed is ignored but the duplicate jobs keep the on-disk layout symmetric. Outputs land at `outputs/experiments/05_navhard_beta/fits_sweep/`.

## 5.2. seed_stability

A marimo notebook ([seed_stability.py](seed_stability/seed_stability.py)) that pivots the multirun by algorithm and computes the pairwise cross-seed Pearson and Spearman of the fitted subject scores. Reports `min_*` (worst pair in the 5x5 off-diagonal) and `mean_*`. Also surfaces a per-team rank-range chart (one panel per algorithm) showing how many leaderboard slots each team can swing across the 5 seeds.

## 5.3. vs_baseline

A marimo notebook ([vs_baseline.py](vs_baseline/vs_baseline.py)) that compares each Beta-family fit's seed-averaged subject score to the deterministic `avg_epdms` baseline. Reports per-algorithm Pearson and Spearman vs the baseline plus a scatter panel and a "largest rank disagreements" table that surfaces the teams whose ranking moves most when the per-item structure replaces the column-mean baseline.

## 5.4. fit_accuracy

A marimo notebook ([fit_accuracy.py](fit_accuracy/fit_accuracy.py)) that scores each algorithm's per-cell predicted mean `X_pred` (averaged across the 5 seeds) against the observed response matrix `X_obs`. The per-cell mean varies by algorithm: `sigmoid(theta - b)` for Beta-1PL, `(theta/delta)^gamma` Beta3 form for Beta3, and the inflation-aware variants for ZIB / ZOIB. Reports per-algorithm Pearson, Spearman, MAE, and RMSE plus a hex-bin predicted-vs-real scatter.

## 5.5. Headline Numbers

5 seeds per algorithm at the default HP, on NavHard (91 × 225, mean 0.41, 9.4% exact 0, 0.1% exact 1).

**Seed stability (cross-seed correlations of subject scores):**

| algo  | min Pearson | mean Pearson | min Spearman | mean Spearman |
| ----- | ----------: | -----------: | -----------: | ------------: |
| Beta  |      1.0000 |       1.0000 |       0.9994 |        0.9996 |
| Beta3 |      0.9999 |       1.0000 |       0.9993 |        0.9995 |
| ZIB   |      0.9999 |       1.0000 |       0.9995 |        0.9996 |
| ZOIB  |      0.9999 |       0.9999 |       0.9993 |        0.9995 |

All four are essentially seed-deterministic on NavHard: even the worst seed pair agrees on the leaderboard order to Spearman ≥ 0.999. SVI noise is not the bottleneck.

**Agreement with avg_epdms (seed-averaged subject scores):**

| algo  | Pearson r | Spearman ρ |
| ----- | --------: | ---------: |
| Beta  |    0.9784 |     0.9795 |
| Beta3 |    0.9187 |     0.9350 |
| ZIB   |    0.9504 |     0.9647 |
| ZOIB  |    0.9635 |     0.9792 |

Beta-1PL is closest to the column-mean baseline (≈0.98), Beta3 furthest (≈0.93). The Beta3 per-item gamma is what reweights items the most relative to a flat average; the inflated variants land in between.

**Fit accuracy (per-cell X_pred vs X_obs, seed-averaged):**

| algo  | Pearson r | Spearman ρ |    MAE |   RMSE |
| ----- | --------: | ---------: | -----: | -----: |
| Beta  |    0.6531 |     0.6607 | 0.1740 | 0.2198 |
| Beta3 |    0.6580 |     0.6533 | 0.1722 | 0.2234 |
| ZIB   |    0.6480 |     0.6469 | 0.1739 | 0.2157 |
| ZOIB  |    0.6271 |     0.6311 | 0.1841 | 0.2252 |

Per-cell fit is similar across the four models (Pearson around 0.63 - 0.66). The 9.4% boundary mass at 0 caps how well any of these continuous-mean predictors can reproduce the response matrix; the inflation-aware variants do not pay off here in cell-level prediction even though they reorder the leaderboard relative to `avg_epdms`. The leaderboard-stability question (are these fits trustworthy?) is answered cleanly by 5.2; the value-add question (do they say something different from a column mean?) by 5.3; the cell-level realism question (can they actually reproduce NavHard?) by 5.4.
