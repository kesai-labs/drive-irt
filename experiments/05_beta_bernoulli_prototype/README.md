# 5. 05_beta_bernoulli_prototype

- [5. 05\_beta\_bernoulli\_prototype](#5-05_beta_bernoulli_prototype)
  - [5.1. fit\_diagnostics](#51-fit_diagnostics)
  - [5.2. rank\_stability](#52-rank_stability)
  - [5.3. hp\_search](#53-hp_search)
  - [5.4. rank\_change](#54-rank_change)

A first end-to-end pass at zero-inflated Beta-1PL (ZIB) ranking on NavHard. ZIB extends Beta-1PL ([04_beta_prototype](../04_beta_prototype/)) with an explicit point mass at 0:

- `P(X = 0)        = pi0_n`
- `P(X = x | x>0)  = (1 - pi0_n) * Beta(x; mu * phi_n, (1 - mu) * phi_n)`

where `mu = sigmoid(theta_s - b_n)`, `phi_n` is the per-route Beta precision, and `pi0_n` is the per-route catastrophic-failure rate. Adding the Bernoulli branch decouples "did the planner crash?" from "given it survived, how well did it score?", which removes the systematic underprediction Beta-1PL suffers on NavHard's ~14.6% zero-mass spike.

Each sub-experiment is a self-contained directory (marimo notebook plus the bash script that produces its inputs). Each script sets a unique Hydra `experiment_name` so outputs land in `outputs/experiments/05_beta_bernoulli_prototype/<sub_experiment>/<sweep>/`.

## 5.1. fit_diagnostics

How well does ZIB fit each `(subject, route)` cell? [fit_diagnostics_sweep.sh](fit_diagnostics/fit_diagnostics_sweep.sh) runs one seed at the default `beta_bernoulli.yaml`. The notebook ([fit_diagnostics.py](fit_diagnostics/fit_diagnostics.py)) reads back `theta`, `b`, `phi_n`, `pi0_n`, and reports headline error metrics, residuals against the ZIB mean `(1 - pi0_n) * mu`, residual-vs-predicted heteroscedasticity, randomized PIT (mixture-aware), predicted-vs-real, per-subject and per-route residual aggregates, plus per-route histograms of `phi_n` and `pi0_n`.

## 5.2. rank_stability

How many positions does each subject's leaderboard slot drift across seeds at the default config? [rank_sweep.sh](rank_stability/rank_sweep.sh) runs 30 seeds at the default `beta_bernoulli.yaml`. The notebook ([rank_stability.py](rank_stability/rank_stability.py)) ranks subjects (1 = best) and routes (1 = hardest) within each seed, then reports per item:

- `min`, `mean`, `max` rank across the 30 seeds, drawn as a vlines chart sorted by mean rank.
- A histogram of the rank spread `max - min`. A spike at 0 = item never moved; a long right tail = a handful of items can swing many positions.

## 5.3. hp_search

Find the lowest-loss `beta_bernoulli` config on NavHard. [hp_sweep.sh](hp_search/hp_sweep.sh) runs the same 6 × 3 × 3 × 2 = 108-cell grid as [04_beta_prototype/hp_search](../04_beta_prototype/hp_search/) but with the ZIB likelihood. The notebook ([hp_search.py](hp_search/hp_search.py)) joins per-job `loss.txt` with the resolved Hydra config and sorts ascending by loss; pick the top row and update [beta_bernoulli.yaml](../../alpasim_metric/configs/ranking_algorithms/beta_bernoulli.yaml) before running the rank-stability sweep.

## 5.4. rank_change

How does the ZIB leaderboard differ from the simple `avg_epdms` baseline that ranks subjects by their mean per-route score? Per seed we compute `rank_delta = baseline_rank - zib_rank`, then average and std across the 30 seeds. Positive `rank_delta`: ZIB promoted this subject relative to the simple average. Negative: it demoted them. `rank_delta_std` is the seed-to-seed wobble of the shift.

Because ZIB fits the *continuous* response matrix, the baseline is the natural row-mean (no thresholding), so promotion / demotion against `avg_epdms` reflects two things at once: (1) the difficulty-adjusted Beta likelihood reweights routes, and (2) the explicit zero spike absorbs failure mass that the raw average lumps in with low-but-nonzero scores.

[rank_sweep.sh](rank_change/rank_sweep.sh) runs 30 seeds at the default `beta_bernoulli.yaml` on the default NavHard leaderboard. The notebook ([rank_change.py](rank_change/rank_change.py)) emits a single `RdYlGn`-coloured table sorted ascending by `rank_delta`: subjects ZIB demoted most against `avg_epdms` at the top, subjects ZIB promoted most at the bottom.
