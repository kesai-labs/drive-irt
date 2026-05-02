# 4. 04_beta_prototype

- [4. 04\_beta\_prototype](#4-04_beta_prototype)
  - [4.1. fit\_diagnostics](#41-fit_diagnostics)
  - [4.2. rank\_stability](#42-rank_stability)

A first end-to-end pass at Beta-1PL ranking on NavHard. Beta-1PL keeps the 1PL Rasch latent structure (`mu_{s,n} = sigmoid(theta_s - b_n)`) but replaces the Bernoulli likelihood with a Beta whose mean equals that same sigmoid: `obs ~ Beta(mu * phi, (1 - mu) * phi)`. `phi` is a single global precision scalar (a nuisance parameter, irrelevant to ranking). Continuous responses are modelled directly, no binarization.

Each sub-experiment is a self-contained directory (marimo notebook plus the bash script that produces its inputs). Each script sets a unique Hydra `experiment_name` so outputs land in `outputs/experiments/04_beta_prototype/<sub_experiment>/<sweep>/`.

## 4.1. fit_diagnostics

How well does the Beta-1PL likelihood fit each `(subject, route)` cell? [fit_diagnostics_sweep.sh](fit_diagnostics/fit_diagnostics_sweep.sh) runs one seed at the default `beta_irt.yaml`. The notebook ([fit_diagnostics.py](fit_diagnostics/fit_diagnostics.py)) reads back `theta`, `b`, and `phi`, recomputes `alpha = mu * phi` / `beta = (1 - mu) * phi` per cell, and reports headline error metrics, residual distribution, residual-vs-predicted heteroscedasticity, probability integral transform, predicted-vs-real, and per-subject / per-route residual aggregates.

## 4.2. rank_stability

How many positions does each subject's leaderboard slot drift across seeds at the default config? [rank_sweep.sh](rank_stability/rank_sweep.sh) runs 30 seeds at the default `beta_irt.yaml`. The notebook ([rank_stability.py](rank_stability/rank_stability.py)) ranks subjects (1 = best) and routes (1 = hardest) within each seed, then reports per item:

- `min`, `mean`, `max` rank across the 30 seeds, drawn as a vlines chart sorted by mean rank.
- A histogram of the rank spread `max - min`. A spike at 0 = item never moved; a long right tail = a handful of items can swing many positions.
