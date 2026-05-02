# 2. 02_2pl_prototype

- [2. 02\_2pl\_prototype](#2-02_2pl_prototype)
  - [2.1. seed\_stability](#21-seed_stability)
  - [2.2. fit\_accuracy](#22-fit_accuracy)

A first end-to-end pass at 2PL-IRT (per-route discrimination) ranking on NavHard. Compared with [01_1pl_prototype](../01_1pl_prototype/README.md), the 2PL adds a per-item slope $a_n$ so the likelihood becomes $Y_{s,n} \sim \mathrm{Bernoulli}(\sigma(a_n \cdot (\theta_s - \delta_n)))$. The two sub-experiments below mirror 01.5 and 01.13 and ask the same first questions for the new model: are the estimates stable across seeds (now including the new discrimination axis), and how well does the binarized leaderboard reproduce.

Each sub-experiment is a self-contained directory (marimo notebook plus the bash script that produces its inputs). Run them in order. Each script sets a unique Hydra `experiment_name` so outputs land in `outputs/experiments/02_2pl_prototype/<sub_experiment>/<sweep>/`.

## 2.1. seed_stability

20 seeds at the default `2pl_irt.yaml` ([seed_sweep.sh](seed_stability/seed_sweep.sh)). The notebook ([seed_stability.py](seed_stability/seed_stability.py)) computes pairwise cross-seed correlations of subject scores, route difficulties, and per-route discriminations, then reports `{min,mean}_pearson` and `{min,mean}_spearman` per axis. The `route_discrimination` row is the canary for whether the new per-route slope `a_n` is identified at NavHard's S, N: a per-item slope is much harder to pin down than a difficulty, so this is where 2PL is most likely to break down.

## 2.2. fit_accuracy

How well does the 2PL Bernoulli likelihood reproduce the binarized leaderboard at the default config? The fit binarizes each cell at `threshold` (default 0.7) and models $Y_{s,n} \sim \mathrm{Bernoulli}(\sigma(a_n \cdot (\theta_s - \delta_n)))$; this sub-experiment reads back $\theta, \delta, a$, recomputes $p_{s,n} = \sigma(a_n \cdot (\theta_s - \delta_n))$, and reports cell-level classification metrics, calibration, and per-row breakdowns at a single seed.

[fit_accuracy_sweep.sh](fit_accuracy/fit_accuracy_sweep.sh) runs one seed at the default `2pl_irt.yaml`. The notebook ([fit_accuracy.py](fit_accuracy/fit_accuracy.py)) reports headline metrics, predicted-probability and reliability diagrams, an ROC curve, a per-route discrimination histogram, and per-subject / per-route accuracy + F1 tables sorted worst-fit-first. The per-route table also surfaces the fitted `a_n`, so you can see whether the worst-fit routes are low-slope (model gave up) or high-slope (mis-calibrated).
