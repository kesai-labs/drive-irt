# 01_1pl_prototype

A first end-to-end pass at 1PL-IRT (Rasch) ranking on NavHard, asking the basic questions you should ask before trusting any latent-variable leaderboard: is the fit reasonable, are the estimates stable, do they actually disagree with the simple baseline, and how do those answers shift under different framings of the data.

Each sub-experiment is a self-contained directory (marimo notebook plus the bash scripts that produce its inputs). Run them in the order below. Each script sets a unique Hydra `experiment_name` so outputs land in `outputs/experiments/01_1pl_prototype/<sub_experiment>/<sweep>/`.

## device_benchmark

Wall-time sweep over `device` $\times$ `epochs` on the synthetic dataset (`n_subjects=20`, `n_items=100`), to settle whether the 1PL fit is worth pushing to GPU at this problem size.

| device | epochs | walltime (s) |
|--------|-------:|-------------:|
| cpu    |    200 |         7.06 |
| cpu    |   1000 |        13.46 |
| cpu    |   5000 |        42.42 |
| cpu    |  20000 |       152.92 |
| cuda   |    200 |        10.01 |
| cuda   |   1000 |        22.45 |
| cuda   |   5000 |        87.37 |
| cuda   |  20000 |       324.12 |

**Finding:** on this machine CPU is roughly 2x faster than CUDA across the full epoch range, and the gap widens with epochs rather than closing. The model is tiny (20 $\times$ 100), so per-step kernel-launch overhead dominates GPU compute, and the deterministic-algorithm settings forced by `set_seed` further penalise CUDA. Default to `device=cpu` for 1PL fits at this scale; revisit only if the response matrix grows by a couple of orders of magnitude.

## hp_search

Sweeps `epochs`, `lr`, `lr_decay`, and prior choice (`vague` vs `hierarchical`) and picks the lowest-loss config. The winner gets baked into `alpasim_metric/configs/ranking_algorithms/1pl_irt.yaml` and used by every later sub-experiment.

## seed_stability

Holding the chosen config fixed, the 1PL fit still has one knob left: the seed. This sub-experiment asks how much that knob matters.

- **Across seeds:** rank spread, pairwise Pearson/Spearman of skill and difficulty, posterior std vs observed cross-seed instability, person-fit and item-fit residuals, Yen's $Q_3$ for local independence.
- **Across time:** `1PL` vs `avg_epdms` leaderboards as submissions arrive chronologically, $k = 5..47$. Where does the latent model disagree with the mean baseline, and is that disagreement stable as more data lands.

## auto_threshold

`avg_epdms` is continuous; 1PL needs binary responses, so we threshold. Instead of picking a threshold by hand, the dataset can pick the one that maximises mean per-task Bernoulli entropy. Two questions:

- What threshold gets chosen, and how does it drift as submissions accumulate.
- Once we use it, does the auto-thresholded 1PL leaderboard differ from the baseline more, less, or in a different shape than the hand-thresholded one in `seed_stability`.

## best_per_team

Most teams submit multiple times. Treating each submission as an independent subject inflates the row count and lets a single team dominate the latent ability distribution. This sub-experiment keeps only each team's highest-scoring submission and reruns the seed and temporal analyses, isolating the team-level signal.
