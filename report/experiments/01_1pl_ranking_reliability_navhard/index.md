# 1. 1PL-IRT Ranking Reliability on NavHard

**Notebook:** [`notebooks/01_1pl_ranking_reliability_navhard.ipynb`](https://github.com/ln2697/alpasim-metric/blob/main/notebooks/01_1pl_ranking_reliability_navhard.ipynb)

## Question

Can we publish a 1PL-IRT leaderboard on NavHard and trust the order? Two sub-questions:

1. **Seed stability.** If we re-fit with a different random seed, does the ranking change? Is the fitting procedure itself stable?
2. **Posterior uncertainty.** The variational fit reports per-unit posterior standard deviation (`score_std`, `difficulty_std`). Is this self-reported uncertainty meaningful, and how does it relate to cross-seed instability?

## Setup

- **Data.** NavHard. 51 submissions × 225 routes, binary EPDMS responses after threshold.
- **Model.** 1PL (Rasch), hierarchical priors (population mean/variance of ability and difficulty inferred from data rather than fixed), mean-field SVI.
- **Output per seed.** Point estimate (`score`, `difficulty`) + posterior std (`score_std`, `difficulty_std`) for every submission and route.

### Two-step sweep

To separate hyperparameter choice from seed noise we run two Hydra multiruns in sequence:

1. **Step 1: fix the seed, scan hyperparameters.** Grid over `epochs`, `lr`, `lr_decay`, and prior family; pick the config with the lowest ELBO loss at the fixed seed. This config is then frozen in [`alpasim_metric/configs/ranking_algorithms/1pl_irt.yaml`](../../../alpasim_metric/configs/ranking_algorithms/1pl_irt.yaml).
2. **Step 2: fix the hyperparameters, scan seeds.** Re-fit with `seed=range(0, 20)` holding the Step-1 config. This 20-seed sweep is the input to every analysis below.

Loss across the seed sweep is tightly clustered (`mean ≈ 3472, std ≈ 110 (~3%), min 3361, max 3764`), so no seed landed in a clearly worse optimum.

## Findings

### 1. The pattern persists across seeds

Absolute skill and difficulty values are not comparable across seeds, since the IRT latent scale is not identified run-to-run. The relevant question is whether seeds agree on the ordering. Pairwise Pearson and Spearman correlations across the 20 seeds are reported in [Table 1](#tab-seed-pair-corr).

:::{table} Table 1. Pairwise correlation of point estimates across 20 seeds. Each cell is the mean (or minimum) over the 20 × 19 / 2 = 190 off-diagonal seed pairs. Pearson captures agreement on raw values; Spearman captures agreement on ranks.
:name: tab-seed-pair-corr

| Quantity | Pearson mean | Pearson min | Spearman mean | Spearman min |
|---|---|---|---|---|
| skill (per model) | 0.986 | 0.951 | 0.987 | 0.970 |
| difficulty (per route) | 0.988 | 0.946 | 0.976 | 0.956 |
:::

Every seed pair agrees on the model ordering at Spearman ≥ 0.97 and on the route ordering at Spearman ≥ 0.96. Up to an affine transform of the latent scale, the fit recovers the same structure on every run.

### 2. Rank spread is concentrated in the middle of the pack

High pairwise correlation does not imply identical rankings. Teams with near-identical mean skill can exchange positions across seeds even at correlations above 0.99, because the ordering at a fine resolution is driven by differences below the posterior noise floor.

:::{figure} cell_7.png
:name: fig-rank-spread-hist

Figure 1. Distribution of rank spread (max − min across 20 seeds). Top panel: per-model ranks (51 bins). Bottom panel: per-route ranks (225 bins). Each bar is the number of units whose rank varied by that many positions across seeds. Model ranks cluster at low spreads (most models shift by ≤6 positions); route ranks have a much longer tail, reaching a max spread of 87 positions.
:::

- **Models.** Mean rank spread **5.35** positions, median **6**, max **14** (out of 51).
- **Routes.** Mean rank spread **27.9** positions, median **18**, max **87** (out of 225).

:::{figure} cell_14.png
:name: fig-rank-minmax

Figure 2. Per-team rank across seeds (mean with min–max bars). One row per submission, sorted by mean rank (1 = best). The error bar is the full min–max range over 20 seeds. The top ~6 and bottom ~6 teams have near-zero spread; the middle band wobbles by 5–8 positions.
:::

Rank instability is bounded at the extremes by the leaderboard endpoints and by the large skill gaps separating top/bottom teams from the rest; it is maximised in the dense middle region where neighbouring skill estimates lie within the posterior noise floor.

### 3. Posterior uncertainty concentrates on the extremes

The mean-field posterior standard deviation is large for low-skill models and hard routes and small elsewhere. Correlations between the aggregated posterior std and the point estimate (or its rank) are summarised in [Table 2](#tab-uncertainty-vs-point).

:::{table} Table 2. Correlation of mean posterior uncertainty with the point estimate. Each row is a per-unit correlation across either 51 models (top two rows) or 225 routes (bottom two rows). Uncertainty is the mean `score_std` or `difficulty_std` across the 20 seeds; the point estimate is likewise the mean across seeds.
:name: tab-uncertainty-vs-point

| Pair | Pearson r | Spearman r |
|---|---|---|
| models: uncertainty vs skill | −0.951 | −0.894 |
| models: uncertainty vs rank (1 = best) | +0.849 | +0.891 |
| routes: uncertainty vs difficulty | +0.928 | +0.972 |
| routes: uncertainty vs rank (1 = hardest) | −0.976 | −0.971 |
:::

:::{figure} cell_11.png
:name: fig-uncertainty-vs-point

Figure 3. Posterior uncertainty vs point estimates (averaged across seeds). Top row: per-model mean `score_std` against mean skill (left) and mean rank (right). Bottom row: per-route mean `difficulty_std` against mean difficulty (left) and mean difficulty rank (right). Pearson and Spearman correlations are printed in each panel. Uncertainty increases sharply at the low-skill and high-difficulty tails.
:::

The mechanism is response saturation: at the extremes of the skill/difficulty distribution, Bernoulli responses become near-deterministic (a strong model passes every easy route, a weak model fails every hard one), the likelihood provides limited information about the latent, and the posterior widens.

The same pattern is visible on the real leaderboard: the error bars at the bottom of the ranking are larger than those at the top.

:::{figure} cell_13.png
:name: fig-leaderboard-skill-ci

Figure 4. Leaderboard with posterior uncertainty. Teams are ordered by mean skill across seeds (point = mean, horizontal bar = ±1 posterior std). Translucent bell strips visualise the Gaussian posterior per team. Posterior standard deviations grow toward the bottom of the ranking, and credible intervals overlap heavily in the middle of the pack.
:::

### 4. Posterior uncertainty and rank instability are decoupled

The two diagnostics above could be dependent: it is plausible that models with larger posterior std are also the ones whose rank is least stable across seeds. In our data they are not related.

:::{figure} cell_15.png
:name: fig-rank-spread-vs-uncertainty

Figure 5. Per-model rank spread vs mean posterior uncertainty (51 models, 20 seeds each). X-axis: the model's rank spread (max − min across seeds). Y-axis: its mean `score_std` across seeds.
:::

The observed correlations are not significant: Pearson r = −0.20 (p = 0.16), Spearman r = −0.02 (p = 0.89).

The two quantities measure different things:

- **Posterior uncertainty** (per unit) is a property of the continuous parameter estimate: the posterior width of skill on its latent scale, conditional on a given run.
- **Rank instability** depends on the gap to neighbouring skill estimates and on the leaderboard endpoints. A model can have wide posterior but stable rank if no neighbour is close (e.g. Baseline: CV at rank 51, pinned by the boundary and a large skill gap), and a tight posterior but unstable rank if it is embedded in a crowded region.

As a heuristic: rank instability scales approximately as posterior_std / local_skill_density, truncated at the leaderboard endpoints.

## Conclusions

:::{important}
**The 1PL fit on NavHard is reliable for ranking, with caveats.**

- Cross-seed Spearman ≥ 0.97: the ordering is reproducible.
- The top ~6 and bottom ~6 positions are stable across seeds.
- The middle of the pack (ranks ~10–40) is not reliably ordered at single-position resolution; mean rank spread is ~5 positions.
:::

### How to publish the leaderboard

1. **Rank by mean skill across seeds.** Averaging over the 20 seeds removes most estimator-side noise at negligible cost. Single-seed rankings should not be published.
2. **Do not use rank instability to re-rank.** It is a diagnostic of the estimator and benchmark discrimination, not a property of the models being compared.
3. **Collapse indistinguishable teams into tied bands.** Posterior credible intervals overlap heavily in the middle of the pack. Recommended procedure: sort by mean skill, walk top to bottom, and merge adjacent teams whose credible intervals overlap. This avoids the chain-merging pathology of full connected-component clustering, where one wide-CI team can glue together an entire tier.
4. **Pairwise dominance** (`P(skill_A > skill_B)` from posterior samples) is the principled alternative if we move from mean-field point estimates to NUTS or another sampler that produces draws.

### What this says about NavHard

The middle-of-pack wobble is data-driven rather than estimator-driven: tightly packed mean skills and a limited per-team data budget. Estimator tuning will not sharpen it. The remediations are on the benchmark side: more or harder routes, or richer response data (continuous EPDMS via $\beta^3$-IRT in place of the binarised 1PL likelihood).
