# 1PL Prototype

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Questions

Can a 1PL-IRT leaderboard on NavHard be trusted? Two sub-questions:

1. **Seed stability.** Does the ranking change when the fit is repeated with a different random seed?
2. **Posterior uncertainty.** The variational fit reports per-unit posterior standard deviation (`score_std`, `difficulty_std`). Is this self-reported uncertainty meaningful, and how does it relate to cross-seed instability?

## Setup

**Data.** NavHard. 51 submissions × 225 routes, binary EPDMS responses after threshold.

**Model.** 1PL (Rasch) with hierarchical priors (population mean and variance of ability and difficulty inferred from data). Fit by mean-field SVI: each ability and each difficulty has an independent Normal variational posterior with learned mean and standard deviation.

To separate hyperparameter choice from seed noise, two Hydra multiruns are run in sequence:

1. Fix the seed, scan hyperparameters. Grid over `epochs`, `lr`, `lr_decay`, and prior family. Select the configuration with the lowest ELBO loss.
2. Fix the hyperparameters from Step 1, scan `seed=range(0, 20)`. This 20-seed sweep is the input to every analysis below.

Loss across the seed sweep is tightly clustered (`mean ≈ 3472, std ≈ 110 (~3%), min 3361, max 3764`). No seed converged to a distinctly worse optimum.

## Findings

### The latent structure is recovered consistently across seeds

Absolute skill and difficulty values are not comparable across seeds: the IRT latent scale is not identified run-to-run. The relevant question is whether seeds agree on the ordering. Pairwise Pearson and Spearman correlations across the 20 seeds are reported in [Table 1](#tab-seed-pair-corr).

:::{table} **Table 1.** Pairwise correlation of point estimates across 20 seeds. Each cell is the mean (or minimum) over the 20 × 19 / 2 = 190 off-diagonal seed pairs. Pearson captures agreement on raw values; Spearman captures agreement on ranks.
:name: tab-seed-pair-corr

| Quantity | Pearson mean | Pearson min | Spearman mean | Spearman min |
|---|---|---|---|---|
| skill (per model) | 0.986 | 0.951 | 0.987 | 0.970 |
| difficulty (per route) | 0.988 | 0.946 | 0.976 | 0.956 |
:::

Every seed pair agrees on the model ordering at Spearman ≥ 0.97 and on the route ordering at Spearman ≥ 0.96. Up to an affine transform of the latent scale, the fit recovers the same structure on every run.

### Rank instability concentrates in densely-ranked regions

High pairwise correlation does not imply identical rankings. Two units with near-identical mean skill can exchange positions across seeds even at correlation above 0.99, because fine-grained ordering is driven by differences below the posterior noise floor.

:::{figure} cell_7.png
:name: fig-rank-spread-hist

**Figure 1.** Distribution of rank spread (max − min across 20 seeds). **Top panel:** per-model ranks (51 bins). **Bottom panel:** per-route ranks (225 bins). Each bar counts the units whose rank varied by that many positions across seeds. Model ranks cluster at low spreads; route ranks have a longer tail, reaching 87 positions.
:::

- Models. Mean rank spread 5.35 positions, median 6, max 14 (out of 51).
- Routes. Mean rank spread 27.9 positions, median 18, max 87 (out of 225).

:::{figure} cell_14.png
:name: fig-rank-minmax

**Figure 2.** Per-team rank across seeds (mean with min-max bars). One row per submission, sorted by mean rank (1 = best). The error bar is the full min-max range over 20 seeds. The six highest and six lowest teams show near-zero spread; interior teams span 5-8 positions.
:::

Two factors bound rank instability at the extremes: the leaderboard endpoints, and the large skill gaps that isolate the top and bottom teams. Instability is largest in the densely-ranked interior, where neighbouring skill estimates fall within the posterior noise floor.

### Posterior uncertainty concentrates at the extremes

The posterior standard deviation is large for low-skill models and hard routes and small elsewhere. Correlations between the aggregated posterior std and the point estimate (or its rank) are summarised in [Table 2](#tab-uncertainty-vs-point).

:::{table} **Table 2.** Correlation of mean posterior uncertainty with the point estimate. Each row is a per-unit correlation across either 51 models (top two rows) or 225 routes (bottom two rows). Uncertainty is the mean `score_std` or `difficulty_std` across the 20 seeds; the point estimate is likewise the mean across seeds.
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

**Figure 3.** Posterior uncertainty vs point estimates (averaged across seeds). **Top row:** per-model mean `score_std` against mean skill (left) and mean rank (right). **Bottom row:** per-route mean `difficulty_std` against mean difficulty (left) and mean difficulty rank (right). Pearson and Spearman correlations are printed in each panel. Uncertainty rises sharply at the low-skill and high-difficulty tails.
:::

The mechanism is response saturation. At the extremes, Bernoulli responses become near-deterministic (a strong model passes every easy route; a weak model fails every hard one). The likelihood carries little information about the latent, and the posterior widens.

The same pattern appears on the leaderboard: error bars at the bottom of the ranking exceed those at the top.

:::{figure} cell_13.png
:name: fig-leaderboard-skill-ci

**Figure 4.** Leaderboard with posterior uncertainty. Teams are ordered by mean skill across seeds (point = mean, horizontal bar = ±1 posterior std). Translucent bell strips show the Gaussian posterior per team. Posterior standard deviations grow toward the bottom of the ranking, and credible intervals overlap heavily among interior teams.
:::

### Posterior uncertainty and rank instability are decoupled

The two diagnostics could plausibly be coupled: models with larger posterior std might also be those whose rank is least stable across seeds. They are not.

:::{figure} cell_15.png
:name: fig-rank-spread-vs-uncertainty

**Figure 5.** Per-model rank spread vs mean posterior uncertainty (51 models, 20 seeds each). **X-axis:** rank spread (max − min across seeds). **Y-axis:** mean `score_std` across seeds.
:::

The observed correlations are not significant: Pearson r = −0.20 (p = 0.16), Spearman r = −0.02 (p = 0.89). The two quantities measure different things:

- Posterior uncertainty is a property of the continuous parameter estimate: the posterior width on the latent scale, conditional on a single run.
- Rank instability depends on the gap to neighbouring skill estimates and on the leaderboard endpoints. A model can have a wide posterior but a stable rank when no neighbour is close (e.g. Baseline: CV at rank 51, pinned by the boundary and a large skill gap), or a tight posterior but an unstable rank when embedded in a crowded region.

As a heuristic, rank instability scales approximately as `posterior_std / local_skill_density`, truncated at the leaderboard endpoints.

### 1PL reorders the baseline ranking

Relative to the baseline ranking (mean EPDMS, `avg_epdms`), the 1PL fit shifts some teams by more than 20 positions, while the five reference baselines (CV, LTF, MLP, NavFormer, ANBC) remain within one position of their baseline rank. `rank_delta` is the signed shift `baseline_rank − mean_1pl_rank` averaged across 20 seeds. Positive values indicate 1PL ranks the team lower than the baseline; negative values, higher.

```{raw} html
:file: rank_delta_table.html
```

**Table 3.** Per-team rank under the `avg_epdms` baseline vs the 20-seed 1PL fit. `rank_delta = baseline_rank − mean_1pl_rank`; `rank_delta_std` is the std of this quantity across seeds. Rows sorted ascending by `rank_delta` (most-promoted-by-1PL first). Colour scale on `rank_delta` is RdYlGn, symmetric around 0.

### Person-fit: hard violations dominate

For each cell $(s, n)$, a confident violation is flagged when the 95% credible intervals on $\theta_s$ and $\beta_n$ (seed-averaged posterior, $z = 1.96$) do not overlap but the observed outcome contradicts the implied ordering:

$$g_{s,n} = \underbrace{\mathbb{1}\!\left[q_{97.5}(\theta_s) < q_{2.5}(\beta_n)\right] \cdot \mathbb{1}\!\left[X_{s,n} > 0.7\right]}_{\text{hard violation: weak model passes hard route}} + \underbrace{\mathbb{1}\!\left[q_{2.5}(\theta_s) > q_{97.5}(\beta_n)\right] \cdot \mathbb{1}\!\left[X_{s,n} < 0.7\right]}_{\text{easy violation: strong model fails easy route}}$$

The global fraction $\frac{1}{SN}\sum_{s,n} g_{s,n}$ is a scalar goodness-of-fit indicator (lower is better).

:::{table} **Table 4.** Person-fit summary across 51 models x 225 routes. Hard violations (weak model passes hard route) outnumber easy violations by 21x.
:name: tab-person-fit

| Violation type | Count | Fraction |
|---|---:|---:|
| Easy (strong fails easy) | 20 | 0.00174 |
| Hard (weak passes hard) | 424 | 0.03695 |
| **Total** | **444** | **0.0387** |
:::

3.87% of model-route cells $(444 / 11475)$ show a confident violation. The asymmetry is structurally expected: with 51 submissions spanning a wide skill range and 225 routes spanning a wide difficulty range, the bulk of floor mismatches arise from weak models clearing hard routes, which is a far more common regime than strong models failing easy routes.

### Item-fit: 76 routes exhibit excess residual variance

For each route $n$, the 1PL model predicts $\hat X_{s,n} = \sigma(\theta_s - \beta_n)$. Two per-item residual summaries are computed:

$$\text{Outfit}_n = \frac{1}{S} \sum_s (X_{s,n} - \hat X_{s,n})^2, \qquad \text{Infit}_n = \frac{\sum_s \hat X_{s,n}(1-\hat X_{s,n})(X_{s,n} - \hat X_{s,n})^2}{\sum_s \hat X_{s,n}(1-\hat X_{s,n})}$$

Outfit is outlier-sensitive; infit down-weights responses far from the ICC inflection point.

:::{figure} cell_20.png
:name: fig-item-fit

**Figure 6.** Distribution of per-route outfit MSE (left) and infit MSE (right) across 225 routes. Both distributions are right-skewed. 76 routes exceed outfit MSE $> 0.15$.
:::

76 of 225 routes (34%) exceed outfit MSE $> 0.15$, indicating more response noise than the Rasch model expects. These routes are candidates for inspection or removal before leaderboard publication.

### Local independence holds broadly; violations are localized to 43 routes

IRT assumes that, conditioning on $\theta_s$, route outcomes are independent. Yen's $Q_3$ tests this by measuring pairwise Pearson correlation of per-item residual vectors:

$$Q_3(n, n') = \mathrm{Corr}_s(X_{s,n} - \hat X_{s,n},\; X_{s,n'} - \hat X_{s,n'})$$

Under a well-fitting model, $\mathbb{E}[Q_3] \approx -1/(S-1) = -0.020$. Pairs more than 0.70 above this baseline (threshold $= 0.680$) share variance the model has not captured.

:::{table} **Table 5.** Yen's $Q_3$ local-independence summary. Expected baseline $\approx -0.020$.
:name: tab-q3

| Statistic | Value |
|---|---:|
| $Q_3$ expected baseline | $-0.020$ |
| Flagging threshold (baseline $+$ 0.70) | $0.680$ |
| Flagged pairs | 48 |
| Routes involved in $\geq 1$ flagged pair | 43 / 225 |
:::

48 route pairs exceed the threshold, involving 43 of 225 routes (19%) ([Table 5](#tab-q3)). Local independence holds for the remaining 182 routes. The flagged routes likely share scenario, map, or traffic-seed structure that produces correlated residuals for reasons outside the 1PL latent dimension: planners succeeding on one variant tend to succeed on the other. These clusters are isolated rather than pervasive; the effective item count is modestly reduced below 225, not severely so.

## Temporal Development

**Question:** How does the 1PL-IRT leaderboard diverge from the `avg_epdms` baseline as submissions arrive chronologically? Does the reordering pattern observed on the full leaderboard appear from the start, or does it build up over time?

**Setup.** NavHard, 47 submissions with a valid `submitted_at` (orphans without metadata are dropped via `datasets.exclude_no_timestamp=true`). 225 routes, binary EPDMS responses after threshold. Two sweeps over every temporal cutoff $k \in \{5, \dots, 47\}$: `1pl_irt` x `seed=range(0,20)` (860 jobs) and `avg_epdms` deterministic (43 jobs). Hyperparameters are those chosen above and committed to `1pl_irt.yaml`.

At each cutoff the slider shows one table. Two distinct deltas appear in each row:

- **`Δ rank` (column):** cross-estimator gap at fixed time. Same delta visualised in [section 1.3.5](#1pl-reorders-the-baseline-ranking).
- **`Δ step` (column):** within-estimator movement across time, i.e. how much 1PL reshuffles the leaderboard as new submissions appear.

| column | definition |
|---|---|
| `Δ step` | 1PL-rank movement since the previous cutoff. `▲ +N` = rose `N`; `▼ -N` = fell `N`; `★` = new entry; `=` = unchanged. Colored navy / burgundy / green. |
| `team` | `<team>-<n>`, where `n` is the submission's 1-based index within its team |
| `baseline_rank` | rank under `avg_epdms` at this cutoff |
| `1pl_rank` | mean rank across 20 seeds under 1PL at this cutoff |
| `Δ rank` | `baseline_rank - 1pl_rank`, averaged across seeds (positive = 1PL promotes the team relative to the baseline). RdYlGn gradient, symmetric around zero |
| `Δ rank std` | seed-std of `baseline_rank - 1pl_rank` at this cutoff |

Rows are sorted ascending by `1pl_rank` (best 1PL team first). **Interesting steps:** 20, 36, 43.

```{raw} html
:file: slider.html
```

## Conclusions

- The fit recovers the same ordering on every seed (pairwise Spearman $\geq 0.97$ for models, $\geq 0.96$ for routes); rank is stable at the extremes and varies by $\sim 5$ positions among interior teams.
- Posterior uncertainty concentrates at low skill and high difficulty (response saturation) and is decoupled from rank instability.
- The 1PL reordering of the baseline is already visible at $k \approx 20$ and does not change materially as further submissions arrive.
- 3.87% of model-route cells show a confident person-fit violation; hard violations dominate 21x. 34% of routes exceed outfit MSE $> 0.15$. 43 of 225 routes (19%) are involved in at least one $Q_3$-flagged pair (threshold = 0.68); violations are localized, not pervasive.
- Prune high-outfit routes. Treat the effective item count as well below 225.
