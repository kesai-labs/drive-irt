# Beta3-IRT Ranking Reliability and Temporal Development

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Questions

Can a $\beta^3$-IRT leaderboard on NavHard be trusted, and how does it evolve as submissions arrive? Three sub-questions:

1. **Seed stability.** Does the ranking change when the fit is repeated under a different random seed?
2. **Posterior uncertainty.** How does the reported `score_std` / `difficulty_std` relate to the point estimate and to cross-seed rank instability?
3. **Temporal development.** How does the $\beta^3$-IRT leaderboard diverge from the `avg_epdms` baseline as submissions accumulate chronologically?

## Setup

**Data.** NavHard, 47 submissions with a valid `submitted_at` (`datasets.exclude_no_timestamp=true`), 225 routes. Raw EPDMS scores in $[0, 1]$. No binarization: $\beta^3$ consumes the continuous matrix directly {cite}`Chen2019AISTATS`.

**Model.** $\beta^3$-IRT with Beta likelihood, variational inference in Pyro. For subject $s$, task $n$:

$$
x_{s,n} \sim \mathrm{Beta}(\alpha_{s,n}, \beta_{s,n}), \quad
\alpha_{s,n} = \left(\frac{\theta_s}{\delta_n}\right)^{a_n}, \quad
\beta_{s,n} = \left(\frac{1 - \theta_s}{1 - \delta_n}\right)^{a_n}
$$

with $\theta_s, \delta_n \in (0, 1)$ (ability, difficulty) and discrimination $a_n$ fixed at $1.0$ (`fixed_a: true`). Mean-field guide: logit-Normal posteriors on $\theta, \delta$ with learned mean and std, plus a delta-method propagation to the displayed $(0, 1)$-space for reporting.

**Sweep.** One Hydra multirun keyed on both seed and temporal cutoff feeds every analysis below:

$$
\text{beta3-irt} \times \text{seed} \in \{0, \ldots, 19\} \times k \in \{5, \ldots, 47\} = 860 \text{ jobs}
$$

plus the deterministic `avg_epdms` baseline sweep (43 jobs, one per cutoff). Reliability analysis uses the full cutoff $k = 47$; temporal analysis uses every cutoff.

## Findings

### Seed agreement is near-perfect on the full leaderboard

Absolute latent values are not comparable across seeds (the latent scale is not identified), so the relevant question is whether seeds agree on the ordering. Pairwise Pearson and Spearman correlations across the 20 seeds at $k = 47$ are reported in [Table 1](#tab-seed-pair-corr-beta3).

:::{table} Table 1. Pairwise correlation of point estimates across 20 seeds at $k = 47$. Each cell is the mean (or minimum) over the $20 \times 19 / 2 = 190$ off-diagonal seed pairs. Pearson on raw values; Spearman on ranks.
:name: tab-seed-pair-corr-beta3

| Quantity | Pearson mean | Pearson min | Spearman mean | Spearman min |
|---|---:|---:|---:|---:|
| skill (per model) | 0.9988 | 0.9978 | 0.9946 | 0.9899 |
| difficulty (per route) | 0.9983 | 0.9978 | 0.9980 | 0.9973 |
:::

Every seed pair agrees on the model ordering at Spearman $\geq 0.990$ and on the route ordering at Spearman $\geq 0.997$. The continuous Beta likelihood extracts essentially identical latent structure on every run.

### Rank spread is tight across the full leaderboard

High correlation is compatible with residual rank exchanges in densely ranked regions: two units with near-identical mean skill can swap positions even when the Spearman coefficient is above 0.99. The rank spread (max − min across 20 seeds) quantifies those exchanges directly ([Figure 1](#fig-rank-spread-hist-beta3)).

:::{figure} cell_10.png
:name: fig-rank-spread-hist-beta3

Figure 1. Rank spread across seeds at $k = 47$. Top: per-model (47 bins). Bottom: per-route (225 bins). Each bar counts the units whose rank varied by that many positions across 20 seeds.
:::

- Models. Mean spread $2.64$ positions, median $2$, max $7$ (out of 47).
- Routes. Mean spread $9.95$ positions, median $10$, max $22$ (out of 225).

### Posterior uncertainty concentrates at high skill and high difficulty

The posterior standard deviation is largest for top models and hard routes, and smallest for weak models and easy routes. Correlations between the aggregated posterior std and the point estimate (or its rank) are summarised in [Table 2](#tab-uncertainty-vs-point-beta3) and visualised in [Figure 2](#fig-uncertainty-vs-point-beta3).

:::{table} Table 2. Correlation of mean posterior uncertainty with point estimate. Uncertainty is the mean `score_std` / `difficulty_std` across the 20 seeds; the point estimate is likewise the mean across seeds. Pearson on raw values; Spearman on ranks.
:name: tab-uncertainty-vs-point-beta3

| Pair | Pearson r | Spearman r |
|---|---:|---:|
| models: uncertainty vs skill | $+0.929$ | $+0.933$ |
| models: uncertainty vs rank (1 = best) | $-0.788$ | $-0.937$ |
| routes: uncertainty vs difficulty | $+0.583$ | $+0.613$ |
| routes: uncertainty vs rank (1 = hardest) | $-0.625$ | $-0.613$ |
:::

:::{figure} cell_14.png
:name: fig-uncertainty-vs-point-beta3

Figure 2. Posterior uncertainty against point estimates (averaged across seeds). Top row: per-model mean `score_std` against mean skill (left) and mean rank (right). Bottom row: per-route mean `difficulty_std` against mean difficulty (left) and mean difficulty rank (right).
:::

The pattern is opposite to what binary-response IRT produces. The mechanism is the delta-method scaling used to report the posterior std in $(0, 1)$-space: the logit-space scale parameter is roughly constant, and after propagation the reported std is dominated by the Jacobian $\sigma(\mu)(1 - \sigma(\mu))$, which peaks near the middle of the ability range and is asymmetric once combined with the fact that the top of the NavHard leaderboard sits above $0.5$ in ability. Skilled models and hard routes are also the units whose responses saturate the Beta likelihood least, so the logit-space scale itself is widest there.

:::{figure} cell_17.png
:name: fig-leaderboard-skill-ci-beta3

Figure 3. Leaderboard with posterior uncertainty at $k = 47$. Teams ordered by mean skill across seeds. Points: mean; horizontal bar: $\pm 1$ posterior std. Translucent Gaussian strips trace the posterior per team. Credible intervals are widest at the top and narrowest at the bottom.
:::

### Rank spread tracks posterior uncertainty moderately

The two diagnostics are related but not interchangeable. Per-model Pearson correlation between posterior std and cross-seed rank spread is $+0.568$ (Spearman $+0.574$): models with wider posteriors also tend to exchange positions more across seeds, but the mapping is noisy ([Figure 4](#fig-rank-spread-vs-uncertainty-beta3)).

:::{figure} cell_19.png
:name: fig-rank-forest-beta3

Figure 4. Per-team rank across seeds at $k = 47$ (mean with min-max bars). One row per submission, sorted by mean rank (1 = best). The top three and bottom two teams are pinned by leaderboard endpoints and a large skill gap; interior teams span 2 to 7 positions.
:::

:::{figure} cell_21.png
:name: fig-rank-spread-vs-uncertainty-beta3

Figure 5. Per-model rank spread vs mean posterior uncertainty at $k = 47$ (47 models, 20 seeds). The dashed OLS fit has slope $+0.0021$ and intercept $+0.032$.
:::

Two factors dampen the linkage. First, the leaderboard endpoints clip spread to zero irrespective of posterior width. Second, rank instability also depends on the gap to neighbouring skill estimates: an isolated unit with a wide posterior can still hold a stable rank.

### Beta3 reorders the baseline ranking

Relative to the `avg_epdms` baseline, the $\beta^3$ fit shifts several teams by up to 10 positions. `rank_delta = baseline_rank − mean_beta3_rank`, averaged across 20 seeds: positive values mean $\beta^3$ promotes the team relative to the baseline, negative values mean it demotes.

```{raw} html
:file: rank_delta_table.html
```

Table 3. Per-team rank: `avg_epdms` baseline vs 20-seed $\beta^3$-IRT at $k = 47$. Sorted ascending by `rank_delta`. RdYlGn gradient on `rank_delta`, symmetric around zero.

The largest reshuffles are $+9.95$ (Davar-4 promoted) and $-10.55$ (HistVLA-4 demoted). Mean $|\text{rank\_delta}| = 2.76$. The five reference baselines sit within $\pm 2$ of their baseline rank.

### Temporal development against the baseline

At each cutoff $k \in \{5, \ldots, 47\}$ the slider below shows one table. Schema:

| column | definition |
|---|---|
| `Δ step` | $\beta^3$-rank movement since the previous cutoff. `▲ +N` = rose $N$; `▼ −N` = fell $N$; `★` = new entry; `=` = unchanged. Colored navy / burgundy / green so winners, losers, and new entries pop visually |
| `team` | `<team>-<n>`, where $n$ is the submission's 1-based index within its team |
| `baseline_rank` | rank under `avg_epdms` at this cutoff |
| `beta3_rank` | mean rank across 20 seeds under $\beta^3$ at this cutoff |
| `Δ rank` | `baseline_rank − beta3_rank`, averaged across seeds. RdYlGn gradient, symmetric around zero |
| `Δ rank std` | seed-std of `baseline_rank − beta3_rank` at this cutoff |

Rows are sorted ascending by `beta3_rank` (best $\beta^3$ team first). The `#` index is the in-sort position and matches the $\beta^3$ rank at this cutoff.

```{raw} html
:file: slider.html
```

## Conclusions

- Up to an affine transform of the latent scale, $\beta^3$ recovers the same ordering on every seed (Spearman $\geq 0.99$ across all $20 \times 19 / 2$ pairs).
- Rank is stable at the leaderboard endpoints. Interior teams span 2 to 7 positions across seeds, materially tighter than binary-response IRT on the same data.
- Posterior uncertainty concentrates at high skill and high difficulty. The correlation is driven by the logit-to-$(0, 1)$ Jacobian and is specific to how $\beta^3$-IRT reports scale in the displayed space.
- Posterior uncertainty and rank spread are moderately coupled (Pearson $+0.568$), enough to use `score_std` as a weak instability proxy but not as a substitute for a cross-seed sweep.
- $\beta^3$ reorders the baseline: interior teams move by up to $\pm 10$ positions, while the reference baselines stay within $\pm 2$ of their `avg_epdms` rank.
- Publish $\beta^3$ rankings averaged over seeds. Collapse adjacent teams whose rank ranges overlap into tied bands.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
