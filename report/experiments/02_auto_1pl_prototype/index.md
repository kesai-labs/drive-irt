# Auto-1PL Prototype

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Questions

Can a 1PL-IRT leaderboard on NavHard with automatically chosen binarization threshold be trusted, and how does it evolve as submissions arrive? Four sub-questions:

1. **Threshold selection.** What threshold does the max-entropy criterion pick on the full 47-submission cohort, and is it stable as submissions accumulate?
2. **Seed stability.** Does the ranking change when the fit is repeated under a different random seed?
3. **Posterior uncertainty.** How does the reported `score_std` / `difficulty_std` relate to the point estimate and to cross-seed rank instability?
4. **Temporal development.** How does the auto-threshold 1PL leaderboard diverge from the `avg_epdms` baseline as submissions accumulate chronologically?

## Setup

**Data.** NavHard, 47 submissions with a valid `submitted_at` (`datasets.exclude_no_timestamp=true`), 225 routes. Raw EPDMS scores in $[0, 1]$.

**Threshold criterion.** For candidate $\tau \in [\min(R), \max(R)]$ of the response matrix $R \in \mathbb{R}^{S \times T}$,

$$H(\tau) = \frac{1}{T} \sum_{t=1}^{T} \Big[ -p_t(\tau) \log p_t(\tau) - (1 - p_t(\tau)) \log (1 - p_t(\tau)) \Big], \quad p_t(\tau) = \frac{1}{S} \sum_{s=1}^{S} \mathbb{1}\{R_{st} \geq \tau\}.$$

Tasks where every subject passes or every subject fails contribute zero entropy. Grid: 201 candidates linearly spaced over $[0, 1]$.

**Model.** 1PL (Rasch) with hierarchical priors. Fit by mean-field SVI: each ability and each difficulty has an independent Normal variational posterior. Hyperparameters are those chosen in [the 1PL Prototype](../01_1pl_prototype/index.md) and committed to `1pl_irt.yaml`.

**Sweeps.**

- Full-cutoff reliability: `1pl_irt` x `seed=range(0,20)` with `datasets.automatic_threshold=true` (20 jobs).
- Temporal development: `1pl_irt` x `seed=range(0,20)` x `n_first_by_time=range(5,48)` with `datasets.automatic_threshold=true` (860 jobs).
- Baseline: `avg_epdms` deterministic x `n_first_by_time=range(5,48)` (43 jobs).

## Findings

### Max-entropy picks $\tau^* = 0.44$

Unimodal peak at $\tau^* = 0.44$, $H = 0.572$ nats, $51.5\%$ pass rate, effectively a median split ([Figure 1](#fig-entropy-curve)).

:::{figure} cell_4.png
:name: fig-entropy-curve

Figure 1. Mean per-task Bernoulli entropy vs threshold $\tau$ on the $47 \times 225$ response matrix.
:::

### $\tau^*$ drifts as submissions accumulate

$\tau^*$ rises in step-wise plateaus: $0.22$ at $k \leq 6$, $0.36$ for $k \in [9, 18]$, $0.39$ for $k \in [19, 26]$, $0.45$-$0.46$ from $k = 29$ onward ([Figure 2](#fig-temporal-tau)). With few submissions the per-task pass rates $p_t$ take only $k + 1$ discrete values; the argmax migrates toward the median as the distribution densifies.

:::{figure} cell_7.png
:name: fig-temporal-tau

Figure 2. Chosen $\tau^*$ vs temporal cutoff $k$. Red dashed line: full-dataset $\tau^* = 0.44$.
:::

:::{warning}
Combining `automatic_threshold: true` with a sweep over `n_first_by_time` compares 1PL fits on **different** binarizations.
:::

### Auto-threshold 1PL vs the baseline

```{raw} html
:file: rank_delta_table.html
```

**Table 1.** Per-team rank: `avg_epdms` baseline vs 20-seed 1PL with $\tau^* = 0.44$. `rank_delta = baseline_rank - mean_1pl_rank` (positive = 1PL promotes). Sorted by `rank_delta` ascending. RdYlGn on `rank_delta`, symmetric around zero.

### Seed agreement is consistent across the full leaderboard

Absolute skill and difficulty values are not comparable across seeds (the IRT latent scale is not identified run-to-run). The relevant question is whether seeds agree on the ordering. Pairwise Pearson and Spearman correlations across the 20 seeds are reported in [Table 2](#tab-seed-pair-corr-auto).

:::{table} Table 2. Pairwise correlation of point estimates across 20 seeds at the full cutoff. Each cell is the mean (or minimum) over the $20 \times 19 / 2 = 190$ off-diagonal seed pairs. Pearson on raw values; Spearman on ranks.
:name: tab-seed-pair-corr-auto

| Quantity | Pearson mean | Pearson min | Spearman mean | Spearman min |
|---|---:|---:|---:|---:|
| skill (per model) | (see figure) | | | |
| difficulty (per route) | (see figure) | | | |
:::

### Rank spread is concentrated at interior teams

:::{figure} cell_13.png
:name: fig-rank-spread-hist-auto

Figure 3. Rank spread across seeds (max minus min). Top: per-model. Bottom: per-route. Each bar counts the units whose rank varied by that many positions across 20 seeds.
:::

### Posterior uncertainty concentrates at low skill and high difficulty

:::{figure} cell_17.png
:name: fig-uncertainty-vs-point-auto

Figure 4. Posterior uncertainty against point estimates (averaged across seeds). Top row: per-model mean `score_std` against mean skill (left) and mean rank (right). Bottom row: per-route mean `difficulty_std` against mean difficulty (left) and mean difficulty rank (right).
:::

The pattern mirrors the manual-threshold 1PL: uncertainty is largest for low-skill models and hard routes (response saturation reduces the information available to the likelihood).

### Leaderboard with posterior uncertainty

:::{figure} cell_20.png
:name: fig-leaderboard-skill-ci-auto

Figure 5. Leaderboard at the full cutoff. Teams ordered by mean skill across seeds. Points: mean; horizontal bar: plus/minus 1 posterior std. Translucent Gaussian strips trace the posterior per team. Credible intervals overlap heavily among interior teams.
:::

:::{figure} cell_21.png
:name: fig-rank-forest-auto

Figure 6. Per-team rank across seeds (mean with min-max bars). One row per submission, sorted by mean rank (1 = best).
:::

### Posterior uncertainty and rank spread are not tightly coupled

:::{figure} cell_22.png
:name: fig-rank-spread-vs-uncertainty-auto

Figure 7. Per-model rank spread vs mean posterior uncertainty. The dashed OLS fit captures the overall trend.
:::

The two diagnostics measure different things. Posterior uncertainty reflects the posterior width on the latent scale; rank instability depends on the gap to neighbouring skill estimates and on the leaderboard endpoints.

## Temporal Development

At each cutoff $k \in \{5, \dots, 47\}$ the slider below shows one table. The same schema as in [the 1PL Prototype](../01_1pl_prototype/index.md#temporal-development): `Δ step` encodes rank movement since the previous cutoff; `Δ rank` is the cross-estimator gap relative to `avg_epdms`. Because the binarization threshold changes with $k$ (see [section above](#tau-drifts-as-submissions-accumulate)), the `Δ rank` column reflects both the estimator difference and the threshold difference.

```{raw} html
:file: slider.html
```

## Conclusions

- Max-entropy picks $\tau^* = 0.44$ on the full cohort, effectively a median split.
- $\tau^*$ drifts from $0.22$ at $k = 5$ to $0.44$ at $k = 47$ and stabilizes past $k \approx 30$. Do not combine `automatic_threshold: true` with `n_first_by_time` sweeps.
- Seed stability and uncertainty structure mirror the manual-threshold 1PL: high pairwise Spearman correlation, uncertainty concentrated at the extremes, rank spread largest in densely-ranked interior regions.
- Automatic and manual thresholds do not agree. The downstream choice (which threshold to fix, or whether to switch to a continuous likelihood such as $\beta^3$-IRT) requires a separate decision.
