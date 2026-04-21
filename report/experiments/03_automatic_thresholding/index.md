# Automatic Thresholding on NavHard

**Notebook:** [`notebooks/03_automatic_thresholding.ipynb`](https://github.com/ln2697/alpasim-metric/blob/main/notebooks/03_automatic_thresholding.ipynb)

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Question

The `navhard_leaderboard` dataset now supports `automatic_threshold: true`, which picks the binarization cutoff by maximizing the mean per-task Bernoulli entropy of the resulting 0/1 response matrix. Three sub-questions:

1. **Final leaderboard.** What threshold does the criterion pick on the full 47-submission cohort?
2. **Temporal stability.** Does the chosen threshold drift as submissions accumulate?
3. **Downstream effect.** How different is the 1PL-IRT leaderboard under the auto threshold from the `avg_epdms` baseline?

## Setup

NavHard leaderboard, 47 submissions with a valid `submitted_at`, 225 routes. Raw EPDMS scores in $[0, 1]$. For candidate $\tau \in [\min(R), \max(R)]$ of the response matrix $R \in \mathbb{R}^{S \times T}$,

$$H(\tau) = \frac{1}{T} \sum_{t=1}^{T} \Big[ -p_t(\tau) \log p_t(\tau) - (1 - p_t(\tau)) \log (1 - p_t(\tau)) \Big], \quad p_t(\tau) = \frac{1}{S} \sum_{s=1}^{S} \mathbb{1}\{R_{st} \geq \tau\}.$$

Tasks where every subject passes or every subject fails contribute zero entropy. Grid: 201 candidates linearly spaced over $[0, 1]$.

## Findings

### Max-entropy picks $\tau^* = 0.44$ on the full cohort

Unimodal peak at $\tau^* = 0.44$, $H = 0.572$ nats, $51.5\%$ pass rate, effectively a median split ([Figure 1](#fig-entropy-curve)). The peak is broad: a fixed $\tau = 0.45$ is within $1\%$ of $H(\tau^*)$.

:::{figure} cell_4.png
:name: fig-entropy-curve

Figure 1. Mean per-task Bernoulli entropy vs threshold $\tau$ on the $47 \times 225$ response matrix.
:::

### $\tau^*$ drifts from 0.22 to 0.44 as submissions accumulate

$\tau^*$ rises in step-wise plateaus: $0.22$ at $k \leq 6$, $0.36$ for $k \in [9, 18]$, $0.39$ for $k \in [19, 26]$, $0.45$-$0.46$ from $k = 29$ onward ([Figure 2](#fig-temporal-tau)). With few submissions the per-task pass rates $p_t$ take only $k + 1$ discrete values; the argmax migrates toward the median as the distribution densifies.

:::{figure} cell_7.png
:name: fig-temporal-tau

Figure 2. Chosen $\tau^*$ vs temporal cutoff $k$. Red dashed line: full-dataset $\tau^* = 0.44$.
:::

:::{warning}
Combining `automatic_threshold: true` with a sweep over `n_first_by_time` compares 1PL fits on **different** binarizations. Per-cutoff rank deltas conflate team movement with threshold movement.
:::

### Auto-threshold 1PL stays close to the baseline

```{raw} html
:file: rank_delta_table.html
```

**Table 1.** Per-team rank: `avg_epdms` baseline vs 20-seed 1PL with $\tau^* = 0.44$. `rank_delta = baseline_rank − mean_1pl_rank` (positive = 1PL promotes). Sorted by `rank_delta` ascending. RdYlGn on `rank_delta`, symmetric around zero.

## Conclusions

- Max-entropy picks $\tau^* = 0.44$ on the full cohort, effectively a median split.
- $\tau^*$ drifts from $0.22$ at $k = 5$ to $0.44$ at $k = 47$ and stabilizes past $k \approx 30$. Do not combine `automatic_threshold: true` with `n_first_by_time` sweeps.
- Automatic and manual thresholds do not agree. New problem: which threshold to choose? Or switch to $\beta^3$
