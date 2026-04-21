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

**Data.** NavHard leaderboard, 47 submissions with a valid `submitted_at` (orphan eval dirs dropped via `exclude_no_timestamp=true`), 225 routes. Raw EPDMS scores in $[0, 1]$.

**Criterion.** For candidate $\tau \in [\min(R), \max(R)]$ of the response matrix $R \in \mathbb{R}^{S \times T}$,

$$H(\tau) = \frac{1}{T} \sum_{t=1}^{T} \Big[ -p_t(\tau) \log p_t(\tau) - (1 - p_t(\tau)) \log (1 - p_t(\tau)) \Big],$$

$$p_t(\tau) = \frac{1}{S} \sum_{s=1}^{S} \mathbb{1}\{R_{st} \geq \tau\}.$$

Tasks where every subject passes or every subject fails contribute zero entropy, so maximizing $H$ keeps as many tasks informative as possible.

**Grid.** 201 candidates spaced linearly over $[\min(R), \max(R)] = [0, 1]$ (step $0.005$).

## Findings

### Max-entropy picks $\tau^* = 0.44$ on the full cohort

The entropy curve is unimodal with a single peak at $\tau^* = 0.44$, $H(\tau^*) = 0.572$ nats ([Figure 1](#fig-entropy-curve)). At that cutoff $51.5\%$ of responses are passes, so $\tau^*$ effectively reproduces a median split on this matrix. The curve is near-flat over $\tau \in [0.35, 0.50]$, with $H$ within about $3\%$ of the peak; values outside that band drop sharply because tasks saturate.

:::{figure} cell_4.png
:name: fig-entropy-curve

Figure 1. Mean per-task Bernoulli entropy as a function of the binarization threshold $\tau$, on the full $47 \times 225$ response matrix. Blue curve: $H(\tau)$ at 201 equally-spaced candidates. Red marker: argmax at $\tau^* = 0.44$, $H = 0.572$ nats. The peak sits close to the median of the score distribution and the curve is broad: a $\pm 0.05$ shift in $\tau$ moves the criterion by at most $3\%$.
:::

:::{tip}
A broad peak means the criterion is insensitive to grid spacing and to small perturbations of the matrix. Replacing $\tau^* = 0.44$ with a fixed $\tau = 0.45$ costs less than $1\%$ of $H$.
:::

### $\tau^*$ drifts from 0.22 to 0.44 as submissions accumulate

Re-running the criterion at every temporal cutoff $k \in \{5, \dots, 47\}$ shows that $\tau^*$ is not stable ([Figure 2](#fig-temporal-tau)). It rises in step-wise plateaus: $0.22$ at $k \leq 6$, $0.36$ for $k \in \{9, \dots, 18\}$, $0.39$ for $k \in \{19, \dots, 26\}$, and $0.45$-$0.46$ from $k = 29$ onward. Mean chosen threshold across cutoffs is $0.398$.

:::{figure} cell_7.png
:name: fig-temporal-tau

Figure 2. Chosen $\tau^*$ (maximum-entropy) as a function of the temporal cutoff $k$ (first $k$ submissions by `submitted_at`). Blue line: per-cutoff argmax at grid step $0.01$. Red dashed line: the full-dataset $\tau^* = 0.44$. Mean chosen threshold across cutoffs is $0.398$; range $0.22$ to $0.46$. The threshold doubles from $k = 5$ to $k = 29$ and then plateaus.
:::

The drift reflects the coarseness of the empirical pass-rate distribution. With few submissions the per-task pass rates $p_t$ take only $k + 1$ discrete values in $\{0, 1/k, \dots, 1\}$; a low $\tau$ puts the most mass near the interior, maximizing $H$. As $k$ grows the $p_t$ distribution densifies and the argmax migrates toward the median of the score distribution.

:::{warning}
Any temporal analysis that combines `automatic_threshold: true` with a sweep over `n_first_by_time` is comparing 1PL fits on **different** binarizations. Per-cutoff rank deltas conflate movement of the team with movement of the threshold.
:::

### Auto-threshold 1PL stays close to the baseline

Using the full leaderboard with $\tau^* = 0.44$, a 20-seed 1PL-IRT fit produces a ranking that tracks the `avg_epdms` baseline closely. Across 47 teams the per-team rank shift $\Delta = \text{baseline\_rank} - \overline{\text{1pl\_rank}}$ has mean absolute value $2.59$ positions and spans $[-8.75,\ +7.65]$. 44.7% of teams shift by one position or less; 19.1% shift by five or more; none shift by ten. Cross-seed instability on $\Delta$ is small: mean `rank_delta_std` is $1.11$ and the maximum is $2.48$.

The largest shifts concentrate on a few teams:

- 1PL demotes all three HistVLA submissions (from baseline ranks 3, 14, 16 to 1PL ranks 10.6, 21.6, 24.8). The pattern is consistent with a model that clears easy routes reliably but fails on hard ones: once hard routes carry more weight in the IRT likelihood, HistVLA loses ground.
- 1PL promotes three Davar submissions and SimScale by 6-8 positions. These teams score below the headline leaders on average EPDMS but pass on a larger fraction of hard routes.

```{raw} html
:file: rank_delta_table.html
```

**Table 1.** Per-team rank under the `avg_epdms` baseline vs the 20-seed 1PL-IRT fit with `automatic_threshold=true` ($\tau^* = 0.44$). `rank_delta = baseline_rank − mean_1pl_rank`; positive means 1PL places the team at a better (smaller-numbered) position than the baseline. `rank_delta_std` is the seed-std of this quantity. Rows sorted ascending by `rank_delta` (most demoted by 1PL first). Colour scale on `rank_delta` is RdYlGn, symmetric around zero.

## Conclusions

- On the full 47-submission cohort, max-entropy picks $\tau^* = 0.44$, which effectively reproduces a median split ($51.5\%$ pass rate).
- The entropy peak is broad: a fixed $\tau = 0.45$ recovers within $1\%$ of $H(\tau^*)$ and is a cheap substitute when reproducibility across re-runs matters.
- $\tau^*$ drifts from $0.22$ at $k = 5$ to $0.44$ at $k = 47$ and only stabilizes past $k \approx 30$. For temporal studies, fix the threshold ahead of time; do not combine `automatic_threshold: true` with `n_first_by_time` sweeps.
- Under $\tau^* = 0.44$, the 1PL-IRT ranking and the baseline largely agree: no team moves by more than 9 positions, and 45% stay within 1. The auto threshold promotes teams that clear a larger share of hard routes (Davar, SimScale) at the cost of teams that accumulate score on easy ones (HistVLA).
