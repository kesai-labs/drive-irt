# Temporal Development of the Baseline-vs-1PL Table

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Question

How does the 1PL-IRT leaderboard diverge from the `avg_epdms` baseline as submissions arrive chronologically? Does the reordering pattern observed on the full leaderboard in [experiment 1](../01_1pl_ranking_reliability_navhard/index.md#1pl-reorders-the-baseline-ranking) appear from the start, or does it build up over time?

## Setup

**Data.** NavHard, 47 submissions with a valid `submitted_at` (orphans without metadata are dropped via `datasets.exclude_no_timestamp=true`). 225 routes, binary EPDMS responses after threshold.

**Sweeps.** For every temporal cutoff $k \in \{5, \dots, 47\}$:

1. `1pl_irt` × `seed=range(0,20)` — 860 Hydra jobs.
2. `avg_epdms` (deterministic) — 43 jobs.

Hyperparameters are the ones chosen in [experiment 1](../01_1pl_ranking_reliability_navhard/index.md).

## Interactive table

At each cutoff the slider shows one table. Schema:

| column | definition |
|---|---|
| `Δ step` | 1PL-rank movement since the previous cutoff. `▲ +N` = rose `N`; `▼ −N` = fell `N`; `★` = new entry; `=` = unchanged. Colored navy / burgundy / green so winners, losers, and new entries pop visually |
| `team` | `<team>-<n>`, where `n` is the submission's 1-based index within its team |
| `baseline_rank` | rank under `avg_epdms` at this cutoff |
| `1pl_rank` | mean rank across 20 seeds under 1PL at this cutoff |
| `Δ rank` | `baseline_rank − 1pl_rank`, averaged across seeds (positive = 1PL promotes the team relative to the baseline). RdYlGn gradient, symmetric around zero |
| `Δ rank std` | seed-std of `baseline_rank − 1pl_rank` at this cutoff |

Two distinct deltas live on this table:

- **`Δ rank` (column)** — cross-estimator gap at fixed time. Same delta visualised in [experiment 1, section 1.3.5](../01_1pl_ranking_reliability_navhard/index.md#1pl-reorders-the-baseline-ranking).
- **`Δ step` (column)** — within-estimator movement across time, i.e. how much 1PL reshuffles the leaderboard as new submissions appear.

Rows are sorted ascending by `1pl_rank` (best 1PL team first). The `#` index is the in-sort position and matches the 1PL rank at this cutoff.

**Interesting steps:** 20, 36, 43.

```{raw} html
:file: slider.html
```
