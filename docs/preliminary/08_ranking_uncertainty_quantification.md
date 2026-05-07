# Extension: Ranking Spread

```{include} ../_includes/abstracts/08_ranking_uncertainty_quantification.md
:parser: myst_parser.sphinx_
```

## Overview

Given replicates $\{\theta^{(b)}\}_{b=1}^B$ from item-bootstrap refits, posterior draws, or per-seed fits, the question is how to turn ability spread into rank spread. The workhorse is a per-subject rank CI, and that is what the leaderboard module ships today. The rest of the section sketches extensions for specific claims: top-$k$, pairwise dominance, and a partial-order picture for crowded regions.

## Why ability spread is not rank spread

Rank is a non-smooth order statistic, so a per-subject $\sigma_\theta$ does not map cleanly to a per-subject rank CI. Two effects drive the gap. First, gaps decide rank uncertainty, not absolute $\sigma$: two subjects $3\sigma$ apart never swap; two subjects $0.1\sigma$ apart swap on nearly every replicate. Second, boundary effects pin the extremes: rank 1 cannot go higher and rank $S$ cannot go lower, so the ends carry large ability spread but near-zero rank spread, while interior crowded regions shuffle at modest ability spread.

A practical consequence: percentile CIs on $\theta_s$ agree with rank-level inference, but Gaussian CIs from a variational $\sigma$ do not. When the two disagree, the replicate-derived rank CI is the answer.

## Per-subject rank CI

The workhorse readout, and what the `Leaderboard` class in `alpasim_metric/leaderboard/` produces as the `rank_lo` and `rank_hi` columns. Two flavours, selected via `rank_spread_method`:

- `monte_carlo`: sample $\theta_s \sim \mathcal{N}(\mu_s, \sigma_s^2)$ for each subject, rank within each draw, take quantiles per subject. Direct, scales linearly in the number of draws.
- `analytic`: under the same Gaussian assumption, the pairwise win probability is $P(\theta_j > \theta_i) = \Phi\big((\mu_j - \mu_i) / \sqrt{\sigma_i^2 + \sigma_j^2}\big)$. Subject $i$'s rank is $1 + \sum_{j \ne i} \text{Bernoulli}(p_{ij})$, so its mean and variance are closed-form under independence and the band is read off a Gaussian. Closed-form, $O(S^2)$.

The standard deviation fed into either flavour comes from `uncertainty`, set to `posterior` (mean posterior variance), `seed` (between-seed variance, i.e. training-path noise), or `total` (both, via the law of total variance).

Chatbot Arena reports a CI of this kind and flags pairs as "statistically tied" when their intervals overlap {cite}`Chiang2024ICML`. CI overlap is a conservative significance test: two subjects can have overlapping rank CIs and still pairwise-dominate at well above 95%.

For a joint statement across all $S$ subjects, replace the per-subject quantile levels with $\alpha/(2S)$ and $1 - \alpha/(2S)$. This Bonferroni adjustment is conservative but free.

## Top-$k$ inclusion probability

When the claim is a cut-point ("best policy", "top-3", "pass / fail"), report the probability that subject $s$ falls inside the cut, $P(\text{rank}_s \le k)$. Under $0/1$ loss the Bayes decision is to include $s$ iff this exceeds $0.5$ {cite}`LinLouis2006BA`. The plausible top-$k$ set can differ from the $k$ subjects with highest point ability.

## Pairwise dominance probability

The cleanest answer to "does $i$ beat $j$?" goes through the abilities directly, $P(\theta_i > \theta_j)$, with Bonferroni or Benjamini-Hochberg over the $S(S-1)/2$ pairs. The full matrix is sharper than rank-CI overlap and is what Arena renders as its "A significantly better than B" arrows {cite}`Chiang2024ICML,Avelar2026arXiv`.

## Partial-order diagram for crowded regions

When a region is too crowded for any total order to be credible, threshold the pairwise matrix at $1 - \alpha$ and draw the resulting partial order as a Hasse diagram {cite}`Goldstein1996JRSSA,Barrientos2023BA`. Clustered subjects appear as incomparable nodes, which is the honest statement that the data does not support a total order over them.

## Summary

In priority order:

1. Per-subject rank CI from $B \ge 500$ replicates, Bonferroni-adjusted when the claim is leaderboard-wide. The leaderboard module ships this.
2. Top-1 and top-3 inclusion probability for headline cut-point claims.
3. Pairwise dominance matrix for the sharpest significance summary.
4. Partial-order Hasse diagram when a crowded region makes the point rank suspect.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
