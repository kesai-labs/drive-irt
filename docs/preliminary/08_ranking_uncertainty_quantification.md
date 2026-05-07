# Extension: Ranking Spread

```{include} ../_includes/abstracts/08_ranking_uncertainty_quantification.md
:parser: myst_parser.sphinx_
```

## Overview

Rank is a non-smooth order statistic, so a per-subject $\sigma_\theta$ does not map cleanly to a per-subject rank CI. Two effects drive the gap. First, gaps decide rank uncertainty, not the absolute $\sigma$: two subjects $3\sigma$ apart never swap; two subjects $0.1\sigma$ apart swap between two random seeds. Second, boundary effects pin the extremes: rank 1 cannot go higher and rank $S$ cannot go lower, so the ends carry large ability spread but near-zero rank spread, while crowded interior regions shuffle at modest ability spread.

## Per-subject rank CI

This is the workhorse readout, and what the `Leaderboard` class in `alpasim_metric/leaderboard` produces as the `rank_lo` and `rank_hi` columns. Two flavours are available, selected via `rank_spread_method`:

- `monte_carlo`: sample $\theta_s \sim \mathcal{N}(\mu_s, \sigma_s^2)$ for each subject, rank within each draw, and take quantiles per subject. Direct, and scales linearly in the number of draws.
- `analytic`: under the same Gaussian assumption, the pairwise win probability is $P(\theta_j > \theta_i) = \Phi\big((\mu_j - \mu_i) / \sqrt{\sigma_i^2 + \sigma_j^2}\big)$. Subject $i$'s rank is $1 + \sum_{j \ne i} \text{Bernoulli}(p_{ij})$, so its mean and variance are closed-form under independence and the band is read off a Gaussian. Closed-form, at $O(S^2)$ cost.

Chatbot Arena reports a CI of this kind and flags pairs as "statistically tied" when their intervals overlap {cite}`Chiang2024ICML`. CI overlap is a conservative significance test: two subjects can have overlapping rank CIs and still pairwise-dominate at well above the 95% level.

## Top-$k$ inclusion probability

When the claim is a cut-point ("best policy", "top-3", "pass / fail"), report the probability that subject $s$ falls inside the cut, $P(\text{rank}_s \le k)$. Under $0/1$ loss, the Bayes decision is to include $s$ iff this probability exceeds $0.5$ {cite}`LinLouis2006BA`. The plausible top-$k$ set can differ from the $k$ subjects with the highest point ability.

## Pairwise dominance probability

The cleanest answer to "does $i$ beat $j$?" goes through the abilities directly, $P(\theta_i > \theta_j)$, with Bonferroni or Benjamini-Hochberg correction over the $S(S-1)/2$ pairs. The full matrix is sharper than rank-CI overlap and is what Arena renders as its "A significantly better than B" arrows {cite}`Chiang2024ICML,Avelar2026arXiv`.

## Partial-order diagram for crowded regions

When a region is too crowded for any total order to be credible, threshold the pairwise matrix at $1 - \alpha$ and draw the resulting partial order as a Hasse diagram {cite}`Goldstein1996JRSSA,Barrientos2023BA`. Clustered subjects appear as incomparable nodes, which is the honest statement that the data do not support a total order over them.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
