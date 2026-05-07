# Extension: Ranking Spread

```{include} ../_includes/abstracts/08_ranking_uncertainty_quantification.md
:parser: myst_parser.sphinx_
```

## Overview

The input is a set of parameter replicates $\{\theta^{(b)}\}_{b=1}^B$ from the previous chapter. Sources:

| Fitter         | How to get $\{\theta^{(b)}\}$                                       |
| -------------- | ------------------------------------------------------------------- |
| Mean-field SVI | Item bootstrap with refit, or sample from the guide $q_\phi$.       |
| MCMC           | Posterior draws directly.                                            |

Six readouts, ordered from marginal to joint. The first three answer per-subject and per-pair questions; the last three recover joint, decision-theoretic, and stability pictures the first three miss.

| Readout                              | Question                                                          | Coverage           | Reference                                          |
| ------------------------------------ | ----------------------------------------------------------------- | ------------------ | -------------------------------------------------- |
| Per-subject rank CI                  | How uncertain is subject $s$'s rank?                              | Marginal           | {cite}`Chiang2024ICML`                             |
| Top-$k$ inclusion probability        | Is $s$ plausibly top-$k$?                                         | Marginal           | {cite}`LinLouis2006BA`                             |
| Pairwise dominance probability       | Does $i$ beat $j$?                                                | Pairwise           | {cite}`Chiang2024ICML,Avelar2026arXiv`             |
| Simultaneous rank CI                 | Joint coverage across the leaderboard                             | Joint              | {cite}`Klein2020JRSSC,AlMohamad2022Biometrics`     |
| Credible set of orderings            | Which orderings survive? What rank minimises expected loss?       | Joint on orderings | {cite}`Barrientos2023BA,LinLouis2006BA`            |
| Rank stability ($W$, $\tau$, entropy) | How stable is the ordering end-to-end?                            | Global             | {cite}`Goldstein1996JRSSA`                         |

## Why parameter spread is not rank spread

Rank is a non-smooth order statistic of the ability vector. Two consequences follow, and they explain why no closed-form map from $\sigma_{\theta,s}$ to a rank CI exists.

**Rank uncertainty depends on gaps, not on absolute $\sigma$.** Two subjects $3\sigma$ apart never swap; two subjects $0.1\sigma$ apart swap on nearly every replicate. The same per-subject $\sigma$ produces a pinned rank or a noisy rank depending on neighbourhood spacing.

**Boundary effects pin the extremes.** Rank 1 cannot go higher and rank $S$ cannot go lower, so leaderboard ends can carry large $\sigma_{\theta,s}$ but near-zero rank spread. The interior is the opposite: a crowded region produces substantial shuffling at modest $\sigma_{\theta,s}$. {cite}`Barrientos2023BA` formalise this in a hierarchical Bayesian setting and argue that point ranks are misleading in crowded regimes, with credible sets of orderings as the honest fallback.

**Reporting consequence.** Percentile CIs and HDIs on $\theta_s$ are invariant under monotone transforms of the latent scale, so they agree with rank-level inference. Gaussian CIs from variational $\sigma$ are not, and can produce overlaps that disagree with the joint-replicate rank CI. When the two disagree, the replicate-derived rank CI is correct; the Gaussian is the proxy.

## Per-subject rank CI

The workhorse readout: turn each replicate into ranks, then take quantiles per subject.

For $b = 1, \dots, B$:

1. Rank within replicate: $r^{(b)}_s = \mathrm{rank}(-\theta^{(b)}_s)$, with $1$ = best.
2. CI: $\big[Q_{0.025}(r_s^{(1:B)}),\; Q_{0.975}(r_s^{(1:B)})\big]$.

Chatbot Arena reports this and flags pairs as "statistically tied" when their rank CIs overlap {cite}`Chiang2024ICML`.

:::{admonition} Implementation note: the double argsort
:class: note, dropdown

`ranks = (-theta).argsort(axis=1).argsort(axis=1) + 1`. The first `argsort` gives the permutation that sorts $-\theta$ ascending (best first); the second inverts that permutation to yield each subject's rank.
:::

| Piece       | Per-subject rank CI                                                                       |
| ----------- | ----------------------------------------------------------------------------------------- |
| Requires    | $B \ge 500$ for stable 2.5% quantiles                                                     |
| Produces    | One interval per subject                                                                  |
| Coverage    | Marginal. Side-by-side CIs do not jointly cover all true ranks at the stated level.       |
| Cost        | $O(B \cdot S \log S)$                                                                     |
| Limitations | CI-overlap as a significance test is conservative; the pairwise readout below is sharper. |

## Top-$k$ inclusion probability

When the claim is a cut-point ("best driving policy", "top-3", "pass / fail") rather than a full ordering, the right summary is the probability that subject $s$ falls inside the cut:

$$P(\mathrm{rank}_s \le k) = \frac{1}{B}\sum_b \mathbb{1}\big[r^{(b)}_s \le k\big].$$

The headline case $k = 1$ is the probability of being best. A point-best subject whose probability of being best is only 30% is a signal that the "winner" claim is not in the data.

Under $0/1$ loss on "is $s$ in top $k$", the Bayes decision is to include $s$ iff $P(\mathrm{rank}_s \le k) > 0.5$ {cite}`LinLouis2006BA`. In general this set differs from the $k$ subjects with highest point ability.

| Piece          | Top-$k$ inclusion                                                                          |
| -------------- | ------------------------------------------------------------------------------------------ |
| Produces       | Per-subject probability table or a thresholded "plausible top-$k$" set                     |
| Cost           | One counting pass over replicates                                                          |
| When to report | When the claim is a cut-point rather than a full ordering                                  |
| Limitations    | Sensitive to $k$; near the cutoff the decision can flip with small Monte Carlo noise.      |

## Pairwise dominance probability

The cleanest answer to "does $i$ beat $j$?" goes through the abilities, not the ranks:

$$P(\theta_i > \theta_j) = \frac{1}{B}\sum_b \mathbb{1}\big[\theta^{(b)}_i > \theta^{(b)}_j\big].$$

Call $(i, j)$ significant at level $\alpha$ if $P(\theta_i > \theta_j) > 1 - \alpha/2$ or $< \alpha/2$, with Bonferroni or Benjamini-Hochberg over the $S(S-1)/2$ pairs.

Three reasons to prefer this over rank-CI overlap:

1. CI-overlap is conservative. Two subjects can have overlapping rank CIs and still pairwise-dominate at well above 95%.
2. The pairwise matrix is richer than the ordering. Sparsity and antisymmetry diagnose whether the data supports a total order at all.
3. For leaderboards built on utility differences, simultaneous CIs on pairwise differences are the valid target; marginal utility CIs under-cover the induced rank CI {cite}`Avelar2026arXiv`.

Arena renders this matrix directly as its "A significantly better than B" arrows {cite}`Chiang2024ICML`.

| Piece                        | Pairwise dominance                                                                  |
| ---------------------------- | ----------------------------------------------------------------------------------- |
| Produces                     | $S \times S$ matrix of dominance probabilities                                      |
| Multiple-comparison handling | Bonferroni or BH over $S(S-1)/2$ pairs                                              |
| Cost                         | $O(B \cdot S^2)$ counting                                                           |
| Limitations                  | Not a rank by itself; pair with a diagnostic for how sparse the matrix ends up.     |

## Simultaneous rank CIs

Marginal rank CIs do not give joint coverage. With $S = 30$ and marginal 95% intervals, the probability that all 30 cover their true rank is $0.95^{30} \approx 21\%$ in the independent case, and any correlation only widens the worst case. Whenever a claim is about the leaderboard as a whole, report at least one joint interval.

Three constructions:

1. **Bonferroni on replicate quantiles.** Replace per-subject quantile levels $\alpha/2$ and $1 - \alpha/2$ with $\alpha/(2S)$ and $1 - \alpha/(2S)$. Conservative, zero extra code on top of the marginal pass.
2. **KWW joint confidence region** {cite}`Klein2020JRSSC`. Closed-form joint region from simultaneous CIs on the abilities, no bootstrap loop. Implemented in the `RankingProject` R package and used by the US Census Bureau for state rankings.
3. **Tukey HSD on pairwise differences** {cite}`AlMohamad2022Biometrics`. Rank CIs from simultaneous HSD intervals on $\theta_i - \theta_j$. Closed-form from per-subject SEs; scales past $S = 30$ where naive simulation breaks.

| Piece       | Simultaneous rank CI                                                                              |
| ----------- | ------------------------------------------------------------------------------------------------- |
| Requires    | Replicates (Bonferroni) or per-subject SEs with covariance (KWW, HSD)                             |
| Produces    | Rank CIs with joint $1 - \alpha$ coverage across all $S$ subjects                                 |
| Cost        | Bonferroni: free atop the bootstrap. KWW and HSD: closed-form from SEs.                            |
| Limitations | Bonferroni is loose when ranks are correlated; HSD assumes exchangeable errors.                   |

## Credible sets of orderings

The rank we publish is a decision, not a readout, and two reasonable choices disagree when the posterior is skewed:

- **Rank of the posterior mean**: $\hat r_s = \mathrm{rank}(-\hat\theta)$ from the point estimate. Cheap and does not shrink.
- **Posterior expected rank**: $\mathbb{E}[r_s \mid X] = \frac{1}{B}\sum_b r^{(b)}_s$. Shrunk towards the middle, since extreme ranks are rare events for a concentrated posterior.

Under squared-rank loss the Bayes rank is the posterior expected rank; under $0/1$ top-$k$ loss it is the inclusion set above. Report both and flag subjects where they disagree {cite}`LinLouis2006BA`.

A *credible set of orderings* {cite}`Barrientos2023BA` lifts this to the whole leaderboard. Each posterior draw induces one permutation; the $1 - \alpha$ credible set is the smallest set of permutations carrying mass $1 - \alpha$. A large set is the direct statement that the ordering is not identified.

A partial-order summary is often more readable than a list of total orders: report $(i, j)$ as ordered only if $P(\theta_i > \theta_j) > 1 - \alpha$, and leave the rest incomparable. The Hasse diagram shows exactly which sub-rankings the data support {cite}`Goldstein1996JRSSA`.

| Piece          | Credible orderings                                                                                  |
| -------------- | --------------------------------------------------------------------------------------------------- |
| Produces       | A reported rank plus a credible set or partial-order diagram                                        |
| Cost           | Bayes rank: counting pass. Credible set: permutation-count pass.                                    |
| When to report | When rank-of-mean and expected rank disagree, or when a region of the leaderboard is visibly crowded.|

## Rank stability

How much does the ordering wobble across replicates? Two complementary scalars:

$$
W = \frac{12 \sum_s \big(\sum_b r^{(b)}_s - \bar r\big)^2}{B^2 (S^3 - S)},
\qquad
\bar\tau = \frac{2}{B(B-1)} \sum_{b < b'} \tau\big(r^{(b)}, r^{(b')}\big).
$$

Kendall's $W$ summarises concordance across all $B$ replicates as a single $[0, 1]$ number, with $1$ = identical orderings and $0$ = no consensus. The pairwise Kendall's $\tau$ averaged over replicate pairs gives the same intuition on a more familiar scale. Per-subject *rank entropy* localises the wobble: $H_s = -\sum_r \hat p_{s,r} \log \hat p_{s,r}$ over the empirical rank distribution flags which subjects drive it {cite}`Goldstein1996JRSSA`.

Run $W$ across bootstrap replicates for data-side stability and across seeds for training-side stability. If seed $W$ is the smaller, the optimiser is the dominant noise source.

## A bootstrap-consistency caveat

{cite}`HallMiller2009AoS` show that for fixed $S$ as $N \to \infty$, the naive $N$-out-of-$N$ item bootstrap is *not* consistent for rank CIs: it gets the order of magnitude right but not the constant multiplier. The $m$-out-of-$n$ bootstrap with $m \ll N$ restores consistency at the cost of one tuning knob. A cheap sensitivity check: report the $m = N$ naive interval and an $m = N/2$ half-sample interval side by side. If they agree to within reported precision, the inconsistency is not driving the answer.

{cite}`Huang2025arXiv` show that LLM leaderboards built on pairwise preferences are fragile to dropping a small fraction of votes, and formalise worst-case data-dropping robustness for Bradley-Terry rankings. Orthogonal to Hall-Miller, same spirit: rank inference must confront sub-sampling sensitivity directly, not just reported posterior spread.

## Seeds as rank replicates

Seed refits produce one ability vector per seed after linking. Treating the seed-set as replicates and feeding it into the algorithms above yields rank readouts (rank CI, $W$, rank entropy) that capture *training-path* noise rather than *data-side* noise. The two axes are orthogonal; report seed-derived rank summaries alongside, not in place of, the data-side ones.

## Summary

In priority order for the leaderboard:

1. Per-subject rank CI (95%) from $B \ge 500$ item-bootstrap replicates on the SVI fit.
2. Top-1 and top-3 inclusion probability for the headline "best driving policy" claim.
3. Pairwise dominance matrix with Bonferroni over $S(S-1)/2$ pairs. Sharpest significance summary, matches Arena's practice.
4. One simultaneous rank CI (Bonferroni on replicate quantiles, or KWW closed-form) whenever a claim is about the full leaderboard.
5. Kendall's $W$ across bootstrap replicates and across seeds. If seed $W$ is smaller, the optimiser dominates.
6. Credible set of orderings only for the final paper figure, and only if a crowded region makes the point rank suspect.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
