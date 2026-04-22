# IRT: Ranking Uncertainty Quantification

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Overview

A rank-order comparison of systems needs more than a point rank read off the fitted abilities. Different leaderboard claims want different intervals: "how uncertain is this rank", "is this system plausibly top-3", "does A beat B with significance", "is the ordering stable as a whole". This page covers the readouts that answer each of these, taking replicates $\{\theta^{(b)}\}_{b=1}^B$ from a parameter-uncertainty pipeline as input.

The input shape is fixed:

| Parameter-uncertainty output                                 | Path to rank readouts                                                                          |
| ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| $B$ replicates $\{\theta^{(b)}\}$ (bootstrap, NUTS draws)    | Rank inside each replicate, then post-process                                                  |
| Gaussian SE on each $\hat\theta_s$ (variational $\sigma$)    | Draw $\theta^{(b)} \sim \mathcal{N}(\hat\theta, \hat\Sigma)$, then proceed as above            |

Six readouts, ordered from lightest to most information-rich. Rows one through three are the working summaries a leaderboard shows; rows four through six recover the joint, decision-theoretic, and stability pictures the first three miss.

| Readout                              | Question it answers                                             | Coverage          | Primary references                                   |
| ------------------------------------ | --------------------------------------------------------------- | ----------------- | ---------------------------------------------------- |
| Per-subject rank percentile CI       | How uncertain is subject $s$'s rank?                            | Marginal          | {cite}`Chiang2024ICML`                               |
| Top-$k$ inclusion probability        | Is $s$ plausibly top-$k$? Who is plausibly best?                | N/A               | {cite}`LinLouis2006BA`                               |
| Pairwise dominance probability       | Does $i$ beat $j$ with significance?                            | Pairwise          | {cite}`Chiang2024ICML,Avelar2026arXiv`               |
| Simultaneous rank CI                 | Joint coverage across the whole leaderboard                     | Joint             | {cite}`Klein2020JRSSC,AlMohamad2022Biometrics`       |
| Credible set of orderings            | Which total rankings survive? What rank minimises expected loss? | Joint on orderings | {cite}`Barrientos2023BA,LinLouis2006BA`              |
| Rank stability ($\tau$, $W$, entropy) | How stable is the ordering end-to-end?                          | N/A               | {cite}`Goldstein1996JRSSA`                           |

## Per-subject rank percentile CI

Given $\{\theta^{(b)}\}_{b=1}^B$, rank CIs are one sort and one quantile.

**Algorithm.** For $b = 1, \dots, B$:

1. Rank subjects within replicate $b$: $r^{(b)}_s = \mathrm{rank}(-\theta^{(b)}_s)$, with $1$ = best.
2. Per-subject rank CI: $\big[Q_{0.025}(r_s^{(1:B)}),\; Q_{0.975}(r_s^{(1:B)})\big]$.

Chatbot Arena uses this readout and flags pairs as "statistically tied" when their rank CIs overlap {cite}`Chiang2024ICML`.

:::{admonition} Implementation note: the double argsort
:class: note, dropdown

The standard one-liner `ranks = (-theta).argsort(axis=1).argsort(axis=1) + 1` does the rank step: the first `argsort` gives the index permutation that sorts $-\theta$ ascending (best first); the second inverts that permutation to yield each subject's rank.
:::

| Piece       | Per-subject rank CI                                                                       |
| ----------- | ----------------------------------------------------------------------------------------- |
| Requires    | $B$ ability replicates; $B \ge 500$ for stable 2.5% quantiles                             |
| Produces    | One interval per subject                                                                  |
| Coverage    | Marginal only. Side-by-side CIs do not jointly contain all true ranks at the stated level. |
| Cost        | $O(B \cdot S \log S)$                                                                     |
| Limitations | CI-overlap as a significance test is conservative; the pairwise readout below is sharper  |

## Top-$k$ inclusion probability

Count replicates:

$$P(\mathrm{rank}_s \le k) = \frac{1}{B}\sum_b \mathbb{1}\big[r^{(b)}_s \le k\big].$$

Headline special case $k = 1$: the probability of being best. Useful because a leaderboard can have a point-best subject whose PBB is only 30%, a signal that the "winner" claim is not supported by the data.

Under a $0/1$ loss on "is $s$ in top $k$", the Bayes decision is to include $s$ iff $P(\mathrm{rank}_s \le k) > 0.5$ {cite}`LinLouis2006BA`. This is a different set in general from the $k$ subjects with highest point ability.

| Piece          | Top-$k$ inclusion                                                                                       |
| -------------- | ------------------------------------------------------------------------------------------------------- |
| Produces       | Per-subject probability table or a thresholded "plausible top-$k$" set                                  |
| Cost           | One counting pass over replicates                                                                       |
| When to report | Whenever the claim is a cut-point (best, medalists, pass/fail) rather than a full ordering              |
| Limitations    | Sensitive to the choice of $k$; near the cutoff the decision can flip with small bootstrap Monte Carlo noise |

## Pairwise dominance probability

Estimate

$$P(\theta_i > \theta_j) = \frac{1}{B}\sum_b \mathbb{1}\big[\theta^{(b)}_i > \theta^{(b)}_j\big]$$

for every pair. Call pair $(i, j)$ significant at level $\alpha$ if $P(\theta_i > \theta_j) > 1 - \alpha/2$ or $< \alpha/2$, with Bonferroni or Benjamini-Hochberg applied over the $S(S-1)/2$ pairs.

Three reasons to prefer this over rank-CI overlap:

1. CI-overlap is conservative. Two subjects can have overlapping rank CIs and yet pairwise-dominate at well above 95%.
2. The pairwise matrix $P$ is a richer object than the ordering: sparsity and antisymmetry diagnose whether the data supports a total order at all.
3. For leaderboards built on utility differences, simultaneous CIs on pairwise differences are the valid target; marginal utility CIs under-cover the induced rank CI {cite}`Avelar2026arXiv`.

Arena renders this matrix directly as its "A significantly better than B" arrows {cite}`Chiang2024ICML`.

| Piece                        | Pairwise dominance                                                              |
| ---------------------------- | ------------------------------------------------------------------------------- |
| Produces                     | $S \times S$ matrix of dominance probabilities                                  |
| Multiple-comparison handling | Bonferroni or BH over $S(S-1)/2$ pairs                                          |
| Cost                         | $O(B \cdot S^2)$ counting                                                        |
| Limitations                  | Not a rank by itself; pair with a diagnostic for how sparsely the matrix is filled |

## Simultaneous rank CIs

Per-subject rank CIs at level $1 - \alpha$ do not give joint coverage. With $S = 30$ and marginal 95% CIs, the probability that all 30 CIs cover their true rank is $0.95^{30} \approx 21\%$ in the independent case, and any correlation between ranks only complicates the worst case.

Three constructions adjust for this:

1. Bonferroni on replicate quantiles. Replace the per-subject quantile levels $\alpha/2$ and $1 - \alpha/2$ with $\alpha/(2S)$ and $1 - \alpha/(2S)$. Conservative, zero extra code on top of the per-subject CI.
2. KWW joint confidence region {cite}`Klein2020JRSSC`. Closed-form joint region derived from simultaneous CIs on the underlying abilities, without a bootstrap loop. Implemented in the `RankingProject` R package and used by the US Census Bureau for state-level rankings.
3. Tukey HSD on pairwise differences {cite}`AlMohamad2022Biometrics`. Rank CIs derived from simultaneous HSD intervals on $\theta_i - \theta_j$. Works directly from per-subject SEs, no Monte Carlo; scales past $S = 30$ where naive simulation breaks.

Report at least one joint interval alongside the marginal rank CI whenever the claim is about the leaderboard as a whole, not a single subject.

| Piece       | Simultaneous rank CI                                                                                       |
| ----------- | ---------------------------------------------------------------------------------------------------------- |
| Requires    | Either replicates (Bonferroni) or per-subject SEs with covariance structure (KWW, HSD)                     |
| Produces    | Rank CIs with joint $1 - \alpha$ coverage across all $S$ subjects                                          |
| Cost        | Bonferroni: free over the bootstrap pass. KWW and HSD: closed-form from SEs.                               |
| Limitations | Bonferroni is loose when ranks are correlated; HSD assumes exchangeable errors                             |

## Credible sets of orderings and decision-theoretic ranks

The rank we publish is a decision, not a readout. Two reasonable choices disagree when the posterior is skewed:

- Rank of the posterior mean: $\hat r_s = \mathrm{rank}(-\hat\theta)$, computed from the point estimate. Cheap and does not shrink.
- Posterior expected rank: $\mathbb{E}[r_s \mid X] = \frac{1}{B}\sum_b r^{(b)}_s$. Shrunk towards the middle of the leaderboard, since extreme ranks are rare events for a well-concentrated posterior.

Under squared-rank loss the Bayes rank is the posterior expected rank; under $0/1$ top-$k$ loss it is the top-$k$ inclusion set from the previous section. Reporting both the rank of the posterior mean and the expected rank, and flagging subjects for whom they disagree, is the faithful answer {cite}`LinLouis2006BA`.

Credible sets of orderings {cite}`Barrientos2023BA` extend the idea to the whole leaderboard. Each posterior draw induces one permutation of subjects; a $1 - \alpha$ credible set of orderings is the smallest set of permutations containing mass $1 - \alpha$. In crowded regions the set is large, which is the direct statement that the ordering is not identified.

A partial-order summary is often more readable than a set of total orders: report pair $(i, j)$ as ordered only if $P(\theta_i > \theta_j) > 1 - \alpha$, and leave uncertain pairs as incomparable. The resulting Hasse diagram shows exactly which sub-rankings the data support {cite}`Goldstein1996JRSSA`.

| Piece          | Credible orderings and decision-theoretic ranks                                                      |
| -------------- | ---------------------------------------------------------------------------------------------------- |
| Produces       | A reported rank plus a credible set of orderings or a partial-order diagram                          |
| Cost           | Bayes rank under standard losses is a counting pass; credible sets cost a permutation-count pass     |
| When to report | When rank-of-mean and expected rank disagree, or when the leaderboard has a visibly crowded region   |

## Parameter uncertainty versus ranking uncertainty

Rank is a non-smooth order statistic of the ability vector. Two consequences follow, and they are the reason rank CIs cannot be read directly off per-subject $\sigma$.

**1. Rank uncertainty depends on gaps, not on absolute $\sigma$.** Two subjects $3\sigma$ apart never swap; two subjects at $0.1\sigma$ swap on nearly every replicate. The same per-subject $\sigma$ can produce a pinned rank or a noisy rank depending on the spacing of the neighbourhood. No closed-form map from $\sigma_{\theta,s}$ to a rank CI exists; the replicate route above is the general answer, and no cheaper shortcut respects the non-smoothness.

**2. Boundary effects pin the extremes.** Rank 1 cannot go higher and rank $S$ cannot go lower, so subjects at the leaderboard ends can have large $\sigma_{\theta,s}$ but near-zero rank spread. Inside the interior, the opposite happens: a crowded region produces substantial rank shuffling even at modest $\sigma_{\theta,s}$.

A corollary: parameter uncertainty and ranking uncertainty can be weakly or strongly coupled depending on leaderboard density. Observing weak coupling empirically is not evidence that one of them is miscalibrated; it is the expected pattern whenever the top and bottom are pinned and the interior is crowded. {cite}`Barrientos2023BA` formalises this for a hierarchical Bayesian setting and argues the point rank can be misleading in the crowded regime, with credible sets of orderings as the honest fallback.

**Implication for reporting.** Percentile CIs and HDIs on $\theta_s$ are invariant under any monotone transformation of the latent scale, so they agree with rank-level inference. Gaussian CIs based on variational $\sigma$ or any symmetric error bar are not invariant under monotone transforms and can produce rank-CI overlaps that do not match the joint-replicate rank CI. When the two disagree, the replicate-derived rank CI is the correct one; the Gaussian approximation is the proxy.

## A note on bootstrap consistency for ranks

{cite}`HallMiller2009AoS` show that for fixed $S$ as $N \to \infty$, the naive $N$-out-of-$N$ item bootstrap is not consistent for rank CIs: it gets the order of magnitude of the interval length right, but not the constant multiplier. The $m$-out-of-$n$ bootstrap with $m \ll N$ restores consistency, at the cost of one tuning parameter. For our regime ($N \approx 900$ after variant expansion, $S \approx 20$ to $50$) the bias is modest but not zero. A cheap sensitivity check is to report both the $B = 500$, $m = N$ naive interval and an $m = N/2$ half-sample interval. If they agree to within the reported precision, the inconsistency is not driving the answer.

{cite}`Huang2025arXiv` shows that LLM leaderboards built on pairwise preferences are fragile to dropping a small fraction of votes, and formalise worst-case data-dropping robustness for Bradley-Terry rankings. The warning is orthogonal to the Hall-Miller one but the same in spirit: rank inference must confront sub-sampling sensitivity directly, not just reported posterior spread.

## Seeds as rank replicates

Seed refits produce one ability vector per seed after linking. Treating these as replicates in the algorithms above yields rank readouts (per-subject rank CI, $W$, rank entropy) that capture training-path noise rather than data-side noise. As with parameter uncertainty, seed-derived rank summaries should be reported alongside, not in place of, the data-side ones: the two axes are orthogonal.

## Applied to our benchmark (navhard)

Regime: $S \approx 20$ to $50$ planners, $N = 225$ navhard routes (around 900 after expansion to multiple variants per route), continuous EPDMS scores in $[0, 1]$.

Mapping fitter to replicate source:

| Fitter         | Rank replicate source                                                    |
| -------------- | ------------------------------------------------------------------------ |
| Mean-field SVI | Sample $\theta^{(b)} \sim q_\phi$, or wrap the fit in an item bootstrap   |
| NUTS           | Posterior draws directly                                                  |

Readouts to produce for the leaderboard:

1. Per-subject rank CI (marginal, 95%) from $B \ge 500$ item-bootstrap replicates on the SVI fit.
2. Top-1 and top-3 inclusion probability for the headline "best planner" claim.
3. Pairwise dominance matrix with Bonferroni over $S(S-1)/2$ pairs. Sharpest significance summary, matches Arena's practice.
4. One simultaneous rank CI (Bonferroni on replicate quantiles, or KWW if we want closed form). Required whenever a claim is about the full leaderboard.
5. Kendall's $W$ across bootstrap replicates (data-side stability) and across seeds (training-side stability). Both reported; if seed $W$ is the smaller of the two, the optimiser is the dominant noise source.
6. Credible set of orderings only for the final paper figure, and only if the leaderboard has a visibly crowded region where the point rank is suspect.

Pipeline for the benchmark:

1. Ranking backbone: $\beta^3$-IRT on native continuous scores.
2. Sanity anchor: 1PL on binarised scores, fitted with NUTS.
3. Scale-quality gate: compute Mokken $H$. If $H < 0.4$, flag unidimensionality.
4. Intervals: item bootstrap as the primary CI, variational $\sigma$ as a cheap overlay, NUTS HDIs only for the final headline figure.
5. Stability probe: report seed $W$ alongside bootstrap $W$. If seed spread exceeds posterior width, the optimiser is the dominant noise source, not the data.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
