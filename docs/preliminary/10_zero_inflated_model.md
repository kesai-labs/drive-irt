# Extension: Zero and One Inflation

```{include} ../_includes/abstracts/10_zero_inflated_model.md
:parser: myst_parser.sphinx_
```

## Why Beta3-IRT Cannot Absorb Boundary Spikes

Driving scores live in $[0, 1]$, but the empirical distribution piles visible mass at the endpoints. Catastrophic failures (collisions, off-road exits, scene incompletion) collapse the score to exact zero rather than producing a low-but-positive number, and on some scoring variants a meaningful share of routes is also solved cleanly enough to land at exact one. A Beta density is zero at either boundary unless its shape parameter goes to zero, so the only way for Beta3-IRT to fit a boundary mass is to drive the discrimination $\gamma_n$ down. That flattens every per-cell Beta into a U-shape and corrupts the interior fit. The remedy is to peel each spike into its own mixture branch so $\gamma_n$ stays free to shape the interior {cite}`Lambert1992Technometrics,Ospina2010CSDA`.

## Mixture Likelihood

Following Ospina and Ferrari {cite}`Ospina2010CSDA`, the zero-and-one-inflated Beta3-IRT (ZOIB) likelihood is written as nested Bernoullis so each inflation rate is unconstrained in $(0, 1)$:

$$
\Pr(X_{s,n} = 0) = \pi^0_n, \quad
\Pr(X_{s,n} = 1 \mid X_{s,n} > 0) = \pi^1_n, \quad
\Pr(X_{s,n} = x \mid 0 < X_{s,n} < 1) = \mathrm{Beta}(x;\, \alpha_{s,n},\, \beta_{s,n}),
$$

with the standard Beta3-IRT shapes $\alpha_{s,n} = (\theta_s/\delta_n)^{\gamma_n}$ and $\beta_{s,n} = ((1-\theta_s)/(1-\delta_n))^{\gamma_n}$. The per-cell log-likelihood splits into three branches:

$$
\ell_{s,n} =
\mathbb{1}[X_{s,n} = 0]\, \log \pi^0_n
+ \mathbb{1}[X_{s,n} = 1]\, \bigl(\log(1 - \pi^0_n) + \log \pi^1_n\bigr)
+ \mathbb{1}[0 < X_{s,n} < 1]\, \bigl(\log(1 - \pi^0_n) + \log(1 - \pi^1_n) + \log\mathrm{Beta}(X_{s,n}; \alpha_{s,n}, \beta_{s,n})\bigr).
$$

Setting $\pi^1_n \equiv 0$ recovers the zero-only form for scoring variants with no upper spike. The three branches separate three failure modes: did the driving policy crash, did it land cleanly at the upper boundary, and given an interior score how well did it do. The interior branch still ranks driving policies through $\theta_s$ exactly as in plain Beta3-IRT.

## Reparametrizations

How the boundary process is parametrized is a modelling choice, and several formulations co-exist in the literature. They are statistically equivalent on the data likelihood but give different priors, identifiability properties, and regression hooks.

**Nested conditional (used here).** Two unconstrained per-item rates $\pi^0_n, \pi^1_n \in (0, 1)$. Independent Beta priors are simple and the SVI guides factorize cleanly.

**Mixed discrete-continuous {cite}`Ospina2010CSDA`.** Reparametrize as $\alpha_n = \pi^0_n + (1 - \pi^0_n)\pi^1_n = \Pr(X \in \{0, 1\})$ and $\nu_n = \Pr(X = 1 \mid X \in \{0, 1\})$. Useful when only the total boundary mass is informative and which boundary the cell hits is roughly uniform across routes.

**Three-way simplex.** Direct mixture weights $(p^0_n, p^1_n, 1 - p^0_n - p^1_n)$ on a 2-simplex with a Dirichlet prior. Symmetric in the two spikes but introduces a simplex constraint that complicates SVI guides.

**Ability-dependent {cite}`Molenaar2022PMET,ZopluogluLockwood2024JOI`.** The boundary indicator is itself an IRT response: a graded response model on the three-category variable {0, interior, 1}, with per-item thresholds and a discrimination tied to the interior Beta. Stronger driving policies are explicitly less likely to crash and more likely to top out, so the boundary mass identifies $\theta_s$ as well as the interior does.

**Regression links.** Each inflation rate carries a linear predictor through the inverse logit, $\pi^0_n = \mathrm{logit}^{-1}(z_n^\top \beta^0)$, so route-level covariates (length, curvature, infraction proneness) drive the spike rates. The cousin construction for unbounded count responses, one-inflated zero-truncated Poisson and negative binomial {cite}`Godwin2024arxiv`, uses the same link-based template at the upper rather than the lower boundary.

## Choice for Alpasim

The ability-dependent form is the most expressive: it pulls extra signal about $\theta_s$ out of the boundary mass instead of leaving it on the table. The cost is that the boundary process and the Beta mean now compete for the same $\theta_s$ signal, identifiability tightens, and the per-item thresholds need an ordering constraint. Per-route counts at NavHard scale are modest, so we use the ability-independent nested-Bernoulli form: it gives the boundary branches enough room to absorb failure-rate variance without letting them tug on the interior ranking.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
