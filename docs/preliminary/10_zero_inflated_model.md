# Extension: Zero and One Inflation

```{include} ../_includes/abstracts/10_zero_inflated_model.md
:parser: myst_parser.sphinx_
```

## Overview

Driving scores are bounded in $[0, 1]$, but the empirical distribution has visible point masses at the boundaries. Catastrophic failures (collisions, off-road exits, scene incompletion) collapse the score to exact zero rather than producing a low-but-positive number. On some scoring variants a meaningful share of routes is also solved cleanly enough to land at exact one. Beta3-IRT cannot represent either spike: a Beta density is zero at the boundary unless its shape parameter goes to zero, so the only way to fit a boundary mass inside Beta3-IRT is to drive the discrimination exponent $\gamma$ toward zero. That flattens every per-cell Beta into a U-shape regardless of $(\theta_s, \delta_n)$ and corrupts the continuous part of the fit.

The inflated mixtures peel each spike off into its own branch so $\gamma$ stays free to shape the interior {cite}`Lambert1992Technometrics,Ospina2010CSDA`. The zero-inflated form covers the failure spike alone; the zero-and-one-inflated (ZOIB) form adds a separate branch for the upper boundary.

## Zero-Inflated Beta3-IRT

The likelihood is a mixture of a Bernoulli at $0$ and a Beta on $(0, 1)$:

$$
\Pr(X_{s,n} = 0) = \pi^0_n, \qquad
\Pr(X_{s,n} = x \mid x > 0) = (1 - \pi^0_n)\,\mathrm{Beta}\!\left(x;\, \alpha_{s,n},\, \beta_{s,n}\right),
$$

where $\alpha_{s,n} = (\theta_s / \delta_n)^{\gamma_n}$ and $\beta_{s,n} = ((1 - \theta_s) / (1 - \delta_n))^{\gamma_n}$ are the standard Beta3-IRT shape parameters, and $\pi^0_n$ is a per-item zero-inflation probability. The per-cell log-likelihood is

$$
\ell_{s,n} = \mathbb{1}[X_{s,n} = 0]\, \log \pi^0_n + \mathbb{1}[X_{s,n} > 0]\,\bigl(\log(1 - \pi^0_n) + \log\mathrm{Beta}(X_{s,n} \mid \alpha_{s,n}, \beta_{s,n})\bigr).
$$

A zero observation contributes only through the Bernoulli branch; a positive observation contributes a Beta3-IRT log-density discounted by $\log(1 - \pi^0_n)$. The continuous branch still ranks planners through $\theta_s$ exactly as in standard Beta3-IRT.

This recovers the original Beta3 ranking on the interior while letting routes with a large failure mass declare it through $\pi^0_n$ instead of distorting $\gamma$.

## Zero-and-One-Inflated Beta3-IRT

When the empirical distribution also piles mass at exactly $1$, the same trick is applied at the upper boundary. Following Ospina and Ferrari {cite}`Ospina2010CSDA`, the likelihood becomes a three-component mixture written as nested Bernoullis so each inflation rate is free in $(0, 1)$ without a joint simplex constraint:

$$
\Pr(X_{s,n} = 0) = \pi^0_n,
$$

$$
\Pr(X_{s,n} = 1 \mid X_{s,n} > 0) = \pi^1_n,
$$

$$
\Pr(X_{s,n} = x \mid 0 < X_{s,n} < 1) = (1 - \pi^0_n)\,(1 - \pi^1_n)\,\mathrm{Beta}\!\left(x;\, \alpha_{s,n},\, \beta_{s,n}\right).
$$

The per-cell log-likelihood splits into three branches:

$$
\ell_{s,n} =
\mathbb{1}[X_{s,n} = 0]\, \log \pi^0_n
+ \mathbb{1}[X_{s,n} = 1]\, \bigl(\log(1 - \pi^0_n) + \log \pi^1_n\bigr)
+ \mathbb{1}[0 < X_{s,n} < 1]\, \bigl(\log(1 - \pi^0_n) + \log(1 - \pi^1_n) + \log\mathrm{Beta}(X_{s,n} \mid \alpha_{s,n}, \beta_{s,n})\bigr).
$$

Zero- and one-spikes share no parameters with each other or with the interior beyond the $(1 - \pi^0_n)$ factor that gates the rest of the mixture. This decouples three failure modes: "did the planner crash?" (zero spike), "did it land at the upper boundary instead of in the interior?" (one spike), and "given an interior score, how well did it do?" (continuous Beta). Forcing a plain Beta to absorb both boundary masses pulls $\gamma$ down and produces a U-shape everywhere; separating both spikes removes the conflict and removes the downstream inflation bias on $\theta_s$ and $\delta_n$.

## Ability-Independent vs Ability-Dependent Inflation

Two parameterisations of the inflation rates appear in the literature, and they make different identifiability trades.

**Ability-independent (Ospina-Ferrari).** $\pi^0_n$ and $\pi^1_n$ depend only on the route. Every planner faces the same probability of a structural zero or one on route $n$. The boundary branches are pinned to route topology; $\theta_s$ absorbs only continuous-branch variance.

**Ability-dependent (Molenaar et al. {cite}`Molenaar2022PMET`, Zopluoglu and Lockwood {cite}`ZopluogluLockwood2024JOI`).** The boundary indicator is modelled by a graded response model on a three-category variable: which branch a cell falls into is itself a function of $\theta_s$, with per-item thresholds and a discrimination shared with the interior Beta. Stronger planners are explicitly less likely to crash and more likely to hit the upper spike on a given route.

The ability-dependent form is more expressive: it exploits the boundary mass to identify $\theta_s$, not just the interior. The cost is that the boundary process and the Beta mean both tug on the same signal, which complicates identifiability and demands an ordering constraint on the per-item thresholds. The ability-independent form gives up that source of information about $\theta_s$ in exchange for a clean separation between the boundary branches and the continuous branch. Our setting at current scale is closer to the regime where the ability-independent form pays off: per-route counts are modest, and we want the boundary branches to soak up failure-rate variance without competing with the interior for ability signal.

## Conclusions

- Reach for zero-inflated Beta3-IRT whenever the empirical score distribution has a visible mass at $0$, and for the zero-and-one-inflated form when the mass at $1$ is also visible. Driving scores qualify on both counts: catastrophic failures produce exact zeros and clean runs produce exact ones.
- Standard Beta3-IRT collapses $\gamma$ to fit boundary masses, producing U-shaped per-cell densities that misrepresent the interior. The inflated variants free $\gamma$ to do its job and remove the downstream bias on $\theta_s$ and $\delta_n$.
- The ability-independent (Ospina-Ferrari) parameterisation is the right default at our scale. Ability-dependent (graded-response) inflation is more expressive but trades off interior identifiability and threshold-ordering complexity for an extra signal source on $\theta_s$ that the interior already supplies.
- Default to per-item $\pi^0_n$ and $\pi^1_n$. Fall back to a global scalar on either boundary when route counts are small enough that the per-item posterior is wider than the rate it estimates.
- Validate the implementation on simulated data, evaluate on a held-out fold against an item-empirical baseline, and run posterior predictive checks at multiple aggregation levels. A single scalar fit metric is not enough.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
