# Extension: Zero-Inflated Response

```{include} ../_includes/abstracts/10_zero_inflated_model.md
:parser: myst_parser.sphinx_
```

## Overview

NAVSIM scores are bounded in $[0, 1]$, but the empirical distribution has a point mass at $0$. Catastrophic failures (collisions, off-road exits, scene incompletion) collapse the score to exact zero rather than producing a low-but-positive number. Beta3-IRT cannot represent that mass: a Beta density is zero at the boundary unless its shape parameter goes to zero, so the only way to fit a 0-spike inside Beta3-IRT is to drive the discrimination exponent $\gamma$ toward zero. That flattens every per-cell Beta into a U-shape regardless of $(\theta_s, \delta_n)$ and corrupts the continuous part of the fit.

The zero-inflated mixture splits the spike off into its own branch so $\gamma$ stays free to shape the interior {cite}`Lambert1992Technometrics`.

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

## Per-Item vs Global $\pi^0$

The default fits one $\pi^0_n$ per route. Routes differ in failure topology: a scene with a tight intersection has a different baseline failure rate than a straight highway segment, and a single global $\pi^0$ forces the model to average those, leaving residual misfit on both ends.

A global scalar $\pi^0$ is available as a fallback when route counts are too small to estimate per-item zero rates with usable posterior variance. At NavHard scale ($N \approx 900$ after variant expansion, $S \approx 20$ to $50$) the per-item parameterisation is well-identified; on smaller held-out splits the pooled scalar trades item-level fidelity for variance reduction.

Per-item is the right default at NavHard scale; switch to global only when a per-item posterior on $\pi^0_n$ is wider than the per-item failure rate it is meant to estimate.

## Identifiability

$\pi^0_n$ does not depend on $\theta_s$: every planner faces the same probability of a structural zero on route $n$. That is a deliberate restriction. A more general specification would let weaker planners face higher $\pi^0$, but a $\theta$-dependent zero process competes with $\theta$'s role in shaping the Beta mean, since both would tug on the same signal. Pinning $\pi^0$ to the item keeps the zero branch tied to route topology and lets $\theta$ absorb only continuous-branch variance.

The cost: a strong planner who rarely fails on a high-$\pi^0$ route is rewarded only through the continuous branch, since the zero-branch contribution is the same regardless of ability. Ability estimates for the strongest planners on the hardest routes are biased conservatively. The bias is bounded by $\pi^0_n$ and shrinks as the per-item zero rate shrinks.

## Conclusions

- Reach for zero-inflated Beta3-IRT whenever the empirical score distribution has a visible mass at $0$. NAVSIM scores qualify: catastrophic failures produce exact zeros that no Beta density can represent.
- Standard Beta3-IRT collapses $\gamma$ to fit the boundary mass, producing U-shaped per-cell densities that misrepresent the interior. The zero-inflated variant frees $\gamma$ to do its job.
- Default to per-item $\pi^0_n$. Fall back to a global scalar only when route counts are small enough that the per-item posterior is wider than the failure rate it estimates.
- The fixed-$\pi^0$ design biases the strongest planners on the hardest routes conservatively. The bias is bounded by $\pi^0_n$ and is the price paid for keeping $\theta$ identified by the continuous branch alone.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
