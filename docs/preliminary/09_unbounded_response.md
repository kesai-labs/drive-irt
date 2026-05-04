# Extension: Unbounded Response

```{include} ../_includes/abstracts/09_unbounded_response.md
:parser: myst_parser.sphinx_
```

## Overview

Both 1PL and $\beta^3$-IRT assume a bounded response space: $\{0, 1\}$ and $[0, 1]$ respectively. Several AV safety metrics are unbounded. The most common example is km/infraction: the distance a planner travels between infractions. This quantity is non-negative, unbounded above, and right-skewed. More importantly, when a planner completes a scene without any infraction, the metric is undefined (or $\infty$): a right-censored observation that the current models cannot represent.

## Log-normal IRT

A direct approach models the raw score distribution. If log-scores are approximately normal, the likelihood is:

$$\log X_{s,n} \sim \mathcal{N}(\theta_s - \beta_n, \sigma^2)$$

where $\theta_s$ is planner ability, $\beta_n$ is route difficulty on the log scale, and $\sigma^2$ captures residual noise. This is the log-normal IRT model, developed for response time modeling in educational testing {cite}`VanDerLinden2006JEBS`. The analogy is exact: response time (time to answer) and km/infraction (distance to first infraction) are both distances-to-first-event.

The expected response is $\mathbb{E}[X_{s,n}] = e^{\theta_s - \beta_n + \sigma^2/2}$, so ability and difficulty appear as a log-ratio. A planner with $\theta_s = 2$ on a route with $\beta_n = 1$ is expected to drive about $e^1 \approx 2.7\times$ farther between infractions than a planner who matches the route difficulty exactly.

Fitting is straightforward: the log-likelihood is Gaussian, so SVI with Normal guides extends directly from 1PL. No bespoke likelihood is needed, just a change of input variable.

The limitation: log-normal IRT still has no answer for the no-infraction case. A planner completing a scene without incident must either be excluded, capped, or imputed, all of which bias ability estimates upward for the best planners.

## Poisson IRT

A second observable on the same data sidesteps the censoring question entirely: the infraction count itself. More infractions are unambiguously worse, and zero infractions is a regular outcome of the model rather than a special case. Counts are integer-valued, non-negative, and unbounded above, so the response space matches what we need.

The infraction rate for planner $s$ on route $n$ is:

$$\lambda_{s,n} = \exp(\beta_n - \theta_s)$$

so higher $\theta_s$ shrinks the rate (an able planner incurs fewer infractions) and higher $\beta_n$ inflates it (a harder route triggers more infractions). Under a homogeneous Poisson process along a route of length $L_n$, the count of infractions follows:

$$Y_{s,n} \mid \lambda_{s,n}, L_n \sim \mathrm{Poisson}(\lambda_{s,n} L_n)$$

The likelihood has a single closed form, with no censored branch:

| Observation | Likelihood contribution |
|---|---|
| $Y_{s,n} = y$ infractions on an $L$-km scene | $\dfrac{(\lambda_{s,n} L)^y \, e^{-\lambda_{s,n} L}}{y!}$ |

Zero infractions ($Y_{s,n} = 0$) reduces to $e^{-\lambda_{s,n} L}$, the same survival probability a censored exponential treatment would carry as a separate observation type. Folding it into the Poisson likelihood is what removes the special case: clean scenes are just regular Poisson draws, and the implementation needs no per-cell branching on whether an infraction occurred.

The expected response is $\mathbb{E}[Y_{s,n}] = \lambda_{s,n} L_n$, so on a fixed-length scene a planner with $\theta_s = 2$ on a route with $\beta_n = 1$ is expected to incur $e^{-1} \approx 0.37\times$ as many infractions as a planner who matches the route difficulty exactly.

Variable scene lengths enter the likelihood as exposure: a longer scene is more informative because the rate multiplies through more route. The same model used for fixed-length toy datasets generalises to scenes of differing length without modification.

An additional observable per cell is required: the integer count of infractions and (when scene lengths vary) the scene length $L_n$.

## Conclusions

- Poisson IRT is the more general fit for AV infraction data. It models the count directly, zero infractions is a regular Poisson outcome (no censoring machinery), and variable scene lengths fold in as exposure. Reach for it whenever capable planners routinely drive scenes clean, since those zeros are otherwise discarded or imputed and bias ability downward for the best planners.
- Log-normal IRT is a sufficient drop-in when the route set is hard enough that most planners incur at least one infraction per scene. The no-infraction case is rare, log km/infraction is approximately Gaussian, and the model reuses the SVI machinery from 1PL with only a change of input variable.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
