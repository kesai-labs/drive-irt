# Unbounded Response

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Overview

Both 1PL and $\beta^3$-IRT assume a bounded response space: $\{0, 1\}$ and $[0, 1]$ respectively. Several AV safety metrics are unbounded. The most common example is km/infraction: the distance a planner travels between infractions. This quantity is non-negative, unbounded above, and right-skewed. More importantly, when a planner completes a scene without any infraction, the metric is undefined (or $\infty$): a right-censored observation that the current models cannot represent.

This section covers three treatments:

- Transform to $[0,1]$ and reuse $\beta^3$-IRT.
- Log-normal IRT: extend the likelihood to $\mathbb{R}_{>0}$.
- Survival IRT: model the infraction as an event process, natively handling censored scenes.

## Transforming to $[0, 1]$

The simplest path is to map km/infraction into $[0, 1]$ and feed the result to $\beta^3$-IRT. Three transforms appear in practice.

**Percentile normalization (empirical CDF).** Map each observed score to its empirical rank within the response matrix: $\tilde{x}_{s,n} = \hat{F}(x_{s,n})$. The transform is robust to outliers. A no-infraction observation (km/infraction $= \infty$) is assigned rank 1 within its scene. The cost is that absolute scale is lost: a planner at 100 km/infraction and one at 10,000 km/infraction look equally good as long as both lead the field on that scene.

**Log-sigmoid squeeze.** Apply $\tilde{x}_{s,n} = \sigma\!\left((\log x_{s,n} - \mu) / \tau\right)$ for a fixed center $\mu$ and scale $\tau$. This preserves rank and roughly preserves relative spacing on the log scale. The center and scale must be chosen before fitting, adding two hyperparameters with no principled default, and the no-infraction case still requires an ad-hoc finite cap.

**Clipping.** Replace $\infty$ with a finite cap (e.g., 99th percentile of finite scores in the pool), then normalize. This is simple but conflates all planners above the cap.

All three discard information and introduce arbitrary choices. They are appropriate when integration with $\beta^3$-IRT is the priority, and when no-infraction scenes are uncommon enough that the censoring issue is minor.

## Log-normal IRT

A more direct approach models the raw score distribution. If log-scores are approximately normal, the likelihood is:

$$\log X_{s,n} \sim \mathcal{N}(\theta_s - \beta_n, \sigma^2)$$

where $\theta_s$ is planner ability, $\beta_n$ is route difficulty on the log scale, and $\sigma^2$ captures residual noise. This is the log-normal IRT model, developed for response time modeling in educational testing {cite}`VanDerLinden2006JEBS`. The analogy is exact: response time (time to answer) and km/infraction (distance to first infraction) are both distances-to-first-event.

The expected response is $\mathbb{E}[X_{s,n}] = e^{\theta_s - \beta_n + \sigma^2/2}$, so ability and difficulty appear as a log-ratio. A planner with $\theta_s = 2$ on a route with $\beta_n = 1$ is expected to drive about $e^1 \approx 2.7\times$ farther between infractions than a planner who matches the route difficulty exactly.

Fitting is straightforward: the log-likelihood is Gaussian, so SVI with Normal guides extends directly from 1PL. No bespoke likelihood is needed, just a change of input variable.

The limitation: log-normal IRT still has no answer for the no-infraction case. A planner completing a scene without incident must either be excluded, capped, or imputed, all of which bias ability estimates upward for the best planners.

## Survival IRT

The no-infraction case is not missing data. It is a right-censored observation: the true km/infraction is at least the scene length $L$. The principled treatment models the infraction as a Poisson process along the route.

The infraction rate for planner $s$ on route $n$ is:

$$\lambda_{s,n} = \exp(\beta_n - \theta_s)$$

Under a homogeneous Poisson process, the distance to the first infraction follows:

$$X_{s,n} \mid \lambda_{s,n} \sim \mathrm{Exponential}(\lambda_{s,n})$$

The two observation types enter the likelihood separately:

| Observation | Likelihood contribution |
|---|---|
| Infraction at $x$ km: $X_{s,n} = x$ | $\lambda_{s,n} \, e^{-\lambda_{s,n} x}$ |
| No infraction on $L$-km scene: $X_{s,n} > L$ | $e^{-\lambda_{s,n} L}$ |

The no-infraction scene contributes the probability that the planner survived to the end of the route, $e^{-\lambda_{s,n} L}$. This probability is larger when $\lambda_{s,n}$ is small (able planner on easy route). A 50-km clean scene provides much stronger evidence of ability than a 5-km clean scene: the scene length $L$ enters the likelihood directly, so variable-length scenes are handled without modification.

The expected response is $\mathbb{E}[X_{s,n}] = 1 / \lambda_{s,n} = e^{\theta_s - \beta_n}$, which matches the log-normal model. The two models agree on the mean structure but differ in what they do with the upper tail: log-normal ignores it, survival IRT uses it.

An additional observable per cell is required: whether an infraction occurred and the scene length $L$. Both are available from the NAVSim logs.

## Comparison

| Approach | Response support | No-infraction case | Scale |
|---|---|---|---|
| Percentile + $\beta^3$-IRT | $[0, 1]$ | Rank 1 (implicit cap) | Rank only |
| Log-sigmoid + $\beta^3$-IRT | $(0, 1)$ | Requires finite cap | Log-linear |
| Log-normal IRT | $(0, \infty)$ | Not handled | Log-linear |
| Survival IRT (Poisson) | $(0, \infty)$ + censored | Native via survival likelihood | Log-linear |

Survival IRT is the most faithful model: it uses the full scene length as a lower bound on ability when no infraction occurs. Log-normal IRT is appropriate when no-infraction scenes are rare and the censoring bias is negligible. The transform approaches are a pragmatic fallback when reusing the $\beta^3$-IRT fitting pipeline is the priority.

## Conclusions

The choice between these approaches depends on how often planners complete scenes without any infraction. If the route set is hard enough that most planners incur at least one infraction per scene, log-normal IRT is a sufficient drop-in with no loss relative to survival IRT. If capable planners routinely drive scenes clean, the censored observations carry meaningful signal and survival IRT is needed to avoid systematically underestimating top-planner ability. The transform approaches avoid model changes but compress the top of the ranking by construction.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
