# Extension: Zero and One Inflation

```{include} ../_includes/abstracts/10_zero_inflated_model.md
:parser: myst_parser.sphinx_
```

## Overview

NAVSIM scores are bounded in $[0, 1]$, but the empirical distribution has visible point masses at the boundaries. Catastrophic failures (collisions, off-road exits, scene incompletion) collapse the score to exact zero rather than producing a low-but-positive number. On the EPDMS variant a meaningful share of routes is also solved cleanly enough to land at exact one. Beta3-IRT cannot represent either spike: a Beta density is zero at the boundary unless its shape parameter goes to zero, so the only way to fit a boundary mass inside Beta3-IRT is to drive the discrimination exponent $\gamma$ toward zero. That flattens every per-cell Beta into a U-shape regardless of $(\theta_s, \delta_n)$ and corrupts the continuous part of the fit.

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

The ability-dependent form is more expressive: it exploits the boundary mass to identify $\theta_s$, not just the interior. The cost is that the boundary process and the Beta mean both tug on the same signal, which complicates identifiability and demands an ordering constraint on the per-item thresholds. The ability-independent form gives up that source of information about $\theta_s$ in exchange for a clean separation between the boundary branches and the continuous branch. NavHard at current scale is closer to the regime where the ability-independent form pays off: per-route counts are modest, and we want the boundary branches to soak up failure-rate variance without competing with the interior for ability signal.

## Per-Item vs Global Inflation Rates

The default fits one $\pi^0_n$ (and, for ZOIB, one $\pi^1_n$) per route. Routes differ in failure topology: a scene with a tight intersection has a different baseline failure rate than a straight highway segment, and a single global $\pi^0$ forces the model to average those, leaving residual misfit on both ends. The same logic applies to the upper spike: routes with a large solved-cleanly mass differ from routes where a perfect score is rare.

Global scalars $\pi^0$ and $\pi^1$ are available as a fallback when route counts are too small to estimate per-item rates with usable posterior variance. At NavHard scale ($N \approx 900$ after variant expansion, $S \approx 20$ to $50$) the per-item parameterisation is well-identified for the zero spike. The one spike is sparser on most metrics, so its per-item posterior can widen on routes where the upper boundary is rarely visited; if the per-item posterior on $\pi^1_n$ is wider than the per-item rate it is meant to estimate, the pooled scalar is the safer choice.

Per-item is the right default at NavHard scale; switch to global only when a per-item posterior is wider than the per-item rate it is meant to estimate.

## Identifiability

Under the ability-independent parameterisation, $\pi^0_n$ and $\pi^1_n$ do not depend on $\theta_s$. That is a deliberate restriction. A more general specification would let weaker planners face higher $\pi^0$ and stronger planners face higher $\pi^1$, but a $\theta$-dependent boundary process competes with $\theta$'s role in shaping the Beta mean since both would tug on the same signal. Pinning the boundary rates to the item keeps each spike branch tied to route topology and lets $\theta$ absorb only continuous-branch variance.

The cost: a strong planner who rarely fails on a high-$\pi^0$ route is rewarded only through the continuous branch, since the zero-branch contribution is the same regardless of ability. Symmetrically, a weak planner who lands on the upper spike contributes the same to the $\pi^1$ branch as a strong planner. Ability estimates for the strongest planners on the hardest routes are biased conservatively; ability estimates for the weakest planners on the easiest routes are biased optimistically. Both biases are bounded by the corresponding $\pi$ and shrink as the per-item boundary rate shrinks.

When latent regression of $\theta_s$ on auxiliary covariates is added, Zopluoglu and Lockwood {cite}`ZopluogluLockwood2024JOI` recommend standardising the covariates and pinning the regression error variance to $\sigma^2 = 1 - (\xi_1^2 + \xi_2^2 + 2 \xi_1 \xi_2 r)$, with $r$ the empirical correlation of the standardised covariates. This forces the marginal prior on $\theta_s$ to remain $\mathcal{N}(0, 1)$ and prevents the regression from absorbing arbitrary scale.

## Practical Lessons from Zopluoglu and Lockwood (2024)

The Duolingo case study {cite}`ZopluogluLockwood2024JOI` fits this family on a 99.8%-sparse adaptive-test matrix and reports several recommendations that transfer to the NavHard setting.

**Do.**

- Verify the item network connects before fitting at scale. Every item must reach every other through person overlap; if the response graph splits into disjoint components, item parameters in different components cannot be put on the same scale and the fit silently rescales each component independently. NavHard's variant-expanded routes are dense enough that this is rarely a concern, but it should be checked when subsampling.
- Validate the Stan or Pyro implementation on simulated data before trusting it on real data. The simulation study is what shows that the code recovers the parameters used to generate it; real-data fits offer no such ground truth.
- Provide informative starting values under sparse designs. Zopluoglu and Lockwood seed item discriminations, dispersions, locations, thresholds, and ability with small-variance Normals around their prior means. With ZOIB this matters most for the threshold or logit-inflation parameters, which can wander early in training before the interior has constrained $\theta$ and $\delta$.
- Evaluate predictive fit on a held-out split, not training loss. They report posterior-predictive sum-of-squared-error on a 10% test fold against a baseline that resamples each test response from the item-specific empirical distribution on the training fold. The proportional reduction in SSE is the variance-explained analogue and is what should be compared across competing model specifications.
- Run posterior predictive checks at multiple aggregation levels. They visualise (a) per-item mean recovery, (b) per-item standard-deviation recovery, (c) total-score distribution recovery, and (d) per-item full-distribution recovery. Each catches a different failure mode that a single scalar metric hides.
- Treat $\hat{R}$ in a tight band as the convergence bar. Their reported satisfactory band is roughly $0.999$ to $1.004$ across all parameter blocks; anything wider is a signal that the chains have not mixed and the fit should not be trusted.

**Don't.**

- Don't compare predictive SSE without a baseline. Raw SSE is uninterpretable in absolute terms; the meaningful quantity is the proportional reduction over a model-free item-empirical baseline.
- Don't expect tight posterior credible intervals on every parameter under sparse designs. With on the order of two hundred observations per item and a complex mixture likelihood, some item parameters will have wide intervals; that is honesty about identifiability, not a fit failure, and per-item posteriors should be reported with their uncertainty rather than collapsed to point estimates.
- Don't add a latent regression on auxiliary covariates without pinning the marginal scale of $\theta_s$. Without the $\sigma^2 = 1 - (\xi_1^2 + \xi_2^2 + 2 \xi_1 \xi_2 r)$ constraint the regression coefficients absorb arbitrary multiplicative scale and the discrimination parameters become unidentified.
- Don't rely on a single scalar fit metric. Posterior predictive checks at the per-item distribution level catch boundary-mass misfits that a likelihood, an SSE, or a calibration plot at the global aggregate level cannot.
- Don't refit the model when only post-processing changes. Their workflow saves the fitted Stan output to disk and re-runs evaluation against the saved object; full fits at the full Duolingo scale ran on a university HPC cluster, and the same separation is worth keeping locally so a plotting tweak does not trigger a retrain.

## Conclusions

- Reach for zero-inflated Beta3-IRT whenever the empirical score distribution has a visible mass at $0$, and for the zero-and-one-inflated form when the mass at $1$ is also visible. NAVSIM scores qualify on both counts: catastrophic failures produce exact zeros and clean runs produce exact ones.
- Standard Beta3-IRT collapses $\gamma$ to fit boundary masses, producing U-shaped per-cell densities that misrepresent the interior. The inflated variants free $\gamma$ to do its job and remove the downstream bias on $\theta_s$ and $\delta_n$.
- The ability-independent (Ospina-Ferrari) parameterisation is the right default at NavHard scale. Ability-dependent (graded-response) inflation is more expressive but trades off interior identifiability and threshold-ordering complexity for an extra signal source on $\theta_s$ that NavHard's interior already supplies.
- Default to per-item $\pi^0_n$ and $\pi^1_n$. Fall back to a global scalar on either boundary when route counts are small enough that the per-item posterior is wider than the rate it estimates.
- Validate the implementation on simulated data, evaluate on a held-out fold against an item-empirical baseline, and run posterior predictive checks at multiple aggregation levels. A single scalar fit metric is not enough.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
