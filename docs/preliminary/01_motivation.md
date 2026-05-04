# Motivation

```{include} ../_includes/abstracts/01_motivation.md
:parser: myst_parser.sphinx_
```

## Background

Virtually all contemporaneous AV leaderboards rank drivers by Average Driving Score (DS). For driver $s$ scored on $N$ routes with per-route scores $X_{s,n} \in [0, 1]$,

$$\bar{X}_s \;=\; \frac{1}{N} \sum_{n=1}^{N} X_{s,n}$$

```{margin}
**Driving score is abstract.** $X_{s,n}$ is any per-route quality in $[0, 1]$: success rate, comfort, displacement error, a learned reward, NAVSIM PDM. Nothing below depends on which one.
```

Two properties follow from the form. Each route enters with weight $1/N$, independent of how informative it is. And $\bar{X}_s$ depends only on row $s$ of the response matrix, so a driver's score is set in isolation from the rest of the field.

These properties hide flaws.

**Fixed Weighting.** A route 95% of the field clears counts the same as a route 95% of the field fails. Discriminative evidence is diluted by trivial routes.

```{margin}
**Not rank uncertainty.** Seed variance (one policy, many rollouts of the same route) and within-policy spread (one policy, many routes) are different quantities. Both are orthogonal to how tightly the driver is placed against the rest of the field, which is what this work targets.
```

**No Rank Uncertainty.** Rank is reported as a point estimate. A 0.5 DS gap between ranks 1 and 2 can flip on a fresh draw of routes, but the number hides it. LLM evaluation moved to bootstrap intervals on rank for this reason {cite}`Chiang2024ICML`.

We propose a joint scheme. Driver ability is read off a posterior over the full response matrix,

$$p(\theta, \beta, \alpha \mid X) \;\propto\; \prod_{s,n} p(X_{s,n} \mid \theta_s, \beta_n, \alpha_n) \cdot p(\theta, \beta, \alpha)$$

so the estimate $\hat\theta_s$ depends on every entry of $X$, not just row $s$. Route parameters $(\hat\beta_n, \hat\alpha_n)$ are estimated from the full pool and shared across drivers, and each route's effective contribution to $\hat\theta_s$ scales with its discrimination $\hat\alpha_n$. Trivial and near-impossible routes count for less than routes that actually separate the field. The output is a ranking with confidence intervals: a clear winner when the evidence supports one, a tie when it does not.

## Advantages

**Rarity Carries Weight.** Passing a route 95% of the pool fails is stronger evidence than passing one 95% clear. Under Average DS, pushing 90 to 100 on an easy route gives 10 mean points for modest work. Under joint inference, the same gain barely moves the rank, while pushing 40 to 50 on a hard route moves it much more. The incentive shifts accordingly.

**Data-Driven Benchmark Design.** Benchmark design today runs on intuition and qualitative inspection of rollout videos. Joint inference attaches concrete numbers to each route ($\hat\beta_n$, $\hat\alpha_n$, and a confidence interval on each), so adding, pruning, and replacing routes happens against measured quantities.

**Computational Efficiency.** Most routes carry little information about the rank. With fitted per-route difficulty, a submission can be validated on a high-information subset, e.g. 450 of 900, and reach the same rank confidence at a fraction of the compute. The saving grows with the suite, since the informative subset stays small.

## Disadvantages

**Moving Baseline.** Ability is relative to the current pool, so a model's score shifts when new, stronger models are submitted. A number cited at paper submission can be wrong by camera-ready, and reviewers cannot reproduce the ranking against a moving scale. Freezing a calibration pool or publishing versioned snapshots restores a stable score.

**Sybil Attacks.** Difficulty is inferred from the pool, so a team can submit weak decoys to inflate the apparent difficulty of a specific route and make their primary model's success look stronger. Submission limits and per-team verification keep the pool clean.

**Interpretability.** Average DS can be computed by hand. An inferred ability is a fitted value and less intuitive. The estimator also carries hyperparameters (priors, link function, parametric form), and different choices can reshuffle the ranking.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
