# Motivation

```{include} ../_includes/abstracts/01_motivation.md
:parser: myst_parser.sphinx_
```

## Background

```{margin}
1: A driving score could be any quantity: success rate, comfort, displacement error, a learned reward, a mixture of those, etc.
```

For a driving policy $s$ benchmarked on $N$ routes with per-route scores $X_{s,n} \in [0, 1]$, the Average Driving Score<sup>1</sup> (ADS) $\bar{X}_s$ of that policy is defined as

$$\bar{X}_s \;=\; \frac{1}{N} \sum_{n=1}^{N} X_{s,n}.$$

A higher average leads to higher ranking. Several issues arise from this formulation. First of all, each route is weighted uniformly, independent of how informative it is. Secondly, $\bar{X}_s$ is calculated in isolation from the rest of the leaderboard. Latter ignores the fact that a score's meaning depends on what others scored on the same route. This is the same intuition behind grading a university exam on a Gaussian curve, where a 70 counts as an A in a class that averaged 50 and counts as a C in a different class that averaged 90.

Motivated by those issues, we propose a new leaderboard scoring scheme, where driving policies' abilities $\theta$ and scenarios' difficulties $\beta$ are read off as a posterior over the full response matrix $X$,

$$p(\theta, \beta \mid X) \;\propto\; p(X \mid \theta, \beta) \cdot p( \theta, \beta)$$

In this scheme, both driving policies' abilities as well as routes' difficulties are modelled jointly based on two quantities: how well the concurrent policies are doing, and how difficult each route turns out to be. A policy's $\hat\theta_s$ rises quicker when it passes routes that the rest of the leaderboard fails, and falls harder when it stumbles on routes that the rest passes. Change of a route's difficulty, similarly, is more senstive when a competent policy fails on it or when a random policy passes it.

```{margin}
2: Training seed variance, (bootstrapped) route variance, etc. are alternative and orthogonal quantities to measure uncertainty to ranking uncertainty.
```
Furthermore, because the output of equation 2 is probabilistic, the ranking comes with a principled uncertainty<sup>2</sup> measure and confidence intervals. Latter allow a tie when there is no evidence for a clear winner.

## Benefits

The joint scheme yields three properties that ADS lacks:

**Information-Weighted Aggregation.** The second equation rewards a policy's performance on a single route after considering other policies' performances. The practical effect is a redirected incentive: pushing 90 to 100 on an easy route barely moves the rank, while pushing 40 to 50 on a hard route moves it substantially. Effort is reallocated toward the routes that actually separate the leaderboard.

**Informed Benchmark Design.** Benchmark design, currently driven by qualitative review of rollout videos, gains a measured target. Decisions to add, drop, or swap routes can be guided by $\hat\beta_n$ and its uncertainty, rather than by authors' intuitions about what counts as a hard scenario.

**Compute-efficient Validation.** Once $\hat\beta_n$ is known, a new submission only needs to be run on the routes near its expected ability. That ability is set from a prior and refined as the first outcomes come in. Routes far below it are passed almost surely and routes far above are failed almost surely, so their outcomes shift the rank little.

## Drawbacks

While providing many advantages over ADS, the actual implementation of the new ranking scheme requires careful design. Some of many issues that might come up:

**Moving Baseline.** $\hat\theta_s$ is read against the current leaderboard, so a policy's score can shift even when its rollouts do not. A number cited in March can change by June, not because the policy changed, but because newer submissions re-anchored the route difficulties. Reviewers cannot reproduce a cited ranking without knowing the leaderboard snapshot it came from. Publishing versioned snapshots restores reproducibility at the cost of more complexity.

**Adversarial Attacks.** A policy's ability does not depend on its own score, but also others' performance. An attacker can submit weak decoy policies that fail on a chosen target route. The fit then treats that route as harder than it is, and the attacker's primary submission, which passes the route, is rewarded with a higher $\hat\theta_s$. ADS has no analogue, since it never compares across rows. Submission limits and per-team identity verification mitigates this attack vector, at the cost of a flexible leaderboard.

**Estimator Sensitivity.** Given a score matrix, ADS can be reproduced exactly. The posterior in equation 2 requires lots of hyper-parameters and the resulting ranking can shift under alternative hyper-parameters, which also include random seed. To make the situation more complicated, there is no held-out ground-truth ranking to settle the disagreements between hyper-parameter choices.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
