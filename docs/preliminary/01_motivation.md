# Motivation

```{include} ../_includes/abstracts/01_motivation.md
:parser: myst_parser.sphinx_
```

## Background

Virtually all contemporaneous AV leaderboards rank driving policies by Average Driving Score (DS). For a driving policy $s$ benchmarked on $N$ routes with per-route scores $X_{s,n} \in [0, 1]$, the leaderboard score is

```{margin}
$X_{s,n}$ could be any per-route quality in $[0, 1]$: success rate, comfort, displacement error, a learned reward, a mixture of those, etc.
```

$$\bar{X}_s \;=\; \frac{1}{N} \sum_{n=1}^{N} X_{s,n}.$$

Two properties follow from this form. First, each route is weighted uniformly, independent of how informative it is. Second, $\bar{X}_s$ depends only on row $s$ of the response matrix, so a driving policy's score is set in isolation from the rest of the field. Motivated by this, we propose a joint ranking scheme, where driving policies' abilities $\theta$ as well as as scenarios' difficulties $\beta$ are read off as a posterior over the full response matrix,

$$p(\theta, \beta \mid X) \;\propto\; p(X \mid \theta, \beta) \cdot p( \theta, \beta)$$

In this scheme, the estimate $\hat\theta_s$ of a driving policy depends on other driving policies' performances and each scenario gets an estimated parameter $\hat\beta_n$ depending on how the driving policies do in this scenario. Utilizing a probabilistic notion, the output ranking is further enriched with confidence intervals, which allow a tie when there is no evidence for a clear winner.

## Advantages

The joint scheme yields three properties that Average DS lacks. The first realizes the informative-weighting fix announced above; the other two fall out of having $\hat\beta_n$ as a byproduct of fitting $\hat\theta_s$.

**Information-Weighted Aggregation.** The likelihood weights each route by how strongly it separates policies in the current field. Routes the field uniformly clears and routes the field uniformly fails contribute little to $\hat\theta_s$; routes near the field's ability boundary contribute most. This is not an added feature but a standard property of likelihood estimation under any non-degenerate response model. The practical effect is a redirected incentive: pushing 90 to 100 on an easy route barely moves the rank, while pushing 40 to 50 on a hard route moves it substantially. Effort is reallocated toward the routes that actually separate the field.

**Calibrated Benchmark Curation.** The same fit that produces $\hat\theta_s$ also produces $\hat\beta_n$ with a confidence interval. Benchmark design, currently driven by qualitative review of rollout videos, gains a measured target. Adding, pruning, and replacing routes can be evaluated against quantities the estimator has already produced, rather than against authors' intuitions about what counts as a hard scenario.

**Subset Validation.** Once route difficulties are known, most routes carry little information about rank. A submission can be validated on a high-information subset, on the order of half the suite, and recover the same rank confidence at a fraction of the compute. The saving grows with the suite, since the informative subset stays small.

## Disadvantages

The same coupling that yields these properties carries costs Average DS does not. The first two are consequences of pool dependence; the third is the price of replacing a closed-form average with a fitted estimator.

**Moving Baseline.** Ability is read against the current pool, so a model's score shifts as the pool changes. A number cited at paper submission can be invalidated by camera-ready, and reviewers cannot reproduce the ranking against a moving scale. Freezing a calibration pool or publishing versioned snapshots restores a stable scale.

**Sybil Attacks.** Difficulty is inferred from the pool, so weak decoys can inflate the apparent difficulty of a target route and lift a primary submission's apparent ability. The attack has no analogue under Average DS, which never reads across rows. Submission limits and per-team verification close the channel.

**Estimator Sensitivity.** Average DS is computable by hand. An inferred ability is a fitted value, parameterized by priors, a link function, and a choice of response model, and different choices can reshuffle the ranking. The result therefore carries a methodological footprint that a simple mean does not.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
