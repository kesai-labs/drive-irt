# IRT: Goodness of Fit

```{include} ../_includes/abstracts/07_goodness_of_fit.md
:parser: myst_parser.sphinx_
```

## Overview

A fitted IRT model returns ability and difficulty estimates, but says nothing about whether those estimates explain the data. Three diagnostics, each answering a different question:

| Diagnostic                   | Asks                                                                | Output                                              | Limit                                       |
| ---------------------------- | ------------------------------------------------------------------- | --------------------------------------------------- | ------------------------------------------- |
| Synthetic parameter recovery | Can the estimator recover known $(\theta^\star, \beta^\star)$?     | Bias, RMSE, rank correlation, CI coverage          | Validates the algorithm, not the model      |
| Person-fit                   | Does each subject's row match its fitted ability?                   | Per-subject contradiction count and residuals       | Cannot tell label noise from real misfit    |
| Item-fit                     | Does each item's column match its fitted difficulty?                | Per-item residual statistics (Outfit, Infit)       | Cutoffs are conventions, not laws           |

Run synthetic first: it is the only setting where calibration is measurable. Person- and item-fit then check the model against real data, where no ground truth exists for the latents themselves.

## Synthetic parameter recovery

Generate from known $(\theta^\star, \beta^\star, \alpha^\star)$, draw $X$ from the forward model, refit, and check whether the estimator recovers the truth. Three checks:

**Bias and RMSE.** Per-subject and per-item $\|\hat\theta - \theta^\star\|_2$ and Spearman $\rho(\hat\theta, \theta^\star)$. Rank correlation matters more than raw RMSE for a benchmark whose output is a ranking.

**Coverage.** Does the 90% posterior interval contain $\theta_s^\star$ 90% of the time? Coverage validates the rank-CI claim directly. Mean-field SVI is known to under-report spread by roughly a factor of two in published IRT benchmarks {cite}`Natesan2016FP`, so coverage will be optimistic unless the interval is widened by a bootstrap or MCMC.

**Misspecification stress-tests.** Generate from $\beta^3$-IRT, binarise at threshold $\tau$, and fit 1PL. Generate two correlated ability dimensions and fit the one-dimensional model. Generate route clusters that share a scenario map and fit the independence model. Measure how much rank order degrades under each violation. This is where the structural assumptions are interrogated.

```{margin}
**Why synthetic alone is not enough.** Fitting the generating model on its own samples guarantees success. Synthetic recovery says nothing about whether real AV scores actually look like $\beta^3$-IRT. tinyBenchmarks {cite}`Polo2024ICML` used IRT to compress LLM benchmarks with no fit diagnostics beyond synthetic, and a later reanalysis found severe misfit across all datasets {cite}`Wang2025AdaptiveLLM`.
```

Synthetic comes first in any results section: it is cheap, it validates the CI machinery, and it is the only setting where calibration is measurable directly. The remaining sections address fit on real responses.

## Person-fit statistics

For each cell $(s, n)$, check whether the ability and difficulty ordering implied by the posterior is consistent with the observed outcome. A cell is a confident violation when the CIs on $\theta_s$ and $\beta_n$ do not overlap but the outcome contradicts the implied ordering:

$$g_{s,n} = \mathbb{1}\!\left[q_{97.5}(\theta_s) < q_{2.5}(\beta_n)\right] \cdot \mathbb{1}\!\left[X_{s,n} > 0.5\right] + \mathbb{1}\!\left[q_{2.5}(\theta_s) > q_{97.5}(\beta_n)\right] \cdot \mathbb{1}\!\left[X_{s,n} < 0.5\right].$$

The first term flags a planner confidently below route difficulty that still passes; the second flags the mirror case. Three readouts:

| Readout       | Formula                            | Reads as                                            |
| ------------- | ---------------------------------- | --------------------------------------------------- |
| Global misfit | $\frac{1}{SN}\sum_{s,n} g_{s,n}$  | Single goodness-of-fit number; lower is better      |
| Per-subject   | $\sum_n g_{s,n}$                  | Aberrant planners                                   |
| Per-item      | $\sum_s g_{s,n}$                  | Routes systematically misfitting                    |

```{margin}
**The "aberrant planner" caveat.** In psychometrics, person-fit is designed to detect invalid human responses: cheating, guessing, inattention. That framing does not transfer. A planner with high $\sum_n g_{s,n}$ is not cheating; it has either a corrupted submission (the closest analogue, where discarding makes sense) or a specialisation the one-dimensional model cannot represent. $g_{s,n}$ alone cannot tell the two apart.
```

### Binary responses: classification view

$g_{s,n}$ keeps only the cells with confidently-disjoint CIs and ignores the rest. Under 1PL every cell also carries a binary prediction $\hat X_{s,n} = \mathbb{1}[\hat p_{s,n} > 0.5]$ with $\hat p_{s,n} = \sigma(\hat\theta_s - \hat\beta_n)$, so the matrix recovery can be scored as a classification problem. Treating $X_{s,n} = 1$ as the positive class:

| Quantity  | Formula                                                                                   |
| --------- | ----------------------------------------------------------------------------------------- |
| Accuracy  | $\frac{1}{SN}\sum_{s,n} \mathbb{1}[\hat X_{s,n} = X_{s,n}]$                              |
| Precision | $\sum_{s,n} \hat X_{s,n}\, X_{s,n} \,\big/\, \sum_{s,n} \hat X_{s,n}$                    |
| Recall    | $\sum_{s,n} \hat X_{s,n}\, X_{s,n} \,\big/\, \sum_{s,n} X_{s,n}$                         |
| F1        | $2 \cdot \text{Precision} \cdot \text{Recall} \,/\, (\text{Precision} + \text{Recall})$  |

Per-subject and per-item versions restrict the sums to a single row or column. A planner with low row-accuracy is aberrant; a route with low column-accuracy is misfitting.

These flag the same contradiction $g_{s,n}$ does (model said one thing, outcome the other) without the disjoint-CI gate, so they pick up label noise alongside systematic misfit. Use them alongside $g_{s,n}$, not in place of it: $g_{s,n}$ isolates confident violations, classification metrics summarise how well the binarised mean matches the matrix overall.

### Continuous responses

For $\beta^3$-IRT, $X_{s,n} \in [0, 1]$ and the indicator $\mathbb{1}[X_{s,n} > 0.5]$ collapses most of the signal. Two extensions.

**Continuous violation magnitude.** Replace each indicator with the gap between observation and the model's expected response $\hat p_{s,n} = \sigma(\hat\alpha_n(\text{logit}\,\hat\theta_s - \text{logit}\,\hat\beta_n))$:

$$\tilde g_{s,n} = \mathbb{1}\!\left[q_{97.5}(\theta_s) < q_{2.5}(\beta_n)\right] \cdot \max(X_{s,n} - \hat p_{s,n}, 0) + \mathbb{1}\!\left[q_{2.5}(\theta_s) > q_{97.5}(\beta_n)\right] \cdot \max(\hat p_{s,n} - X_{s,n}, 0).$$

A confident-ordering cell is now contradicted in proportion to how much the score over- or under-shoots the prediction, instead of by a single bit. Per-subject and per-item sums carry the same interpretation as before.

**Person Outfit and Infit.** Mirror the item-fit machinery row-wise. The standardised residual divides by Beta variance rather than Bernoulli variance:

$$z_{s,n} = \frac{X_{s,n} - \hat p_{s,n}}{\sqrt{\hat\nu_{s,n}}}, \qquad \hat\nu_{s,n} = \frac{\hat p_{s,n}(1 - \hat p_{s,n})}{p_{s,n} + q_{s,n} + 1},$$

where $p_{s,n}, q_{s,n}$ are the fitted Beta shape parameters. Person Outfit and Infit are then

$$\text{Outfit}_s = \frac{1}{N}\sum_n z_{s,n}^2, \qquad \text{Infit}_s = \frac{\sum_n \hat\nu_{s,n}\, z_{s,n}^2}{\sum_n \hat\nu_{s,n}}.$$

Both have expected value 1 under a well-fitting model. Outfit much above 1 means responses noisier than the model predicts. Well below 1 means tighter than expected, often a planner doing the same thing on every route regardless of difficulty. The same row-wise $\sum_n z_{s,n}^2$ summary applies under 1PL with Bernoulli variance and gives a continuous person-fit number that complements the binary $\sum_n g_{s,n}$.

## Item-fit

Per-item analogues of the person-fit Outfit and Infit. Both summarise how a route's observed scores match the model's predictions, but they weight residuals differently.

For each cell, the standardised residual is

$$z_{s,n} = \frac{X_{s,n} - \hat p_{s,n}}{\sqrt{\hat p_{s,n}(1 - \hat p_{s,n})}}, \qquad \hat p_{s,n} = \sigma(\alpha_n(\theta_s - \beta_n)).$$

Outfit is the unweighted mean of squared residuals across all planners for route $n$:

$$\text{Outfit}_n = \frac{1}{S}\sum_s z_{s,n}^2.$$

A single planner far from the route's difficulty (very easy or very hard for them) dominates the sum, so Outfit is sensitive to outliers. Infit down-weights those distant planners:

$$\text{Infit}_n = \frac{\sum_s \hat p_{s,n}(1 - \hat p_{s,n})\, z_{s,n}^2}{\sum_s \hat p_{s,n}(1 - \hat p_{s,n})}.$$

```{margin}
**Why $\hat p(1 - \hat p)$ as the weight.** It is the Bernoulli variance, maximised at $\hat p = 0.5$ where the route is most informative and shrinking toward zero when the outcome is a foregone conclusion. Infit therefore reports misfit in the zone the route was meant to discriminate.
```

Both have expected value 1 under a well-fitting model:

| Statistic | Weight                          | Sensitive to                          | Reads as                                                 |
| --------- | ------------------------------- | ------------------------------------- | -------------------------------------------------------- |
| Outfit    | Uniform across planners         | Outliers far from route difficulty    | Erratic responses anywhere on the ability scale          |
| Infit     | $\hat p(1 - \hat p)$, peaks at 0.5 | Misfit in the informative zone        | Misfit among planners the route is meant to discriminate |

Values above 1 indicate more noise than the model predicts (the route is erratic). Values below 1 indicate less variance than expected (the route is redundant or too easy/hard for the planner pool). In educational testing the conventional flags are $> 1.3$ for underfit and $> 1.5$ for serious underfit, but these cutoffs should be treated as rough guides rather than hard rules. A route flagged by either statistic is a candidate for inspection or removal.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
