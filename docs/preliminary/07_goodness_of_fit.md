# IRT: Goodness of Fit

```{include} ../_includes/abstracts/07_goodness_of_fit.md
:parser: myst_parser.sphinx_
```

## Overview

A fitted IRT model returns ability and difficulty estimates, but says nothing about whether those estimates explain the data. Five diagnostics, each filling a gap the previous one leaves:

| Diagnostic                                       | Asks                                                                    | Output                                                  | Limit                                                |
| ------------------------------------------------ | ----------------------------------------------------------------------- | ------------------------------------------------------- | ---------------------------------------------------- |
| Synthetic data recovery                          | Does the estimator recover ground truth and reproduce the response matrix? | Scatter, RMSE, Spearman, coverage, residual / PIT plots | Validates the algorithm; real-data validity needs the rest |
| Confident-violation count $g_{s,n}$              | Does the posterior ordering agree with the responses?                  | Per-subject and per-item sums                           | Disjoint-CI gate is conservative                     |
| Classification metrics                           | Does the binarised mean recover the binary outcome matrix?              | Accuracy, precision, recall, F1                         | Mixes label noise and systematic misfit              |
| Continuous violation magnitude $\tilde g_{s,n}$ | Same as $g$, graded for continuous $X \in [0, 1]$                       | Per-subject and per-item sums                           | Loses the sign of the over- vs under-shoot           |
| Outfit and Infit                                 | Are residuals on each row / column larger than the model expects?       | Per-subject and per-item statistics                     | Cutoffs are conventions, not laws                    |

Run synthetic recovery first: it is the only setting where the estimator is checked against ground truth.

## Synthetic data recovery

Generate from a known $(\theta^\star, \beta^\star, \alpha^\star)$, draw $X$, refit, and ask whether the truth comes back. A scatter of $\hat\theta$ against $\theta^\star$ shows recovery directly; rank-monotonicity is the headline, summarised by Spearman $\rho$. RMSE collapses pointwise error. Coverage of the 90% posterior interval is the sharp test of the rank-CI claim: mean-field SVI is known to under-report spread by roughly a factor of two in published IRT benchmarks {cite}`Natesan2016FP`, and coverage is the diagnostic that catches it.

Three predictive checks on the same $X$ catch likelihood-level failures the recovery scatter misses:

| Plot                                                        | Catches                                     | Failure shape                                                                  |
| ----------------------------------------------------------- | ------------------------------------------- | ------------------------------------------------------------------------------ |
| Scatter of $\hat p_{s,n}$ vs $X_{s,n}$                      | Mean-fit accuracy                           | Off-diagonal mass                                                              |
| Residual hexbin $X - \hat p$ vs $\hat p$                    | Heteroscedasticity (wrong dispersion model) | Trumpet fan; suggests a per-item $\phi_n$                                      |
| PIT histogram (continuous) or reliability diagram (binary)  | Wrong distribution shape                    | U (too narrow), inverted-U (too wide), left spike (zero-inflation unmodelled) |

```{margin}
**Why synthetic alone is not enough.** Fitting the generating model on its own samples guarantees a result. tinyBenchmarks {cite}`Polo2024ICML` used IRT with no diagnostics beyond synthetic; a later reanalysis found severe misfit across all datasets {cite}`Wang2025AdaptiveLLM`.
```

Misspecification stress-tests bridge synthetic and real: fit 1PL on binarised $\beta^3$ data, fit a one-dimensional model on two correlated dimensions, fit the independence model on clustered routes. The rank-order degradation says how much the published ranking depends on each assumption being correct.

## Confident-violation indicator $g_{s,n}$

Predicted-vs-observed plots and PIT histograms treat the response matrix as a flat collection of cells. The IRT structure says more: $\theta_s$ and $\beta_n$ live on the same axis, and the model implies an ordering between them. The first IRT-specific diagnostic asks whether that ordering agrees with the response.

A cell is a *confident violation* when the CIs on $\theta_s$ and $\beta_n$ do not overlap and the outcome contradicts the implied ordering:

$$g_{s,n} = \mathbb{1}\!\left[q_{97.5}(\theta_s) < q_{2.5}(\beta_n)\right] \cdot \mathbb{1}\!\left[X_{s,n} > 0.5\right] + \mathbb{1}\!\left[q_{2.5}(\theta_s) > q_{97.5}(\beta_n)\right] \cdot \mathbb{1}\!\left[X_{s,n} < 0.5\right].$$

The first term flags a planner confidently below route difficulty that still passes; the second flags the mirror case. The disjoint-CI gate is what makes $g$ stricter than a plain accuracy: it only triggers when the model is sure about the ordering, so a hit is a real contradiction rather than ambiguity.

| Readout       | Formula                            | Reads as                                            |
| ------------- | ---------------------------------- | --------------------------------------------------- |
| Global misfit | $\frac{1}{SN}\sum_{s,n} g_{s,n}$  | Single goodness-of-fit number; lower is better      |
| Per-subject   | $\sum_n g_{s,n}$                  | Aberrant planners                                   |
| Per-item      | $\sum_s g_{s,n}$                  | Routes systematically misfitting                    |

```{margin}
**The "aberrant planner" caveat.** In psychometrics, person-fit detects invalid human responses: cheating, guessing, inattention. That framing does not transfer. A planner with high $\sum_n g_{s,n}$ is not cheating; it has either a corrupted submission (discard) or a specialisation the one-dimensional model cannot represent. $g$ alone cannot tell the two apart.
```

## Classification view

$g_{s,n}$ keeps only cells with confidently-disjoint CIs and discards the rest. Under 1PL, every cell carries a binary prediction $\hat X_{s,n} = \mathbb{1}[\hat p_{s,n} > 0.5]$ with $\hat p_{s,n} = \sigma(\hat\theta_s - \hat\beta_n)$, so the matrix recovery can be scored as a classification problem against the observed binary outcomes. Treating $X_{s,n} = 1$ as the positive class:

| Quantity  | Formula                                                                                   |
| --------- | ----------------------------------------------------------------------------------------- |
| Accuracy  | $\frac{1}{SN}\sum_{s,n} \mathbb{1}[\hat X_{s,n} = X_{s,n}]$                              |
| Precision | $\sum_{s,n} \hat X_{s,n}\, X_{s,n} \,\big/\, \sum_{s,n} \hat X_{s,n}$                    |
| Recall    | $\sum_{s,n} \hat X_{s,n}\, X_{s,n} \,\big/\, \sum_{s,n} X_{s,n}$                         |
| F1        | $2 \cdot \text{Precision} \cdot \text{Recall} \,/\, (\text{Precision} + \text{Recall})$  |

Per-subject and per-item versions restrict the sums to a single row or column. A planner with low row-accuracy is aberrant; a route with low column-accuracy is misfitting. These flag the same contradiction $g$ does (model said one thing, outcome the other) but without the disjoint-CI gate, so they pick up label noise alongside systematic misfit. Use them alongside $g$, not in place of it: $g$ isolates confident violations, classification metrics summarise how well the binarised mean matches the matrix overall.

## Continuous violation magnitude

For $\beta^3$-IRT, $X_{s,n} \in [0, 1]$ and the indicator $\mathbb{1}[X_{s,n} > 0.5]$ in $g$ collapses most of the signal into one bit. Replace each indicator with the gap between the observation and the model's expected response $\hat p_{s,n} = \sigma(\hat\alpha_n(\text{logit}\,\hat\theta_s - \text{logit}\,\hat\beta_n))$:

$$\tilde g_{s,n} = \mathbb{1}\!\left[q_{97.5}(\theta_s) < q_{2.5}(\beta_n)\right] \cdot \max(X_{s,n} - \hat p_{s,n}, 0) + \mathbb{1}\!\left[q_{2.5}(\theta_s) > q_{97.5}(\beta_n)\right] \cdot \max(\hat p_{s,n} - X_{s,n}, 0).$$

A confident-ordering cell is now contradicted in proportion to how much the score over- or under-shoots the prediction, instead of by a single bit. Per-subject and per-item sums carry the same interpretation as for $g$: aberrant planners and misfitting routes, now graded rather than counted.

## Outfit and Infit

$g$ and $\tilde g$ only fire on cells with confidently-disjoint CIs. Outfit and Infit are the unconditional versions: squared-residual aggregates that summarise misfit on every cell, so a subject or item can fit poorly without ever crossing a confidence threshold. The same machinery applies row-wise (per subject, person-fit) and column-wise (per item, item-fit).

The standardised residual divides by the model's predicted variance $\hat\nu_{s,n}$:

$$z_{s,n} = \frac{X_{s,n} - \hat p_{s,n}}{\sqrt{\hat\nu_{s,n}}},$$

where $\hat\nu_{s,n} = \hat p_{s,n}(1 - \hat p_{s,n})$ under 1PL and 2PL (Bernoulli), and $\hat\nu_{s,n} = \hat p_{s,n}(1 - \hat p_{s,n}) / (p_{s,n} + q_{s,n} + 1)$ under $\beta^3$-IRT (Beta).

Per subject (row-wise):

$$\text{Outfit}_s = \frac{1}{N}\sum_n z_{s,n}^2, \qquad \text{Infit}_s = \frac{\sum_n \hat\nu_{s,n}\, z_{s,n}^2}{\sum_n \hat\nu_{s,n}}.$$

Per item (column-wise):

$$\text{Outfit}_n = \frac{1}{S}\sum_s z_{s,n}^2, \qquad \text{Infit}_n = \frac{\sum_s \hat\nu_{s,n}\, z_{s,n}^2}{\sum_s \hat\nu_{s,n}}.$$

```{margin}
**Why $\hat\nu$ as the Infit weight.** The Bernoulli variance $\hat p(1 - \hat p)$ peaks at $\hat p = 0.5$ where the route is most informative and shrinks toward zero when the outcome is a foregone conclusion. Infit therefore reports misfit in the zone where the route is meant to discriminate.
```

The Outfit-vs-Infit split mirrors a familiar trade-off:

| Statistic | Weight                              | Sensitive to                          | Reads as                                                 |
| --------- | ----------------------------------- | ------------------------------------- | -------------------------------------------------------- |
| Outfit    | Uniform across cells                | Outliers far from the latent crossing | Erratic responses anywhere on the ability scale          |
| Infit     | $\hat\nu$, peaks at the crossing    | Misfit in the informative zone        | Misfit among subjects the item is meant to discriminate  |

Both have expected value 1 under a well-fitting model. Above 1 means more noise than predicted (the row or column is erratic); below 1 means less variance than expected (the row or column is too redundant or too easy/hard for the pool). In educational testing, $> 1.3$ flags underfit and $> 1.5$ flags serious underfit, but these cutoffs are rough guides rather than hard rules. A subject or item flagged by either statistic is a candidate for inspection or removal.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
