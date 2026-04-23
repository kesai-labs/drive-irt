# Unsupervised Verification

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Synthetic data and parameter recovery

Synthetic experiments answer target (1). Generate from known $(\theta^\star, \beta^\star, \alpha^\star)$, draw $X$ from the forward model, refit, and check whether the estimator recovers the truth.

**Bias and RMSE.** Per-subject and per-item $\|\hat\theta - \theta^\star\|_2$ and Spearman $\rho(\hat\theta, \theta^\star)$. Rank correlation matters more than raw RMSE for a benchmark whose output is a ranking.

**Coverage.** Does the 90% posterior interval contain $\theta_s^\star$ 90% of the time? Coverage directly validates the rank-CI claim. Mean-field SVI is known to under-report spread by roughly a factor of two in published IRT benchmarks {cite}`Natesan2016FP`, so coverage will be optimistic unless the interval is widened by a bootstrap or MCMC.

**Misspecification stress-tests.** Generate from $\beta^3$-IRT, binarise at a threshold $\tau$, and fit 1PL; generate with two correlated ability dimensions and fit the one-dimensional model; generate with route clusters that share a scenario map and fit the independence model. Measure how much rank order degrades under each violation. This is where the structural assumptions are interrogated.

Put synthetic first in any results section: it is cheap, it validates the CI machinery directly, and it is the only setting where calibration can be measured directly.

**Limit.** Fitting the generating model on its own samples guarantees success. Synthetic recovery says nothing about whether real AV scores actually look like $\beta^3$-IRT. tinyBenchmarks {cite}`Polo2024ICML` used IRT to compress LLM benchmarks with no fit diagnostics beyond synthetic; a later reanalysis found severe misfit across all datasets {cite}`Wang2025AdaptiveLLM`. The remaining sections address model-data fit and external validity directly.

## Person-fit statistics

For each cell $(s, n)$, check whether the ability and difficulty ordering is consistent with the observed outcome. A cell is a confident violation if the posterior CIs on $\theta_s$ and $\beta_n$ do not overlap but the outcome contradicts the implied ordering:

$$g_{s,n} = \mathbb{1}\!\left[q_{97.5}(\theta_s) < q_{2.5}(\beta_n)\right] \cdot \mathbb{1}\!\left[X_{s,n} > 0.5\right] + \mathbb{1}\!\left[q_{2.5}(\theta_s) > q_{97.5}(\beta_n)\right] \cdot \mathbb{1}\!\left[X_{s,n} < 0.5\right].$$

The first term flags a planner confidently below route difficulty who still passes; the second flags the mirror case. The global fraction $\frac{1}{SN}\sum_{s,n} g_{s,n}$ is a single goodness-of-fit number: lower means the fitted ability and difficulty ordering better explains the observed outcomes. Per-subject sums $\sum_n g_{s,n}$ identify aberrant planners; per-item sums $\sum_s g_{s,n}$ identify routes that are systematically misfitting.

Note: in psychometrics, person-fit statistics are designed to detect invalid human responses: cheating, guessing, or inattention. That framing does not transfer directly. A planner with a high $\sum_n g_{s,n}$ is not "cheating"; it either has a corrupted or misassigned submission (the closest analogue, where discarding makes sense) or it genuinely specialises in a way the one-dimensional IRT model cannot represent. The two cases require different responses, and $g_{s,n}$ alone cannot distinguish them.

## Item-fit

**Infit and Outfit.** Both statistics summarise how well each route's observed scores match the model's predictions, but they weight residuals differently.

For each cell, the standardised residual is

$$z_{s,n} = \frac{X_{s,n} - \hat p_{s,n}}{\sqrt{\hat p_{s,n}(1 - \hat p_{s,n})}}$$

where $\hat p_{s,n} = \sigma(\alpha_n(\theta_s - \beta_n))$ is the model's predicted pass probability. Outfit is the unweighted mean of squared residuals across all planners for route $n$:

$$\text{Outfit}_n = \frac{1}{S}\sum_s z_{s,n}^2.$$

It is sensitive to outliers: a single planner who is far from the route's difficulty (very easy or very hard) dominates the sum. Infit down-weights those distant planners:

$$\text{Infit}_n = \frac{\sum_s \hat p_{s,n}(1-\hat p_{s,n})\, z_{s,n}^2}{\sum_s \hat p_{s,n}(1-\hat p_{s,n})}.$$

The weight $\hat p_{s,n}(1-\hat p_{s,n})$ is maximised when the match is closest (probability near 0.5) and shrinks toward zero when the outcome is a foregone conclusion. Infit therefore reflects misfit in the zone where the route is actually informative.

Both statistics have expected value 1.0 under a well-fitting model. Values substantially above 1 indicate more noise than the model predicts (the route is erratic); values well below 1 indicate less variance than expected (the route is redundant or too easy/hard for the planner pool). In educational testing, the conventional flags are $> 1.3$ for underfit and $> 1.5$ for serious underfit, but these cutoffs should be treated as rough guides rather than hard rules. A route flagged by either statistic is a candidate for inspection or removal.

## Local independence

**Yen's $Q_3$.** IRT assumes that once you know a planner's ability $\theta$, its scores on any two routes are independent. Routes that share a scenario generator, map, or traffic seed will violate this: planners that do well on one will tend to do well on the other for reasons the model has not captured. $Q_3$ checks this directly: compute residuals for every route, then measure the Pearson correlation between pairs:

$$Q_3(n, n') = \mathrm{Corr}_s\!\left(X_{s,n} - \hat X_{s,n},\; X_{s,n'} - \hat X_{s,n'}\right).$$

A value well above zero means those two routes are measuring the same thing twice. The actionable response is to treat them as a cluster rather than independent items, or to drop one.

## Invariance and stability

These checks require only $X$ and are robust to model choice.

**Split-half on items.** Refit on two random halves of routes, compute Spearman $\rho(\hat\theta^{\text{half-1}}, \hat\theta^{\text{half-2}})$. High $\rho$ means the planner ranking is stable to which routes happened to be included. This is the IRT equivalent of split-half reliability. Report alongside the main result; a benchmark with split-half $\rho < 0.8$ does not support the ranking claim.

**Held-out log-likelihood.** Hold out a fraction of cells from $X$, fit on the remainder, predict held-out entries, and compare mean log-likelihood against baselines: the naive row-mean predictor, the column-mean predictor, and a one-way additive model. This is the validation protocol used by Chen et al. to establish $\beta^3$-IRT over prior IRT variants {cite}`Chen2019AISTATS`. For a Bayesian fit, PSIS-LOO {cite}`Vehtari2017STAT` avoids the hard train/test split by reweighting posterior samples and is implemented in ArviZ.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
