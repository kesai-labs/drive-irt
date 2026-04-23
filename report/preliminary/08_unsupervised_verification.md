# Unsupervised Verification

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Synthetic data and parameter recovery

Synthetic experiments answer target (1). Generate from known $(\theta^\star, \beta^\star, \alpha^\star)$, draw $X$ from the forward model, refit, and check whether the estimator recovers the truth.

**Bias and RMSE.** Per-subject and per-item $\|\hat\theta - \theta^\star\|_2$ and Spearman $\rho(\hat\theta, \theta^\star)$. Rank correlation matters more than raw RMSE for a benchmark whose output is a ranking.

**Coverage.** Does the 90% posterior interval contain $\theta_s^\star$ 90% of the time? Coverage directly validates the rank-CI claim. Mean-field SVI is known to under-report spread by roughly a factor of two in published IRT benchmarks {cite}`Natesan2016FP`, so coverage will be optimistic unless the interval is widened by a bootstrap or NUTS.

**Misspecification stress-tests.** Generate from $\beta^3$-IRT, binarise at a threshold $\tau$, and fit 1PL; generate with two correlated ability dimensions and fit the one-dimensional model; generate with route clusters that share a scenario map and fit the independence model. Measure how much rank order degrades under each violation. This is where the structural assumptions are interrogated.

Put synthetic first in any results section: it is cheap, it validates the CI machinery directly, and it is the only setting where calibration can be measured directly.

**Limit.** Fitting the generating model on its own samples guarantees success. Synthetic recovery says nothing about whether real AV scores actually look like $\beta^3$-IRT. tinyBenchmarks {cite}`Polo2024ICML` used IRT to compress LLM benchmarks with no fit diagnostics beyond synthetic; a later reanalysis found severe misfit across all datasets {cite}`Wang2025AdaptiveLLM`. The remaining sections address model-data fit and external validity directly.

## Person-fit statistics

A person-fit statistic asks, after fitting: does subject $s$'s observed response pattern look like the model expects for someone with estimated ability $\hat\theta_s$? Aberrant planners (broken submissions, mismatched route distributions) show up here.

A Guttman error is a pair of items $(n, n')$ where item $n$ is harder than $n'$ (i.e. $\hat\beta_n > \hat\beta_{n'}$) but subject $s$ passes $n$ and fails $n'$: the harder item was passed and the easier one failed. The count $G(s)$ of all such pairs for subject $s$ is one of the simplest and best-studied person-fit statistics {cite}`Meijer1994APM`.

For continuous responses and a Bayesian posterior, the uncertainty-aware version replaces a hard threshold on difficulty with a comparison of posterior intervals. For a pair $(n, n')$ to count as a confident Guttman violation, the CIs on $\beta$ must not overlap and the response must contradict the expected order:

$$G_{\text{unc}}(s) = \sum_{n,\,n'} \mathbb{1}\!\left[q_{97.5}(\beta_n) < q_{2.5}(\beta_{n'})\right] \cdot \mathbb{1}\!\left[X_{s,n} > X_{s,n'}\right].$$

The first indicator checks that item $n$ is confidently easier than $n'$; the second checks that subject $s$ nonetheless scored higher on the harder item. A large $G_{\text{unc}}(s)$ flags a planner whose outcomes are hard to explain under the fitted model.

For a single item rather than a pair, the analogous per-cell check is:

$$g_{s,n} = \mathbb{1}\!\left[q_{97.5}(\theta_s) < q_{2.5}(\beta_n)\right] \cdot \mathbb{1}\!\left[X_{s,n} > 0.5\right] + \mathbb{1}\!\left[q_{2.5}(\theta_s) > q_{97.5}(\beta_n)\right] \cdot \mathbb{1}\!\left[X_{s,n} < 0.5\right],$$

where the first term flags a confident "planner well below route difficulty, yet passes" and the second flags the mirror case. Summing $g_{s,n}$ over items gives an item-level decomposition of $G_{\text{unc}}(s)$, useful for identifying which routes drive the aberrance.

## Posterior predictive model checking

Posterior predictive model checking (PPMC) is the unified Bayesian framework for target (2) {cite}`Sinharay2006Psychometrika`. It subsumes person-fit and item-fit into a single computational template and sidesteps the calibration-bias problem in Section 2.3 because the comparison is always within the same posterior.

**Algorithm.**

1. Draw $T$ posterior samples $(\theta^{(t)}, \beta^{(t)}, \alpha^{(t)})$ from the fitted posterior.
2. For each sample, simulate a replicated matrix $X^{\text{rep},(t)}$ from the forward model.
3. Choose a discrepancy measure $D(X, \theta, \beta, \alpha)$.
4. Compute the posterior predictive $p$-value $\mathrm{PPP} = \Pr(D(X^{\text{rep}}) \ge D(X) \mid X)$. A PPP near 0 or 1 flags misfit.

The choice of $D$ is the critical design decision. Sinharay, Johnson, and Stern (2006) tested many candidates on real test data {cite}`Sinharay2006Psychometrika`; the winners are:

| Discrepancy $D$ | Misfit it catches |
| --- | --- |
| Guttman-error count $G$ | Scalogram violations: the most direct test of the ability-difficulty ordering |
| Item-pair odds ratios | Local dependence between pairs of items (route clusters) |
| Observed-score distribution | Global distributional misfit; shape of the total-score histogram |
| Biserial correlations | Discrimination ($\alpha$) misspecification |
| Per-item residual variance | Heteroskedastic routes |

For our setting, the Guttman-count discrepancy formalises the intuition in Section 2 in a fully Bayesian way: compare the observed $G_{\text{unc}}$ to the distribution of $G_{\text{unc}}^{(t)}$ computed on replicated data drawn from the posterior. A PPP near 0 means the real data has far more Guttman errors than the model expects, which is evidence of structural misfit.

## Item-fit and local independence

Item-fit statistics ask the same question as person-fit but at the item level.

**Infit and Outfit.** Weighted and unweighted mean-squares of standardised residuals $(X_{s,n} - \hat X_{s,n})$ per item. Infit is sensitive to subjects near the item difficulty; Outfit is sensitive to subjects far from it. Items with Outfit $\gg 1$ are noisy in a way the model does not account for.

**Yen's $Q_3$.** The most important item-level diagnostic for our setup. IRT assumes conditional independence of items given $\theta$. Routes that share a scenario generator, map, or traffic seed violate this. $Q_3$ for a pair $(n, n')$ is the Pearson correlation of residuals across subjects:

$$Q_3(n, n') = \mathrm{Corr}_s\!\left(X_{s,n} - \hat X_{s,n},\; X_{s,n'} - \hat X_{s,n'}\right).$$

Values substantially above zero flag locally dependent pairs. Positive $Q_3$ between routes in the same scenario cluster is the most likely structural violation in the AV setting.

## Invariance and stability

These checks require only $X$ and are robust to model choice.

**Split-half on items.** Refit on two random halves of routes, compute Spearman $\rho(\hat\theta^{\text{half-1}}, \hat\theta^{\text{half-2}})$. High $\rho$ means the planner ranking is stable to which routes happened to be included. This is the IRT equivalent of split-half reliability. Report alongside the main result; a benchmark with split-half $\rho < 0.8$ does not support the ranking claim.

**Held-out log-likelihood.** Hold out a fraction of cells from $X$, fit on the remainder, predict held-out entries, and compare mean log-likelihood against baselines: the naive row-mean predictor, the column-mean predictor, and a one-way additive model. This is the validation protocol used by Chen et al. to establish $\beta^3$-IRT over prior IRT variants {cite}`Chen2019AISTATS`. For a Bayesian fit, PSIS-LOO {cite}`Vehtari2017STAT` avoids the hard train/test split by reweighting posterior samples and is implemented in ArviZ.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
