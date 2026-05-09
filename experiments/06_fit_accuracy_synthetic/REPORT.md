# Fit Accuracy Diagnostics on Zero-One-Inflated Synthetic

**Question.** For a single seed at YAML defaults, how close is each fitted model's expected response $\hat p_{s,n}$ to the observed $X_{s,n}$ on the zero-one-inflated synthetic dataset, how well does each method recover the ground-truth latents $\theta^\star$ / $\beta^\star$, and where does each family disagree confidently with the data?

This experiment is the synthetic-data companion to [04_fit_accuracy_navhard](../04_fit_accuracy_navhard/REPORT.md). Same six methods, same diagnostic recipes, plus the missing first row of the [docs/preliminary/07_goodness_of_fit.md](../../docs/preliminary/07_goodness_of_fit.md) goodness-of-fit table (synthetic data recovery), which NavHard cannot supply.

The dataset is the zero-one-inflated synthetic draw at YAML defaults: a 1PL Beta-IRT base draw with $\theta^\star, \beta^\star \sim \text{Uniform}(-1, 1)$ and $\phi = 30$, with 15% i.i.d. Bernoulli zero-spike and 1% i.i.d. Bernoulli one-spike layered on top. Matrix shape is $S = 30$ subjects by $N = 120$ items.

## Protocol

Six single-seed unidim fits on the zero-one-inflated synthetic dataset at YAML defaults:

- `1PL` (`ranking_algorithms=1pl_irt`, threshold 0.7, hierarchical priors)
- `2PL` (`ranking_algorithms=2pl_irt`, threshold 0.7, hierarchical priors)
- `Beta` (`ranking_algorithms=beta_irt`, continuous response, hierarchical priors)
- `Beta3` (`ranking_algorithms=beta3_irt`, paper-faithful per-item gamma)
- `ZOIB` (`ranking_algorithms=zoi_beta_irt`, hierarchical priors)
- `ZOIB3` (`ranking_algorithms=zoi_beta3_irt`, paper-faithful per-item gamma)

Run: [script.sh](script.sh). Outputs land at `outputs/experiments/06_fit_accuracy_synthetic/{method}/`.

Aggregation: [aggregate.py](aggregate.py). Per-method drilldown: [notebook.py](notebook.py).

### Diagnostic 0: Synthetic Data Recovery

For each method, scatter fitted $\hat\theta$ against true $\theta^\star$ and fitted $\hat\beta$ against true $\beta^\star$, and report Pearson and Spearman per series.

The four families fit on different latent scales: 1PL / 2PL / Beta on the real line, Beta3 / ZOIB3 on $(0, 1)$, ZOIB inner Beta on the real line. Pearson on raw fitted vs raw GT values is therefore not directly comparable across columns; Spearman is the cross-method headline (rank-order recovery, scale-invariant).

### Diagnostic 1: Mean Fit, Residual, Reliability

For each method, reconstruct the predicted matrix $\hat p_{s,n}$ and compare against the observed $X_{s,n}$:

- **1PL, 2PL, Beta:** $\hat p_{s,n} = \sigma(a_n (\theta_s - \beta_n))$ with $a_n = 1$ for 1PL and Beta.
- **Beta3:** $\hat p_{s,n} = \sigma(\alpha_n (\operatorname{logit}\theta_s - \operatorname{logit}\beta_n))$ on $\theta, \beta \in (0, 1)$.
- **ZOIB / ZOIB3:** marginal expected response $E[X_{s,n}] = (1 - \pi_0) (\pi_1 + (1 - \pi_1) \mu_{\text{inner}})$ collapses both spikes against the observed $X$.

Three predictive checks per method: per-cell scatter $\hat p$ vs $X$, residual hexbin $X - \hat p$ vs $\hat p$, reliability curve binned into ten equal-mass deciles of $\hat p$.

### Diagnostic 2: Confident Violation g (Binary 1PL / 2PL)

A cell is a confident violation when the 95% per-factor CIs on $\theta_s$ and $\beta_n$ are disjoint and the binarised outcome contradicts the implied ordering:

$$g_{s,n} = \mathbb{1}[q_{97.5}(\theta_s) < q_{2.5}(\beta_n)] \cdot X^{\text{bin}}_{s,n} + \mathbb{1}[q_{2.5}(\theta_s) > q_{97.5}(\beta_n)] \cdot (1 - X^{\text{bin}}_{s,n}).$$

The 95% CI is read off the variational guide as $\hat\mu \pm 1.96\,\hat\sigma$, the Gaussian recipe from [docs/preliminary/06_parameter_uncertainty_quantification.md](../../docs/preliminary/06_parameter_uncertainty_quantification.md). $X^{\text{bin}} = \mathbb{1}[X \geq 0.7]$ matches the dataset threshold the algorithm was fitted on.

### Diagnostic 3: Classification Metrics (Binary 1PL / 2PL)

Treat $X^{\text{bin}}$ as the ground-truth label and $\hat X = \mathbb{1}[\hat p > 0.5]$ as the model's binary prediction. Report accuracy, precision, recall, F1.

### Diagnostic 4: Continuous Violation Magnitude g_tilde (Beta, Beta3, ZOIB, ZOIB3)

Replace each binary indicator on $X$ with the signed gap to the model's expected response:

$$\tilde g_{s,n} = \mathbb{1}[q_{97.5}(\theta_s) < q_{2.5}(\beta_n)] \cdot \max(X_{s,n} - \hat p_{s,n}, 0) + \mathbb{1}[q_{2.5}(\theta_s) > q_{97.5}(\beta_n)] \cdot \max(\hat p_{s,n} - X_{s,n}, 0).$$

Same disjoint-CI gate as $g$. For Beta3 / ZOIB3 the latents live in $(0, 1)$, so the per-factor stds (delta-method propagated by the algorithm) carry directly into the 95% CI on the same scale; CI bounds are clipped to $[0, 1]$ before the comparison.

## Headline

_Filled in after the fits + aggregate run._
