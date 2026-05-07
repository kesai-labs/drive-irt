# IRT: Uncertainty Quantification

```{include} ../_includes/abstracts/06_parameter_uncertainty_quantification.md
:parser: myst_parser.sphinx_
```

## Overview

| Recipe                          | Fitter | What it uses                                     | Cost                    | Assumption                | Notes                                                              |
| ------------------------------- | ------ | ------------------------------------------------ | ----------------------- | ------------------------------- | ------------------------------------------------------------------ |
| Posterior percentile / HDI      | MCMC   | MCMC draws                                       | Expensive MCMC sampling | Exact in the sample limit       | Gold standard                                    |
| Variational per-factor $\sigma$ | SVI    | Guide parameters                                 | Free, from the fit      | Factors are independent         | Baseline; can under-report spread                          |
| Non-parametric bootstrap        | Any    | Resample items or subjects                       | $B \times 1$ fits       | Rows / columns are i.i.d.       | Model-agnostic; cheap when wrapped around an SVI fit               |
| Parametric bootstrap            | Any    | Simulate from fitted model                       | $B \times 1$ fits       | Model is the truth              | Sensitive to misspecification; usually dominated by non-parametric |
| Seed variance                   | Any    | Refits over many seeds, aggregated after linking | $N_\text{seed}$ fits    | Seeds proxy training-side noise | Orthogonal axis: captures optimiser noise                          |

## Posterior credible intervals (MCMC)

Given $T$ MCMC draws $\{\theta^{(t)}\}_{t=1}^T$, every subject's posterior is already available as a sample cloud, so the credible interval is a quantile read off from the draws:

$$\mathrm{Percentile\ CI}_s = \big[Q_{0.025}\big(\theta_s^{(1:T)}\big),\; Q_{0.975}\big(\theta_s^{(1:T)}\big)\big],$$

$$\mathrm{HDI}_s = \text{shortest interval containing 95% of } \theta_s^{(1:T)}.$$

```{margin}
**Reparameterisation-invariance.** Several IRT latents are sampled in log-space (positive support: $\alpha_n$, $\phi$) but reported on the natural scale. The percentile CI survives the switch with no loss: if $[L, U]$ covers $95\%$ of $\log\alpha$, then $[e^L, e^U]$ covers $95\%$ of $\alpha$, same coverage. The HDI does not, because "shortest interval" depends on the scale you measure length on. So with HDI you must compute on the scale you want to report and HDIs from different parameterisations are not comparable; with the percentile CI the choice does not matter.
```

The percentile CI puts $2.5\%$ in each tail and is invariant to monotone reparameterisation. The HDI is the shortest interval covering the same mass and tracks the asymmetry of skewed posteriors (e.g. $\alpha_n$ under LogNormal). Report the HDI when the posterior is asymmetric; report the percentile CI when reparameterisation-invariance matters.

## Variational per-factor $\sigma$

Mean-field SVI fits a guide $q_\phi = \prod_k \mathcal{N}(\mu_k, \sigma_k)$ (or LogNormal / logit-Normal factors as the support requires). Each factor is already parameterised by a mean $\mu_k$ and standard deviation $\sigma_k$, so the credible interval on $\hat\theta_s$ falls out as the Gaussian one centred at the fitted mean:

$$\mathrm{CI}(\theta_s) \;\approx\; \hat\theta_s \;\pm\; 1.96\, \sigma_{\theta, s}.$$

The catch is that mean-field ignores posterior correlations and is known to under-report the spread when those correlations are non-trivial {cite}`Blei2017JASA`.

## Non-parametric bootstrap

Resample rows or columns of $X$ with replacement, refit the model on the resampled data, and collect the replicated estimates. The recipe is model-agnostic: it does not rely on the likelihood form, only on the i.i.d. assumption on the resample axis.

```{margin}
**Note:** A bootstrap replicate approximates the sampling distribution of $\hat\theta$ under repeated draws of the data. The percentile CI then uses that distribution's quantiles as the interval. Validity rests on the resample axis being i.i.d.; if items share scenarios or subjects share architectures, the interval under-reports the dependence.
```

**Algorithm (item bootstrap).** For $b = 1, \dots, B$:

1. Draw $N$ indices $i_1, \dots, i_N$ i.i.d. uniform from $\{1, \dots, N\}$.
2. Refit on the column-subset $X[:, i_{1:N}]$ to obtain $\hat\theta^{(b)}$.

Resample **items** (columns) to answer "what if the benchmark had drawn a different set of routes?". Resample **subjects** (rows) to answer "what if the model pool had been different?". LMSYS Chatbot Arena uses an item bootstrap with $B = 100$ for its LLM leaderboard intervals {cite}`Chiang2024ICML`; $500$ or more is preferred for paper-grade intervals.

The cost is $B$ full refits, which with SVI at seconds per fit is within budget. The interval becomes noisy when $N$ is small, and items duplicated within a draw lose information; both push toward a larger $B$ for stability rather than richer inference.

## Parametric bootstrap

Resimulate responses from the fitted model, refit on the simulated data, and collect the replicated estimates. The fitted parameters $(\hat\theta, \hat\beta, \hat\alpha)$ play the role of the truth.

**Algorithm.** For $b = 1, \dots, B$:

1. Simulate $X^{(b)}_{s,n} \sim p(\cdot \mid \hat\theta_s, \hat\beta_n, \hat\alpha_n)$ for every $(s, n)$.
2. Refit the model on $X^{(b)}$ to obtain a new estimate $\hat\theta^{(b)}$.

The replicate set $\{\hat\theta^{(b)}\}_{b=1}^B$ yields per-subject percentile CIs:

$$\mathrm{CI}(\theta_s) = \big[Q_{0.025}(\hat\theta_s^{(1:B)}),\; Q_{0.975}(\hat\theta_s^{(1:B)})\big].$$

Useful when the data is too sparse for column resampling to be reliable, or when we trust the likelihood and want to propagate its noise model into the interval. The cost is the same $B$ refits as the non-parametric version, plus a simulator. The non-parametric version dominates when we do not want to bet on the likelihood being correctly specified, since the parametric bootstrap inherits any model misspecification as bias in its intervals.

## Seed ensembling

The first four recipes target *data-side* uncertainty (bootstraps) or *posterior* uncertainty given a single fit (variational $\sigma$, MCMC). Seed variance targets a different axis: the randomness introduced by the training procedure itself (initialisation, SGD/Adam trajectory, data shuffling). Running $N_\text{seed}$ fits and reading the empirical spread of $\hat\theta^{(s)}$ captures this directly.

**Algorithm.** For $s = 1, \dots, N_\text{seed}$:

1. Refit the model on the full $X$ with seed $s$.
2. Centre each seed's $\hat\theta$ and $\hat\beta$ by the same per-seed constant (with $\alpha$ fixed, the continuous shift is the only symmetry).
3. Per subject, report mean and spread over linked abilities.

```{margin}
**Multi-mode risk.** Mean-field SVI minimises reverse KL and is mode-seeking: different seeds can land in different posterior basins, and mean $\pm$ std across basins gives a number that does not correspond to any mode. Check Kendall's $W$ across seeds; flag $W \lesssim 0.8$.
```

Treat seed variance as a complementary diagnostic alongside one of the first four recipes. If the seed spread exceeds the posterior CI width, the optimiser is the dominant noise source and the posterior-only intervals understate the real uncertainty. If the seed spread is small, single-seed reporting is defensible. Seeds are not a draw from any distribution; report the result as "spread across seeds", not as a "95% CI" {cite}`Bouthillier2021MLSys,Picard2021arXiv`.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
