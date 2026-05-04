# Parameter Uncertainty Quantification

```{include} ../_includes/abstracts/06_parameter_uncertainty_quantification.md
:parser: myst_parser.sphinx_
```

## Overview

A fitted IRT model returns point estimates $\hat\theta, \hat\beta, \hat\alpha$. A rank-order comparison of systems needs two things on top: **parameter uncertainty** (an error bar on each $\hat\theta_s$) and **ranking uncertainty** (a confidence interval on each rank). This page covers the first.

Five recipes. The first four treat the training pipeline as deterministic and target *data-side* or *posterior* uncertainty given a single fit; the fifth (seed variance) is orthogonal and targets *training-side* uncertainty. Rows below are ordered by their payoff-per-effort relative to our current setup (SVI fit via `py-irt`): the top row is the recommended next step, the second row is what we already have, and rows further down require progressively larger detours from the current workflow.

| Recipe                          | Fitter | What it uses                                         | Cost                | Trust assumption               | Adoption cost from our SVI baseline                                    |
| ------------------------------- | ------ | ---------------------------------------------------- | ------------------- | ------------------------------ | ---------------------------------------------------------------------- |
| Non-parametric bootstrap        | Any    | Resample items or subjects                           | $B \times$ one fit  | Rows / columns are i.i.d.      | Wrap the existing SVI fit in a column-resample loop (minor)            |
| Variational per-factor $\sigma$ | SVI    | Guide parameters                                     | Free, from the fit  | Factors are independent        | None: current baseline, but known to under-report spread               |
| Parametric bootstrap            | Any    | Simulate from fitted model                           | $B \times$ one fit  | Model is the truth             | Same loop as non-parametric plus a Beta simulator (minor)              |
| Posterior percentile / HDI      | MCMC   | MCMC draws                                           | One long MCMC run   | Exact in the sample limit      | Swap fitter from SVI to MCMC (major); gold standard for paper figures  |
| Seed variance                   | Any    | Refits over many seeds, aggregated after linking     | $N_\text{seed}$ fits | Seeds proxy training-side noise | None: seed multirun already runs; adds a cross-seed linking step       |

The first row is the single biggest-bang-for-buck change: keep the existing SVI fitter, wrap it in a resample loop, get model-agnostic intervals that do not trust the likelihood form. The mean-field $\sigma$ we already report is cheap but optimistic (under-reports spread by roughly a factor of two in published IRT benchmarks {cite}`Natesan2016FP`), so it is a first-pass signal rather than a paper-grade interval. MCMC is the gold standard but costs a fitter swap. Seed variance is orthogonal to the first four and captures a different source of noise (training path, not data sampling).

## Non-parametric bootstrap

Resample rows or columns of $X$ with replacement, refit, collect replicates. Model-agnostic: does not trust the likelihood form. This is the recommended next step on top of the current SVI fit.

**Algorithm (item bootstrap).** For $b = 1, \dots, B$:

1. Draw $N$ indices $i_1, \dots, i_N$ i.i.d. uniform from $\{1, \dots, N\}$.
2. Refit on the column-subset $X[:, i_{1:N}]$ to obtain $\hat\theta^{(b)}$.

Resample **items** (columns) to answer "what if the benchmark had drawn a different set of routes?". Resample **subjects** (rows) to answer "what if the model pool had been different?". LMSYS Chatbot Arena uses item-bootstrap with $B = 100$ for its LLM leaderboard intervals {cite}`Chiang2024ICML`.

| Piece         | Non-parametric bootstrap                                     |
| ------------- | ------------------------------------------------------------ |
| Requires      | Any fitter; no likelihood assumption                         |
| Produces      | Replicate set; CI by percentile                              |
| Resample unit | Items (benchmark variability) or subjects (pool variability) |
| Typical $B$   | Arena uses $B = 100$; 500+ preferred for papers              |
| Cost          | $B$ full refits                                              |
| Limitations   | Noisy for small $N$; loses items duplicated in a draw        |

## Variational per-factor $\sigma$

Mean-field SVI fits a guide $q_\phi = \prod_k \mathcal{N}(\mu_k, \sigma_k)$ (or LogNormal / logit-Normal factors). The per-factor spread $\sigma_k$ is already a free parameter of the fit, so a Gaussian CI is a one-liner:

$$\mathrm{CI}(\theta_s) \;\approx\; \hat\theta_s \;\pm\; 1.96\, \sigma_{\theta, s}.$$

Cheap and in-band with the fit. This is what we currently report. But mean-field ignores posterior correlations and routinely under-reports spread by roughly a factor of two in published IRT benchmarks {cite}`Natesan2016FP`. Use as a first-pass signal, cross-check with a bootstrap or MCMC for any figure that appears in a paper.

| Piece       | Variational $\sigma$                                                     |
| ----------- | ------------------------------------------------------------------------ |
| Requires    | An SVI fit with a mean-field Normal / logit-Normal guide                 |
| Produces    | Per-factor SE (no correlations captured)                                 |
| Cost        | Zero beyond the fit itself                                               |
| Limitations | Systematically under-reports spread; misses correlations between latents |

## Parametric bootstrap

Resimulate responses from the fitted model, refit, collect replicates. The fitted parameters $(\hat\theta, \hat\beta, \hat\alpha)$ play the role of truth.

**Algorithm.** For $b = 1, \dots, B$:

1. Simulate $X^{(b)}_{s,n} \sim p(\cdot \mid \hat\theta_s, \hat\beta_n, \hat\alpha_n)$ for every $(s, n)$.
2. Refit the model on $X^{(b)}$ to obtain a new estimate $\hat\theta^{(b)}$.

The replicate set $\{\hat\theta^{(b)}\}_{b=1}^B$ yields per-subject percentile CIs:

$$\mathrm{CI}(\theta_s) = \big[Q_{0.025}(\hat\theta_s^{(1:B)}),\; Q_{0.975}(\hat\theta_s^{(1:B)})\big].$$

| Piece             | Parametric bootstrap                                                  |
| ----------------- | --------------------------------------------------------------------- |
| Requires          | A fitted model plus a simulator                                       |
| Produces          | Replicate set; CI by percentile; rank distribution by post-processing |
| Typical $B$       | 500 working minimum, 2000 paper-ready                                 |
| Monte Carlo error | Shrinks as $1/\sqrt{B}$                                               |
| Cost              | $B$ full refits                                                       |
| Limitations       | Underestimates uncertainty if the model is misspecified               |

Well-suited to SVI (seconds per fit), prohibitive with MCMC. Dominated by the non-parametric version when we do not want to bet on the likelihood being correctly specified.

## Posterior credible intervals (MCMC)

Given $T$ MCMC draws $\{\theta^{(t)}\}_{t=1}^T$ (typical: $1000$ warmup, $T = 1000$ kept), every subject's posterior is already available as a sample cloud. Two readouts:

$$\mathrm{Percentile\ CI}_s = \big[Q_{0.025}\big(\theta_s^{(1:T)}\big),\; Q_{0.975}\big(\theta_s^{(1:T)}\big)\big], \qquad \mathrm{HDI}_s = \text{shortest interval containing 95\% of } \theta_s^{(1:T)}.$$

| Piece      | Percentile CI                               | HDI                                                  |
| ---------- | ------------------------------------------- | ---------------------------------------------------- |
| Shape      | 2.5% in each tail, symmetric in probability | Shortest interval with 95% mass                      |
| Best for   | Near-symmetric posteriors                   | Skewed posteriors (e.g. $\alpha_n$ under LogNormal)  |
| Invariance | Invariant to monotone reparameterisation    | Depends on parameterisation                          |
| Routine    | `numpy.percentile`                          | `arviz.hdi`                                          |

Report HDI when the posterior is asymmetric; report percentile when reparameterisation-invariance matters. Requires moving off `py-irt`'s default SVI path onto an MCMC fitter (e.g. NumPyro), so the adoption cost is larger than the two bootstraps, but the resulting intervals are the gold standard for a paper figure.

## Seed ensembling

The four recipes above target *data-side* uncertainty (bootstraps) or *posterior* uncertainty given a single fit (variational $\sigma$, MCMC). Seed variance targets a different axis: randomness introduced by the training procedure itself (initialisation, SGD/Adam trajectory, data shuffling). Running $N_\text{seed}$ fits and reading the empirical spread of $\hat\theta^{(s)}$ captures this directly.

**Algorithm.** For $s = 1, \dots, N_\text{seed}$:

1. Refit the model on the full $X$ with seed $s$.
2. Centre each seed's $\hat\theta$ and $\hat\beta$ by the same per-seed constant (with $\alpha$ fixed, the continuous shift is the only symmetry).
3. Per subject, report mean and spread over linked abilities.

| Piece         | Seed variance                                                                                  |
| ------------- | ---------------------------------------------------------------------------------------------- |
| Requires      | Multiple independent refits (seed multirun); a linking rule to align scales across seeds       |
| Produces      | Per-subject cross-seed mean and empirical spread (variance, percentile CI, or bootstrap CI)    |
| Typical $N$   | 20 to 30 seeds for stable mean; 5 for sanity check                                             |
| Cost          | $N_\text{seed}$ full refits                                                                    |
| Limitations   | Seeds are not a random sample from any population; misses data-side and hyperparameter variance |

**Multi-mode risk.** Mean-field SVI minimises reverse KL and is mode-seeking: different seeds can land in different posterior basins, and mean $\pm$ std across basins gives a number that does not correspond to any mode. Check Kendall's $W$ across seeds; flag $W \lesssim 0.8$.

**Practical use.** Treat seed variance as a complementary diagnostic alongside one of the first four recipes. If seed spread exceeds the posterior CI width, the optimiser is the dominant noise source and posterior-only intervals understate real uncertainty. If seed spread is small, single-seed reporting is defensible. Seeds are not a draw from any distribution; report as "spread across seeds", not "95% CI" {cite}`Bouthillier2021MLSys,Picard2021arXiv`.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
