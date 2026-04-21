# IRT: Uncertainty Quantification

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Overview

A fitted IRT model returns point estimates $\hat\theta, \hat\beta, \hat\alpha$. A rank-order comparison of systems needs two things on top: an error bar on each $\hat\theta_s$, and a confidence interval on each rank. The pipeline is two stages.

**Stage 1: error bars on the ability $\hat\theta_s$.** Six recipes on the menu. Rows below are ordered by their payoff-per-effort relative to our current setup (SVI fit via `py-irt`): the top row is the recommended next step, the second row is what we already have, and rows further down require progressively larger detours from the current workflow.

| Recipe                          | Fitter | What it uses                | Cost                | Trust assumption               | Adoption cost from our SVI baseline                                    |
| ------------------------------- | ------ | --------------------------- | ------------------- | ------------------------------ | ---------------------------------------------------------------------- |
| Non-parametric bootstrap        | Any    | Resample items or subjects  | $B \times$ one fit  | Rows / columns are i.i.d.      | Wrap the existing SVI fit in a column-resample loop (minor)            |
| Variational per-factor $\sigma$ | SVI    | Guide parameters            | Free, from the fit  | Factors are independent        | None: current baseline, but known to under-report spread               |
| Parametric bootstrap            | Any    | Simulate from fitted model  | $B \times$ one fit  | Model is the truth             | Same loop as non-parametric plus a Beta simulator (minor)              |
| Posterior percentile / HDI      | NUTS   | MCMC draws                  | One long MCMC run   | Exact in the sample limit      | Swap fitter from SVI to NUTS (major); gold standard for paper figures  |
| Fisher information              | MLE    | Curvature of log-likelihood | Closed form         | Asymptotic normality           | Swap fitter to MLE; 2PL formula, does not apply to $\beta^3$-IRT as-is |
| Laplace approximation           | MAP    | Hessian at the mode         | One Hessian solve   | Posterior is unimodal Gaussian | Swap fitter to MAP; broken for $\beta^3$-IRT (sign-flip mirror mode)   |

The top row is the single biggest-bang-for-buck change: keep the existing SVI fitter, wrap it in a resample loop, get model-agnostic intervals that do not trust the likelihood form. The mean-field $\sigma$ we already report is cheap but optimistic (under-reports spread by a factor of two on 2PL {cite}`Natesan2016FP`), so it is a first-pass signal rather than a paper-grade interval. NUTS is the gold standard but costs a fitter swap; Fisher and Laplace are not good fits for the $\beta^3$-IRT backbone.

**Stage 2: confidence intervals on the rank.** The recipes in Stage 1 split into two groups by the shape of their output.

| Output of Stage 1                                                    | Path to rank CI                                                                                |
| -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| A set of $B$ replicates $\{\theta^{(b)}\}$ (bootstraps, NUTS)        | Rank within each replicate, read quantiles across $B$; also gives $P(\mathrm{rank} \le k)$     |
| A Gaussian SE on each $\hat\theta_s$ (variational $\sigma$, Fisher, Laplace) | Draw synthetic $\theta^{(b)} \sim \mathcal{N}(\hat\theta, \hat\Sigma)$, then proceed as above |

Either way, the rank-CI computation itself is a single sort-and-quantile post-processing step (see [Rank CIs](#rank-cis)).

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

Cheap and in-band with the fit. This is what we currently report. But mean-field ignores posterior correlations and routinely under-reports spread by a factor of two on 2PL {cite}`Natesan2016FP`. Use as a first-pass signal, cross-check with a bootstrap or NUTS for any figure that appears in a paper.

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

Well-suited to SVI (seconds per fit), prohibitive with NUTS. Dominated by the non-parametric version when we do not want to bet on the likelihood being correctly specified.

## Posterior credible intervals (NUTS)

Given $T$ NUTS draws $\{\theta^{(t)}\}_{t=1}^T$ (typical: $1000$ warmup, $T = 1000$ kept), every subject's posterior is already available as a sample cloud. Two readouts:

$$\mathrm{Percentile\ CI}_s = \big[Q_{0.025}\big(\theta_s^{(1:T)}\big),\; Q_{0.975}\big(\theta_s^{(1:T)}\big)\big], \qquad \mathrm{HDI}_s = \text{shortest interval containing 95\% of } \theta_s^{(1:T)}.$$

| Piece      | Percentile CI                               | HDI                                                  |
| ---------- | ------------------------------------------- | ---------------------------------------------------- |
| Shape      | 2.5% in each tail, symmetric in probability | Shortest interval with 95% mass                      |
| Best for   | Near-symmetric posteriors                   | Skewed posteriors (e.g. $\alpha_n$ under LogNormal)  |
| Invariance | Invariant to monotone reparameterisation    | Depends on parameterisation                          |
| Routine    | `numpy.percentile`                          | `arviz.hdi`                                          |

Report HDI when the posterior is asymmetric; report percentile when reparameterisation-invariance matters. Requires moving off `py-irt`'s default SVI path onto a NUTS fitter (e.g. NumPyro), so the adoption cost is larger than the two bootstraps, but the resulting intervals are the gold standard for a paper figure.

## Fisher information (MLE)

For 2PL, the per-item Fisher information at ability $\theta$ is

$$I_n(\theta \mid \alpha_n, \beta_n) \;=\; \alpha_n^2 \, P_n(\theta)\,(1 - P_n(\theta)), \qquad I(\theta) = \sum_n I_n(\theta), \qquad \mathrm{SE}(\hat\theta) \approx \frac{1}{\sqrt{I(\theta)}}.$$

$P_n(\theta)$ is maximised at $\theta = \beta_n$, so each item contributes most information when the subject's ability is near the item's difficulty. If items cluster at $\beta \approx 0$ but you evaluate a very strong subject ($\theta \gg 0$), the information drops and rank differences at the top become insignificant.

| Piece       | Fisher                                                                       |
| ----------- | ---------------------------------------------------------------------------- |
| Requires    | MLE point estimates $\hat\alpha, \hat\beta$                                  |
| Produces    | Per-subject SE on $\hat\theta_s$                                             |
| Cost        | Closed form; one sum over $N$ items                                          |
| Limitations | Asymptotic only; breaks when the prior dominates or information is non-local |

## Laplace approximation (MAP)

Approximate the posterior by a Gaussian centred at the MAP $\hat\phi$ with covariance equal to the inverse observed information:

$$\Sigma \;\approx\; \big[-\nabla^2 \log p(\phi \mid X)\big]^{-1}\bigg|_{\phi = \hat\phi}, \qquad \mathrm{CI}(\phi_k) \;=\; \hat\phi_k \pm 1.96\,\sqrt{\Sigma_{kk}}.$$

Cheap (one Hessian at the mode) and correct when the posterior is unimodal and near-Gaussian. Misses skew, multimodality, and tail behaviour. Not a fit for $\beta^3$-IRT because of the sign-flip mirror mode on $\alpha$.

| Piece       | Laplace                                                                |
| ----------- | ---------------------------------------------------------------------- |
| Requires    | MAP estimate $\hat\phi$ and one Hessian evaluation                     |
| Produces    | Joint Gaussian covariance over all latents                             |
| Cost        | One Hessian factorisation                                              |
| Limitations | Misses skew, multimodality, heavy tails, sign-flip non-identifiability |

## Rank CIs

Given any stack of replicates $\{\theta^{(b)}\}_{b=1}^B$ (bootstrap resamples or posterior draws), rank CIs are one sort and one quantile:

**Algorithm.** For $b = 1, \dots, B$:

1. Rank subjects within replicate $b$: $r^{(b)}_s = \mathrm{rank}(-\theta^{(b)}_s)$, with $1$ = best.
2. Per-subject rank CI: $\big[Q_{0.025}\big(r_s^{(1:B)}\big),\; Q_{0.975}\big(r_s^{(1:B)}\big)\big]$.
3. Top-$k$ probability: $P(s \in \text{top } k) = \tfrac{1}{B} \sum_b \mathbb{1}[r^{(b)}_s \le k]$.

Chatbot Arena flags pairs as "statistically tied" when their rank CIs overlap {cite}`Chiang2024ICML`.

:::{admonition} Implementation note: the double argsort
:class: note, dropdown

The standard one-liner `ranks = (-theta).argsort(axis=1).argsort(axis=1) + 1` does the rank step: the first `argsort` gives the index permutation that sorts $-\theta$ ascending (best first); the second inverts that permutation to yield each subject's rank.
:::

## Recipe table

Which CI machine matches which fitter, ordered by distance from our current SVI setup:

| Fitter         | Parameter CI                                       | Rank CI                                           |
| -------------- | -------------------------------------------------- | ------------------------------------------------- |
| Mean-field SVI | Guide $\sigma_k$ (optimistic); wrap with bootstrap | Sample $\theta^{(b)} \sim q_\phi$, rank, quantile |
| NUTS           | Percentile or HDI of posterior                     | Rank every draw; gives $P(\mathrm{rank} \le k)$   |
| MLE            | Fisher / CRLB; parametric bootstrap                | Item-bootstrap $\to$ rank quantiles               |
| MAP            | Laplace ($\Sigma = H^{-1}$ at MAP)                 | Parametric bootstrap $\to$ rank quantiles         |

Pragmatic recommendation: keep the SVI fitter, add a non-parametric item bootstrap ($B \ge 500$) for the headline rank CIs, and retain the guide $\sigma_k$ as a cheap sanity overlay. Move to NUTS + HDI only for the final paper figure if the bootstrap intervals hint at posterior skew.

## Applied to our benchmark (navhard)

Regime: $S \approx 20$ to $50$ planners, $N = 225$ navhard routes (around 900 after expansion to multiple variants per route), continuous EPDMS scores in $[0, 1]$.

1. **Ranking backbone**: $\beta^3$-IRT on native continuous scores.
2. **Sanity anchor**: 1PL on binarised scores, fitted with NUTS (not mean-field).
3. **Scale-quality gate**: compute Mokken $H$. If $H < 0.4$, flag unidimensionality.
4. **Intervals**: non-parametric bootstrap over items as the primary CI, variational $\sigma$ as a cheap overlay, NUTS HDIs only for the final headline figure.
5. **Stability probe**: report seed spread alongside posterior intervals. If seed spread exceeds posterior width, the optimiser is the dominant noise source, not the data.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
