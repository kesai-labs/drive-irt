# IRT: Uncertainty Quantification

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

A fitted IRT model returns point estimates $\hat\theta, \hat\beta, \hat\alpha$. A rank-order comparison of systems needs more: an error bar on each $\hat\theta_s$, and a confidence interval on each rank. This chapter lists the six machines on the menu, explains the numbers they need, and closes with the concrete recipe for navhard.

The six machines:

- **Fisher information**: closed-form SE from the curvature of the log-likelihood. MLE only.
- **Laplace approximation**: Gaussian fit at the MAP. Quick, unimodal only.
- **Parametric bootstrap**: resimulate responses from the fitted model, refit.
- **Non-parametric bootstrap**: resample items (or subjects) with replacement, refit.
- **Posterior HDI**: quantile of NUTS draws.
- **Variational per-factor $\sigma$**: read off the mean-field guide. Fast and optimistic.

Rank CIs are a single post-processing step on top of any of the above, provided you have a set of replicates (bootstrap resamples or posterior draws).

## Fisher information (MLE story)

For 2PL, the per-item Fisher information at ability $\theta$ is

$$I_n(\theta \mid \alpha_n, \beta_n) \;=\; \alpha_n^2 \, P_n(\theta)\,(1 - P_n(\theta)), \qquad I(\theta) = \sum_n I_n(\theta), \qquad \mathrm{SE}(\hat\theta) \approx \frac{1}{\sqrt{I(\theta)}}.$$

$P_n(\theta)$ is maximised at $\theta = \beta_n$, so each item contributes most information when the subject's ability is near the item's difficulty. If items cluster at $\beta \approx 0$ but you evaluate a very strong subject ($\theta \gg 0$), the information drops and rank differences at the top become insignificant.

## Parametric bootstrap

Resimulate responses from the fitted model, refit, collect replicates.

```python
theta_hat, beta_hat, alpha_hat = fit_irt(X)       # shapes: (S,), (N,), (N,)

B = 500                                           # resamples; 500-2000 typical
theta_b = np.empty((B, S))

P = sigmoid(alpha_hat * (theta_hat[:, None] - beta_hat))   # (S, N) pass-probs under fitted model

for b in range(B):
    X_b        = np.random.binomial(1, P)                  # simulate X from the fitted model
    theta_b[b] = fit_irt(X_b).theta                        # refit on simulated responses

theta_CI = np.percentile(theta_b, [2.5, 97.5], axis=0)     # (2, S)
```

- **$B$**: number of bootstrap resamples. Monte Carlo noise in the CI shrinks like $1/\sqrt{B}$. 500 is a working minimum, 2000 is paper-ready.
- **Trust assumption**: the fitted model is the data-generating process. Underestimates uncertainty if the model is misspecified.
- **Cost**: $B \times$ the cost of one fit. Fine when `fit_irt` is SVI (seconds); prohibitive with NUTS.

## Non-parametric bootstrap over items

Resample items with replacement, refit. Model-agnostic: does not trust the likelihood form.

```python
B = 500                                           # Arena uses 100 (cheap, noisier)
theta_b = np.empty((B, S))

for b in range(B):
    idx        = np.random.randint(0, N, size=N)  # N indices drawn with replacement
    theta_b[b] = fit_irt(X[:, idx]).theta         # refit on the resampled items

theta_CI = np.percentile(theta_b, [2.5, 97.5], axis=0)
```

Resample **items** to answer "what if the benchmark had drawn a different set of routes?". Resample **subjects** (rows) to answer "what if the model pool had been different?". LMSYS Chatbot Arena uses item-bootstrap with $B = 100$ for its LLM leaderboard intervals {cite}`Chiang2024ICML`.

## Posterior credible intervals (NUTS)

Given $T$ NUTS draws $\{(\theta^{(t)}, \beta^{(t)}, \alpha^{(t)})\}_{t=1}^T$:

```python
draws = nuts.run(X, num_warmup=1000, num_samples=1000)    # T = 1000 typical
theta = draws["theta"]                                    # (T, S)

percentile_CI = np.percentile(theta, [2.5, 97.5], axis=0) # symmetric about the median
hdi           = arviz.hdi(theta, hdi_prob=0.95)           # shortest interval with 95% mass
```

- **Percentile CI**: symmetric on the probability scale. Fine when the posterior is near-symmetric.
- **HDI** (highest-density interval): the shortest interval containing 95% of mass. Preferred when the posterior is skewed (e.g. for $\alpha_n$ under LogNormal).

## Laplace approximation

Approximate the posterior by a Gaussian centred at the MAP $\hat\phi$ with covariance equal to the inverse observed information:

$$\Sigma \;\approx\; \big[-\nabla^2 \log p(\phi \mid X)\big]^{-1}\bigg|_{\phi = \hat\phi}, \qquad \mathrm{CI}(\phi_k) \;=\; \hat\phi_k \pm 1.96\,\sqrt{\Sigma_{kk}}.$$

Cheap (one Hessian at the mode) and correct when the posterior is unimodal and near-Gaussian. Misses skew, multimodality, and tail behaviour. Not a fit for $\beta^3$-IRT because of the sign-flip mirror mode.

## Variational per-factor $\sigma$

Mean-field SVI fits a guide $q_\phi = \prod_k \mathcal{N}(\mu_k, \sigma_k)$ (or LogNormal / logit-Normal factors). The $\sigma_k$ is available for free:

```python
ability_std = pyro.param("scale_ability").detach().cpu().numpy()   # (S,)
diff_std    = pyro.param("scale_diff").detach().cpu().numpy()      # (N,)

theta_CI = theta_hat[:, None] + 1.96 * ability_std[:, None] * np.array([-1, 1])
```

Cheap, in-band with the fit. But mean-field ignores posterior correlations and routinely under-reports spread by a factor of two on 2PL {cite}`Natesan2016FP`. Use as a first-pass signal, wrap with a bootstrap or NUTS cross-check for any figure that appears in a paper.

## Rank CIs

Given any stack of replicates (bootstrap resamples or posterior draws), rank CIs are a single `argsort`:

```python
thetas  = np.stack(replicates)                        # (B, S); B = bootstrap or posterior count
ranks   = (-thetas).argsort(axis=1).argsort(axis=1) + 1   # (B, S); 1 = best
rank_CI = np.percentile(ranks, [2.5, 97.5], axis=0)       # (2, S)
P_top_k = (ranks <= k).mean(axis=0)                       # (S,) = P(subject in top k)
```

The double `argsort` is the standard trick: the first gives the index permutation that sorts $-\theta$ ascending (so best first); the second inverts that permutation to produce the rank of each subject. Chatbot Arena's "statistically tied" flag is "rank CIs overlap" {cite}`Chiang2024ICML`.

## Recipe table

Which CI machine matches which fitter:

| Fitter         | Parameter CI                                           | Rank CI                                          |
| -------------- | ------------------------------------------------------ | ------------------------------------------------ |
| MLE            | Fisher / CRLB; parametric bootstrap                    | item-bootstrap $\to$ rank quantiles              |
| MAP            | Laplace ($\Sigma = H^{-1}$ at MAP)                     | parametric bootstrap $\to$ rank quantiles        |
| Mean-field SVI | guide $\sigma_k$ (optimistic); wrap with bootstrap     | sample $\theta^{(b)} \sim q_\phi$, rank, quantile |
| NUTS           | percentile or HDI of posterior                         | rank every draw; gives $P(\mathrm{rank} \le k)$  |

Default for a paper: NUTS posterior, HDI on $\theta$, rank-quantile bars. Fall back to non-parametric item bootstrap ($B \ge 500$) if NUTS is too slow.

## Applied to our benchmark (navhard)

Regime: $S \approx 20$ to $50$ planners, $N = 225$ navhard routes (around 900 after expansion to multiple variants per route), continuous EPDMS scores in $[0, 1]$.

1. **Ranking backbone**: $\beta^3$-IRT on native continuous scores.
2. **Sanity anchor**: 1PL on binarised scores, fitted with NUTS (not mean-field).
3. **Scale-quality gate**: compute Mokken $H$. If $H < 0.4$, flag unidimensionality.
4. **Intervals**: NUTS posterior HDIs on $\theta$, plus non-parametric bootstrap over items as a model-agnostic cross-check.
5. **Stability probe**: report seed spread alongside posterior intervals. If seed spread exceeds posterior width, the optimiser is the dominant noise source, not the data.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
