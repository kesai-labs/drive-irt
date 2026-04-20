# IRT: Uncertainty Quantification

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

Given a fitted IRT model, we want error bars on $\hat\theta$ and on the ranking. Six machines are on the menu. Pick one that matches your fitter. We close with the concrete recipe for navhard.

## Fisher information (MLE story)

For 2PL:

$$I_n(\theta \mid \alpha_n, \beta_n) \;=\; \alpha_n^2 \, P_n(\theta)\,(1 - P_n(\theta)), \qquad I(\theta) = \sum_n I_n(\theta), \qquad \mathrm{SE}(\hat\theta) \approx \frac{1}{\sqrt{I(\theta)}}.$$

If items cluster at $\beta \approx 0$ but you evaluate a very strong subject ($\theta \gg 0$), $I(\theta)$ is small. SE blows up, and rank differences at the top are not significant.

## Parametric bootstrap

```python
theta_hat, beta_hat, alpha_hat = fit_irt(X)     # fit once

for b in range(B):                              # B = 500 ... 2000
    X_b        = Bernoulli( sigmoid( alpha_hat * (theta_hat[:, None] - beta_hat) ) )
    theta_b[b] = fit_irt(X_b).theta

CI_theta = percentile( theta_b, [2.5, 97.5] )
```

Trusts the model. Cheap when `fit_irt` is fast.

## Non-parametric bootstrap over items (Arena recipe)

```python
for b in range(B):                              # prefer B >= 500; Chatbot Arena uses 100
    idx        = randint(0, N, size=N)          # resample items with replacement
    theta_b[b] = fit_irt( X[:, idx] ).theta

CI_theta = percentile( theta_b, [2.5, 97.5] )
```

Model-agnostic. Resample **items** for "what if the benchmark had different routes." Resample **subjects** for "what if the model pool were different." This is the recipe used by LMSYS Chatbot Arena for their LLM leaderboard confidence intervals {cite}`Chiang2024ICML`.

## Posterior credible intervals (NUTS)

Given posterior samples $\{(\theta^{(s)}, \beta^{(s)}, \alpha^{(s)})\}$ from a NUTS run:

- **Percentile CI**: `np.percentile(samples, [2.5, 97.5])`.
- **HDI**: narrowest interval holding 95% mass (`arviz.hdi`). Preferred when the posterior is skewed.

## Laplace approximation

Around a MAP point $\hat\phi$:

$$\Sigma \;\approx\; \big[-\nabla^2 \log p(\phi \mid X)\big]^{-1}\Big|_{\phi = \hat\phi}, \qquad \mathrm{CI}(\phi_k) \;=\; \hat\phi_k \pm 1.96\,\sqrt{\Sigma_{kk}}.$$

Good when the posterior is unimodal and near-Gaussian. Fails in the tails.

## Rank CIs

Given any replicates (bootstrap or posterior):

```python
thetas  = stack(replicates)                     # shape (B, n_models)
ranks   = argsort(-thetas, axis=1).argsort(axis=1) + 1
rank_CI = percentile(ranks, [2.5, 97.5], axis=0)
P_top_k = mean(ranks <= k, axis=0)              # prob model i is top-k
```

Arena's "statistically tied" means rank CIs overlap {cite}`Chiang2024ICML`.

## Recipe table

| Fitter | Parameter CI | Rank CI |
|---|---|---|
| MLE | Fisher / CRLB; parametric bootstrap | bootstrap over items, rank quantiles |
| MAP | Laplace ($H^{-1}$ at MAP) | parametric bootstrap, rank quantiles |
| Mean-field VI | percentile of variational samples (optimistic) | sample $\theta^{(b)} \sim q$, rank, quantile |
| NUTS | percentile or HDI of posterior | rank every draw, also $P(\mathrm{rank} \le k)$ |

**Default for a paper**: NUTS posterior, HDI on $\theta$, and rank-quantile bars. Fall back to non-parametric item bootstrap ($B \ge 500$) if NUTS is too slow.

## Applied to our benchmark (navhard)

Regime: $S \approx 20$ to $50$ planners, $N = 225$ navhard routes (around 900 after expansion to multiple variants per route), continuous EPDMS scores in $[0, 1]$.

1. **Ranking backbone**: $\beta^3$-IRT on native continuous scores.
2. **Sanity anchor**: 1PL on binarised scores, fitted with NUTS, not mean-field.
3. **Scale-quality gate**: compute Mokken $H$. If $H < 0.4$, flag unidimensionality.
4. **Intervals**: NUTS posterior HDIs on $\theta$, plus non-parametric bootstrap over items as a model-agnostic cross-check.
5. **Stability probe**: report seed spread alongside posterior intervals. If seed spread exceeds posterior width, the optimiser is the dominant noise source.

## Conclusions

- **Always report intervals.** Point-only rankings are not reproducible {cite}`Madaan2025arXiv`.
- **NUTS posterior, HDI, and rank-quantile bars** is the default. Both $\theta$ CIs and rank CIs come from the same posterior draws.
- **Non-parametric item bootstrap** {cite}`Chiang2024ICML` is the model-agnostic fallback. Use it when NUTS is too slow, or as a cross-check against the posterior HDI.
- **Mean-field variational intervals are optimistic** {cite}`Blei2017JASA,Natesan2016FP`. If mean-field is the only fitter available, still wrap it with a bootstrap for honest CIs.
- **Seed spread vs posterior width** tells you whether the bottleneck is inference or data. Always worth reporting alongside the interval itself.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
