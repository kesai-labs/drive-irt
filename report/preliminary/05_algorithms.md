# IRT: Fitting Algorithms

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

Given an IRT model (likelihood and priors), we want the posterior $p(\theta, \beta, \alpha \mid X)$. It is intractable (non-conjugate, high-dimensional), so we either approximate it or sample from it.

- **Mean-field SVI**: fast, biased.
- **NUTS**: slow, honest.
- **Hierarchy-SVI**: a dedicated schedule that dodges $\beta^3$-IRT's sign-flip non-identifiability.
- **Non-parametric IRT**: no fitting needed.

## Mean-field VI (SVI)

**Idea.** The true posterior is intractable. Replace it with a simple factorised $q$, then train $q$ to maximise the **ELBO**:

$$\mathrm{ELBO}(q) \;=\; \underbrace{\mathbb{E}_q\big[\log p(X \mid \theta, \beta, \alpha)\big]}_{\text{reconstruction: explain the data}} \;-\; \underbrace{\mathrm{KL}\!\big(q(\theta, \beta, \alpha)\;\|\;p(\theta, \beta, \alpha)\big)}_{\text{regularisation: stay near the prior}}.$$

Maximising $\mathrm{ELBO}$ is equivalent to minimising $\mathrm{KL}(q \,\|\, p(\cdot \mid X))$.

**Mean-field** assumes every latent is independent:

$$q(\theta, \beta, \alpha) \;=\; \prod_s q(\theta_s) \cdot \prod_n q(\beta_n) \cdot \prod_n q(\alpha_n).$$

**Solver**:

```python
initialise all (mu_k, sigma_k) to small values

for epoch in range(T):                          # py-irt default: T = 2000
    # 1. sample latents via reparameterisation
    #       theta_s = mu_theta_s + sigma_theta_s * eps,   eps ~ N(0, 1)
    #       (same for beta, alpha)
    # 2. forward: compute ELBO
    loss = -ELBO(model, guide, X)
    # 3. backprop gives gradients w.r.t. every (mu_k, sigma_k)
    loss.backward()
    # 4. Adam step (py-irt: lr=0.1, lr_decay=0.9999)
    adam.step()

return theta_hat = mu_theta,  beta_hat = mu_beta,  alpha_hat = exp(mu_alpha)
```

Gradient descent with a KL regulariser. Runtime: seconds on $10^4 \times 10^2$. You get point estimates. The per-factor $\sigma_k$ is available but optimistic.

:::{important}
**Three failure modes of mean-field VI** {cite}`Blei2017JASA`:

- **Mode-seeking**: $q$ collapses onto one mode.
- **Variance underestimation**: credible intervals are overconfident.
- **No posterior correlations**: mean-field forces $\mathrm{Cov}_q(\theta_s, \beta_n) = 0$, but in IRT raising $\theta_s$ is equivalent to lowering $\beta_n$. The true posterior has a ridge; mean-field loses it.

Evidence on IRT: Natesan et al. 2016 {cite}`Natesan2016FP` reports VB ability-SE = 1.02 vs MCMC = 0.47 on 2PL.
:::

## NUTS

**Idea.** Instead of approximating the posterior with a simple $q$, draw samples from it. Given enough samples, any summary (mean, quantile, rank) is just an empirical average. No closed form required.

**Mental model.** Hamiltonian Monte Carlo (HMC) treats the negative log-posterior as a potential energy landscape. The sampler is a particle that gets kicked by random momentum and rolls through the landscape. Each stopping point is a posterior sample. Long trajectories mix well but waste compute; short ones get stuck. **NUTS** {cite}`Hoffman2014JMLR` removes the tuning knob. It keeps extending the trajectory until it curves back on itself (a U-turn), then stops.

```python
# Warmup:   auto-tune step-size eps and mass matrix M   (e.g. 1000 steps)
# Sampling: eps, M frozen; produce S draws              (e.g. 1000 draws)
# Each draw is one (theta, beta, alpha) sample from p(. | X).
```

Posterior mean gives a point estimate. Posterior quantile or HDI gives a credible interval. Ranks are computed per-draw, so rank uncertainty comes for free.

**Sanity checks**: $\hat R < 1.01$ (chains agree), ESS of a few hundred per latent (samples are not autocorrelated to death), zero divergences (no pathological geometry).

**Use over VI when**: $S$ is small, you need correct intervals, or identifiability is suspect (e.g. $\beta^3$'s sign-flip).

**Where to find it**: NumPyro or PyMC. `py-irt` has `fit_MCMC` but it is not exposed in its CLI.

## Hierarchy-SVI (the $\beta^3$-IRT special)

:::{warning}
The name is misleading. "Hierarchical SVI" here is an **optimisation schedule**, not a hierarchical *prior* (which would learn hyperparameters like $\mu_\theta, \sigma_\theta$ from data). Same flat priors as everyone else. Only the ELBO update order changes.
:::

$\beta^3$-IRT has a non-identifiability: flipping the sign of $\alpha_n$ and reflecting the $\theta$/$\beta$ relationship gives the same likelihood. Joint SVI can drift into the mirror mode. The fix {cite}`Chen2019AISTATS` is to alternate between updating the local latents $(\theta, \beta)$ and the global $\alpha$. A block-coordinate-ascent trick, borrowed from the global/local split in amortised VI.

```python
for epoch in range(T):
    # (a) local phase: hold alpha fixed, update theta, beta
    freeze(alpha_params)
    for _ in range(local_iter):                 # repo hardcodes 10
        svi.step(data)                          # local ELBO

    # (b) global phase: hold theta, beta fixed, update alpha once
    freeze(theta_params, beta_params); unfreeze(alpha_params)
    svi.step(data)                              # global ELBO
```

The freeze and unfreeze is implemented by toggling `requires_grad` on the variational parameters each phase.

## Non-parametric IRT

No fitting. Rank subjects by the sum score $X_+^{(s)} = \sum_n X_{s,n}$. Compute the Mokken $H$ coefficient {cite}`Mokken1971Book,Sijtsma2002Book`. If $H_i < 0.3$ for any item, drop it or abandon unidimensionality.

## Conclusions

- **Mean-field VI** is fast but biased {cite}`Blei2017JASA,Natesan2016FP`. Underestimates variance, loses the $\theta$-$\beta$ correlation ridge. Never the only fitter reported.
- **NUTS** {cite}`Hoffman2014JMLR` is the honest ground truth at our scale: minutes of compute, correct intervals, identifiability diagnostics ($\hat R$, ESS, divergences) for free.
- **Hierarchy-SVI** {cite}`Chen2019AISTATS` is the specific fix for $\beta^3$'s sign-flip non-identifiability. Not a general-purpose scheme. Use it only with the $\beta^3$ likelihood.
- **Non-parametric IRT** skips fitting entirely. The sum-score ranking plus Mokken $H$ is both the estimator and the diagnostic.
- Choice of fitter determines which uncertainty recipe applies. NUTS unlocks posterior HDIs and per-draw rank CIs. Mean-field forces you onto bootstrap.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
