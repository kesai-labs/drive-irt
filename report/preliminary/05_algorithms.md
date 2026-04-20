# IRT: Fitting Algorithms

Goal: given an IRT model (likelihood + priors), compute the posterior $p(\theta, \beta, \alpha \mid X)$. It is intractable — non-conjugate, high-dimensional — so we approximate it (**mean-field SVI**, fast and biased) or sample from it (**NUTS**, slow and honest). $\beta^3$-IRT additionally needs a dedicated **hierarchy-SVI** schedule to dodge its sign-flip non-identifiability. Non-parametric IRT needs no fitting.

## 5.1 Mean-field VI (SVI) — fast, biased

**Idea.** The true posterior $p(\theta, \beta, \alpha \mid X)$ is intractable. Replace with a simple factorised $q$; train $q$ to maximise the **ELBO**.

$$\mathrm{ELBO}(q) \;=\; \underbrace{\mathbb{E}_q\big[\log p(X \mid \theta, \beta, \alpha)\big]}_{\text{reconstruction: explain the data}} \;-\; \underbrace{\mathrm{KL}\!\big(q(\theta, \beta, \alpha)\;\|\;p(\theta, \beta, \alpha)\big)}_{\text{regularisation: stay near the prior}}.$$

Maximising $\mathrm{ELBO}$ = minimising $\mathrm{KL}(q \,\|\, p(\cdot \mid X))$.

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

**TL;DR: gradient descent + KL regulariser.** Runtime: seconds on $10^4 \times 10^2$. You get point estimates; the per-factor $\sigma_k$ is available but optimistic.

:::{important}
**Three failure modes of mean-field VI** {cite}`Blei2017JASA`:
- **Mode-seeking**: $q$ collapses onto one mode.
- **Variance underestimation**: credible intervals are overconfident.
- **No posterior correlations**: mean-field forces $\mathrm{Cov}_q(\theta_s, \beta_n) = 0$, but in IRT raising $\theta_s$ is *equivalent* to lowering $\beta_n$ — the true posterior has a ridge. Mean-field loses it.

Evidence on IRT: Natesan et al. 2016 {cite}`Natesan2016FP` — VB ability-SE = 1.02 vs MCMC = 0.47 on 2PL.
:::

## 5.2 NUTS — slow, honest

**Idea.** Instead of approximating the posterior with a simple $q$, *draw samples* from it. Given enough samples, any summary (mean, quantile, rank) is just an empirical average — no closed form required.

**One-paragraph mental model.** Hamiltonian Monte Carlo (HMC) treats the negative log-posterior as a potential energy landscape; the sampler is a particle that gets kicked by random momentum and rolls through the landscape. Each stopping point is a posterior sample. Long trajectories mix well but waste compute; short ones get stuck. **NUTS** {cite}`Hoffman2014JMLR` removes the tuning knob: it keeps extending the trajectory until it curves back on itself (a "U-turn"), then stops.

```python
# Warmup:   auto-tune step-size eps and mass matrix M   (e.g. 1000 steps)
# Sampling: eps, M frozen; produce S draws              (e.g. 1000 draws)
# Each draw is one (theta, beta, alpha) sample from p(. | X).
```

Posterior mean $\to$ point estimate. Posterior quantile / HDI $\to$ credible interval. Ranks are computed per-draw, so rank uncertainty comes for free.

**Sanity checks**: $\hat R < 1.01$ (chains agree), ESS of a few hundred per latent (samples are not autocorrelated to death), zero divergences (no pathological geometry).

**Use over VI when**: small $S$; you need correct intervals; identifiability is suspect (e.g. $\beta^3$'s sign-flip).

**Where to find it**: NumPyro or PyMC. `py-irt` has `fit_MCMC` but it is not exposed in its CLI.

## 5.3 Hierarchy-SVI (the $\beta^3$-IRT special)

:::{warning}
The name is misleading: "hierarchical SVI" here is an **optimisation schedule**, not a hierarchical *prior* (which would learn hyperparameters like $\mu_\theta, \sigma_\theta$ from data). Same flat priors as everyone else; only the ELBO update order changes.
:::

$\beta^3$-IRT has a **non-identifiability**: flipping the sign of $\alpha_n$ and reflecting the $\theta$/$\beta$ relationship gives the same likelihood. Joint SVI can drift into the mirror mode. Fix {cite}`Chen2019AISTATS`: alternate between updating the local latents $(\theta, \beta)$ and the global $\alpha$ (a block-coordinate-ascent trick, borrowed from the global/local split in amortised VI).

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

The freeze/unfreeze is implemented by toggling `requires_grad` on the variational parameters each phase.

## 5.4 Non-parametric IRT — no fitting

Rank subjects by the sum score $X_+^{(s)} = \sum_n X_{s,n}$. Compute the Mokken $H$ coefficient {cite}`Mokken1971Book,Sijtsma2002Book`. If $H_i < 0.3$ for any item, drop it or abandon unidimensionality.

## 5.5 Conclusions

:::{important}
- **Mean-field VI** is fast but biased {cite}`Blei2017JASA,Natesan2016FP` — underestimates variance, loses the $\theta$-$\beta$ correlation ridge; never the only fitter reported.
- **NUTS** {cite}`Hoffman2014JMLR` is the honest ground truth at our scale: minutes of compute, correct intervals, identifiability diagnostics ($\hat R$, ESS, divergences) for free.
- **Hierarchy-SVI** {cite}`Chen2019AISTATS` is the specific fix for $\beta^3$'s sign-flip non-identifiability — not a general-purpose scheme; use it only with the $\beta^3$ likelihood.
- **Non-parametric IRT** skips fitting entirely — the sum-score ranking plus Mokken $H$ is both the estimator and the diagnostic.
- Choice of fitter determines which uncertainty recipe applies: NUTS unlocks posterior HDIs and per-draw rank CIs; mean-field forces you onto bootstrap.
:::

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
