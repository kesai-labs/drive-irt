# IRT: Posterior Estimation

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

An IRT model defines a posterior $p(\theta, \beta, \alpha \mid X)$ but does not compute it. This chapter covers the four posterior solvers in use:

- **Mean-field SVI**: optimise a fully factorised approximation $q_\phi \approx p$.
- **NUTS**: draw exact samples from $p$ via Hamiltonian Monte Carlo.
- **Hierarchy-SVI**: an alternating-update schedule used to keep $\beta^3$-IRT on the correct branch of its sign-flip non-identifiability.
- **Non-parametric IRT**: no solver; rank by sum score and diagnose with Mokken $H$.

References: [nd-ball/py-irt](https://github.com/nd-ball/py-irt), [yc14600/beta3_IRT](https://github.com/yc14600/beta3_IRT).

## Setup

The posterior is non-conjugate and high-dimensional, so there is no closed form. Two routes:

- **Variational**: pick a tractable family $q_\phi(\theta, \beta, \alpha)$ and fit $\phi$ by ELBO maximisation. Returns the $q$ closest to $p$ inside the chosen family.
- **Sampling**: run an MCMC kernel whose stationary distribution is $p(\cdot \mid X)$. Returns $T$ draws whose empirical distribution converges to $p$ as $T \to \infty$.

At a glance:

| Algorithm       | Target                                              | Output                         | Cost         | Typical regime                    |
| --------------- | --------------------------------------------------- | ------------------------------ | ------------ | --------------------------------- |
| Mean-field SVI  | ELBO max of factorised $q$                          | point estimates, per-factor SE | seconds      | large $S, N$; first-pass estimate |
| NUTS            | draws from $p(\cdot \mid X)$                        | $T$ posterior samples          | minutes      | $S \lesssim 10^3$; tight intervals |
| Hierarchy-SVI   | ELBO max with alternating local/global updates      | point estimates                | seconds      | $\beta^3$-IRT only                |
| Sum-score + $H$ | none                                                | ranking via $\sum_n X_{s,n}$   | milliseconds | unidimensionality check            |

## Mean-field SVI

Replace the posterior with a fully factorised distribution

$$q_\phi(\theta, \beta, \alpha) = \prod_s q_{\phi_\theta}(\theta_s) \cdot \prod_n q_{\phi_\beta}(\beta_n) \cdot \prod_n q_{\phi_\alpha}(\alpha_n),$$

one Normal factor per latent (LogNormal for $\alpha$, logit-Normal for bounded $\theta, \beta$). Fit $\phi$ by maximising the evidence lower bound:

$$\mathrm{ELBO}(\phi) \;=\; \underbrace{\mathbb{E}_{q_\phi}[\log p(X \mid \theta, \beta, \alpha)]}_{\text{reconstruction}} \;-\; \underbrace{\mathrm{KL}\big(q_\phi \,\|\, p(\theta, \beta, \alpha)\big)}_{\text{regularisation}}.$$

Maximising the ELBO is equivalent to minimising $\mathrm{KL}(q_\phi \,\|\, p(\cdot \mid X))$.

**Solver** (py-irt defaults: $T = 2000$ epochs, Adam, lr $= 0.1$, lr-decay $= 0.9999$):

```python
init phi = (mu_k, sigma_k) for every latent k

for epoch in range(T):
    eps   = randn_like(mu_k)
    theta = mu_theta + sigma_theta * eps        # reparameterised sample
    beta  = mu_beta  + sigma_beta  * eps        # same pattern
    alpha = exp(mu_alpha + sigma_alpha * eps)   # LogNormal factor

    loss = -elbo(model, guide, X)
    loss.backward()
    adam.step()

theta_hat, beta_hat, alpha_hat = mu_theta, mu_beta, exp(mu_alpha)
```

**Failure modes** {cite}`Blei2017JASA`:

1. **Mode-seeking.** $q$ collapses onto one mode; other modes are missed.
2. **Variance underestimation.** Per-factor $\sigma_k$ is available but optimistic; credible intervals come out too narrow.
3. **No posterior correlations.** Factorisation forces $\mathrm{Cov}_q(\theta_s, \beta_n) = 0$, but the IRT likelihood depends on $\theta_s - \beta_n$: raising $\theta$ is equivalent to lowering $\beta$, so the true posterior has a ridge. Mean-field flattens it.

Natesan et al. {cite}`Natesan2016FP` quantify the effect on 2PL: VB ability SE $= 1.02$ vs MCMC $= 0.47$, so variational SEs under-report the true spread by roughly a factor of two.

## NUTS

Hamiltonian Monte Carlo treats $-\log p(\theta, \beta, \alpha \mid X)$ as a potential energy landscape. The sampler is a particle, kicked by random momentum, that rolls through the landscape; each stopping point is a posterior draw. Trajectory length is the tuning knob: long trajectories mix well but waste compute, short ones get stuck. **NUTS** {cite}`Hoffman2014JMLR` removes the knob by extending the trajectory until it begins to U-turn on itself, then stopping.

```python
# warmup (e.g. 1000 steps): auto-tune step size eps and mass matrix M
# sampling (e.g. 1000 draws): eps, M frozen; each step emits one posterior draw

draws = []
for t in range(T):
    (theta, beta, alpha) = nuts_step(X, eps, M)     # one U-turn trajectory
    draws.append((theta, beta, alpha))
```

From the $T$ draws, posterior mean gives the point estimate, HDI or quantile gives credible intervals, and per-draw `argsort` gives rank CIs for free.

**Sanity checks**: $\hat R < 1.01$ (chains agree), effective sample size of a few hundred per latent (draws not autocorrelated), zero divergences (sampler did not hit pathological geometry).

**Use over SVI when**: $S$ is small, credible intervals must be calibrated, or identifiability is suspect (e.g. $\beta^3$'s sign-flip).

**Where to find it**: NumPyro or PyMC. `py-irt` has `fit_MCMC` but does not expose it via the CLI.

## Hierarchy-SVI (the $\beta^3$-IRT fix)

The name is misleading: this is an optimisation schedule, not a hierarchical prior (which would learn hyperparameters like $\mu_\theta, \sigma_\theta$ from data). Same flat priors as plain SVI. Only the ELBO update order changes.

$\beta^3$-IRT has a non-identifiability: flipping $\alpha_n \to -\alpha_n$ and reflecting the $\theta, \beta$ relationship gives the same likelihood. Joint SVI can drift into the mirror mode. The fix {cite}`Chen2019AISTATS` alternates between updating the local latents $(\theta, \beta)$ and the global $\alpha$, a block-coordinate-ascent trick borrowed from amortised VI's global/local split.

```python
for epoch in range(T):
    # local phase: alpha fixed; update (theta, beta) for local_iter steps
    freeze(alpha_params)
    unfreeze(theta_params, beta_params)
    for _ in range(local_iter):                 # beta3_IRT repo: 10
        svi.step(X)

    # global phase: (theta, beta) fixed; update alpha once
    freeze(theta_params, beta_params)
    unfreeze(alpha_params)
    svi.step(X)
```

Freeze and unfreeze are implemented by toggling `requires_grad` on the variational parameters each phase.

## Non-parametric IRT

No solver required. Rank subjects by the sum score $X_+^{(s)} = \sum_n X_{s,n}$, compute the Mokken $H$ coefficient {cite}`Mokken1971Book,Sijtsma2002Book`, drop any item with $H_i < 0.3$ (or abandon unidimensionality if scale-level $H < 0.3$). Around 20 lines of NumPy.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
