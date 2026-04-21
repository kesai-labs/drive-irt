# IRT: Posterior Estimation

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Overview

The IRT posterior has no closed form. Two algorithm families estimate it:

| Family      | Output                    | Wall clock   | Bias                                                    |
| ----------- | ------------------------- | ------------ | ------------------------------------------------------- |
| Variational | means and per-latent SE   | seconds      | projects onto the chosen family; loses correlations     |
| Sampling    | $T$ joint draws           | minutes      | none in the sample limit; cost scales with $S \cdot N$  |

Three algorithms cover every case in practice:

| Algorithm      | Family      | Use when                                         |
| -------------- | ----------- | ------------------------------------------------ |
| Mean-field SVI | variational | default; large $S, N$; first-pass estimate       |
| NUTS           | sampling    | $S$ in the hundreds; calibrated intervals needed |
| Hierarchy-SVI  | variational | $\beta^3$-IRT only; guards against the sign-flip |

Run SVI first. Run NUTS on the same model to check SVI is not missing structure.

## Mean-field SVI

SVI replaces the posterior with a tractable distribution $q_\phi$, the **guide**, and tunes $\phi$ until $q_\phi$ is close to $p$. Mean-field uses one independent factor per latent, matched to the latent's support:

| Latent                      | Support        | Factor       |
| --------------------------- | -------------- | ------------ |
| $\theta, \beta$ (1PL, 2PL)  | $\mathbb{R}$   | Normal       |
| $\alpha$ (2PL)              | $(0, \infty)$  | LogNormal    |
| $\theta, \beta$ ($\beta^3$) | $(0, 1)$       | logit-Normal |

The knobs $\phi = \{\mu_k, \sigma_k\}$ are the mean and standard deviation of every factor. Point estimates: $\hat\theta_s = \mu_{\theta,s}$, $\hat\beta_n = \mu_{\beta,n}$, $\hat\alpha_n = \exp(\mu_{\alpha,n})$. $\sigma_k$ is the posterior standard deviation of latent $k$, with the caveats in the failure-modes table below.

### Solver

`py-irt` defaults: $T = 2000$ epochs, Adam with learning rate $0.1$, decay $0.9999$.

```python
# Mean-field SVI: tune each factor's knobs mu_k and sigma_k (together: phi)
# so the guide q_phi matches the posterior as closely as mean-field allows.

# Initialise the knobs. One (mu_k, sigma_k) pair per latent (every theta_s,
# every beta_n, every alpha_n); mu_k starts at 0, sigma_k at 1.
init phi = (mu_k, sigma_k) for every latent k

for epoch in range(T):
    # ELBO: a number that says how well the current guide matches the
    # posterior. Higher is better. Computed by Monte Carlo:
    #   1. draw latents from the current q_phi,
    #   2. score them under the model and under q_phi,
    #   3. combine into a single number.
    # We minimise the negative.
    loss = -elbo(model, guide, X)

    loss.backward()         # gradient of loss w.r.t. every mu_k, sigma_k
    adam.step()             # Adam nudges phi in the descent direction

# Point estimates are just the fitted means; exp() undoes the LogNormal factor.
theta_hat, beta_hat, alpha_hat = mu_theta, mu_beta, exp(mu_alpha)
```

Watch the ELBO curve flatten; stop early if it does. No warmup phase.

### Failure modes

Three ways to misread SVI output {cite}`Blei2017JASA`:

| Failure                   | Practical implication                                                                                                                       |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Mode-seeking              | If the posterior is multi-modal, $q_\phi$ lands on one mode; different seeds can pick different modes. Rerun with different seeds.          |
| Variance underestimation  | $\sigma_k$ under-reports the true spread by roughly 2x {cite}`Natesan2016FP`. Do not publish SVI credible intervals; use NUTS.              |
| No posterior correlations | $\mathrm{Cov}_q(\theta_s, \beta_n) = 0$ by construction. Any downstream quantity needing the joint (e.g. $P(\theta_s > \theta_{s'})$) is miscalibrated. |

## NUTS

NUTS is an adaptive Hamiltonian MC sampler that returns exact posterior draws with no tuning knob. Warmup auto-tunes the step size $\varepsilon$ and the mass matrix $M$; after warmup they are frozen and each step emits one draw.

```python
# NUTS: collect exact posterior draws in two phases. Warmup tunes the
# sampler; sampling collects the draws we actually keep.

# --- warmup (e.g. 1000 steps) ---
# The sampler tries step sizes and learns a mass matrix M, which rescales
# the random momentum kick so trajectories move well in every direction.
# Warmup draws are thrown away; only eps and M carry over.
eps, M = warmup(X, n_warmup=1000)

# --- sampling (e.g. 1000 draws) ---
# eps and M are frozen. Each call runs one Hamiltonian trajectory: apply
# a random momentum kick, follow the gradient of log p until the
# trajectory starts doubling back on itself, return the final point.
draws = []
for t in range(T):
    (theta, beta, alpha) = nuts_step(X, eps, M)
    draws.append((theta, beta, alpha))
```

### Reading the draws

| Quantity   | Formula                                                   | Purpose                         |
| ---------- | --------------------------------------------------------- | ------------------------------- |
| Point est. | $\bar\theta_s = \frac1T \sum_t \theta_s^{(t)}$            | orders subjects                 |
| CI         | 5th-95th percentile or 90% HDI of $\theta_s^{(t)}$        | error bar on $\hat\theta_s$     |
| Rank CI    | per-draw `argsort` over $\theta^{(t)}$, count across $t$  | "how often is $s$ in top-$k$"   |

### Sanity checks

Check these before trusting any number:

| Check                 | Rule of thumb            | Fails when                                      |
| --------------------- | ------------------------ | ----------------------------------------------- |
| $\hat R$              | $< 1.01$                 | chains from different starts disagree           |
| Effective sample size | a few hundred per latent | draws too autocorrelated                        |
| Divergences           | zero                     | sampler hit pathological curvature              |

If a check fails: rerun with more warmup, a smaller target step size, or reparameterise the offending latent.

### Use when

$S$ is small (hundreds), credible intervals must be calibrated, or identifiability is suspect (e.g. $\beta^3$-IRT's sign-flip). NumPyro and PyMC expose NUTS directly. `py-irt` has `fit_MCMC` but does not expose it through the CLI.

## Hierarchy-SVI

The name is misleading: this is an optimisation schedule, not a hierarchical prior. Priors are unchanged.

$\beta^3$-IRT has a sign symmetry: flipping $\alpha_n \to -\alpha_n$ and $(\theta_s, \beta_n) \to (1 - \theta_s, 1 - \beta_n)$ leaves the likelihood unchanged. Joint SVI can drift into the mirror mode mid-training and will not come back. The fix {cite}`Chen2019AISTATS` alternates: update the local latents $(\theta, \beta)$ for several steps with $\alpha$ frozen, then update $\alpha$ once with locals frozen.

```python
# Hierarchy-SVI: same SVI inner loop as plain SVI, but only a subset of
# phi is trainable at a time. Freezing alpha while (theta, beta) settle
# prevents alpha from drifting across zero into the mirror mode.

for epoch in range(T):
    # --- local phase: learn subject and item latents ---
    # Freeze alpha (turn off its gradients); unfreeze (theta, beta).
    # Run local_iter SVI steps: alpha is held fixed, (theta, beta) update.
    freeze(alpha_params)
    unfreeze(theta_params, beta_params)
    for _ in range(local_iter):                 # beta3_IRT repo: 10
        svi.step(X)                             # one ELBO gradient step

    # --- global phase: learn discrimination ---
    # Flip the freeze pattern; take one SVI step on alpha only.
    freeze(theta_params, beta_params)
    unfreeze(alpha_params)
    svi.step(X)
```

Freezing is implemented by toggling `requires_grad` on the variational parameters each phase.

### Use when

$\beta^3$-IRT only, and only if $\hat\alpha$ flips sign between runs on the same data. Run plain SVI first; switch if the sign instability shows up.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
