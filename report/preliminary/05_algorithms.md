# Posterior Estimation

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
| MCMC           | sampling    | $S$ in the hundreds; calibrated intervals needed |
| Hierarchy-SVI  | variational | $\beta^3$-IRT only; guards against the sign-flip |

Run SVI first. Run MCMC on the same model to check SVI is not missing structure.

## Mean-field SVI

SVI replaces the posterior with a tractable distribution $q_\phi$, the **guide**, and tunes $\phi$ until $q_\phi$ is close to $p$. Mean-field uses one independent factor per latent, matched to the latent's support:

| Latent                      | Support        | Factor       |
| --------------------------- | -------------- | ------------ |
| $\theta, \beta$ (1PL)       | $\mathbb{R}$   | Normal       |
| $\theta, \beta$ ($\beta^3$) | $(0, 1)$       | logit-Normal |
| $\alpha$ ($\beta^3$)        | $\mathbb{R}$   | Normal       |

The knobs $\phi = \{\mu_k, \sigma_k\}$ are the mean and standard deviation of every factor. Point estimates: $\hat\theta_s = \mu_{\theta,s}$, $\hat\beta_n = \mu_{\beta,n}$, $\hat\alpha_n = \mu_{\alpha,n}$. $\sigma_k$ is the posterior standard deviation of latent $k$, with the caveats in the failure-modes table below.

### ELBO

SVI tunes $\phi$ by maximising the Evidence Lower Bound, the formal notion of "close to $p$":

$$\text{ELBO}(\phi) = \underbrace{\mathbb{E}_{q_\phi}[\log p(X \mid \theta, \beta, \alpha)]}_{\text{data fit}} \;-\; \underbrace{\mathrm{KL}(q_\phi \,\|\, p)}_{\text{stay near prior}}.$$

Two opposing pulls. The first rewards explaining the data. The second penalises straying from the prior. Both terms are sums, not averages (`.sum()` across plates in Pyro's `log_prob_sum`), which sets their relative weight automatically.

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

# Point estimates are just the fitted means.
theta_hat, beta_hat, alpha_hat = mu_theta, mu_beta, mu_alpha
```

Watch the ELBO curve flatten; stop early if it does. No warmup phase.

### Failure modes

Three ways to misread SVI output {cite}`Blei2017JASA`:

| Failure                   | Practical implication                                                                                                                       |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Mode-seeking              | If the posterior is multi-modal, $q_\phi$ lands on one mode; different seeds can pick different modes. Rerun with different seeds.          |
| Variance underestimation  | $\sigma_k$ under-reports the true spread by roughly 2x {cite}`Natesan2016FP`. Do not publish SVI credible intervals; use MCMC.              |
| No posterior correlations | $\mathrm{Cov}_q(\theta_s, \beta_n) = 0$ by construction. Any downstream quantity needing the joint (e.g. $P(\theta_s > \theta_{s'})$) is miscalibrated. |

## MCMC

MCMC produces posterior draws by running a chain whose long-run distribution equals the posterior. Unlike SVI there is no guide family and no projection bias; just draws.

A draw is one complete assignment of every latent: one $\theta_s$ for every subject, one $\beta_n$ (and $\alpha_n$) for every item. A chain is an ordered sequence of draws:

$$\underbrace{(\theta^{(0)}, \beta^{(0)}, \alpha^{(0)})}_{\text{draw }0} \;\to\; \underbrace{(\theta^{(1)}, \beta^{(1)}, \alpha^{(1)})}_{\text{draw }1} \;\to\; \cdots \;\to\; \underbrace{(\theta^{(T)}, \beta^{(T)}, \alpha^{(T)})}_{\text{draw }T}.$$

Each step proposes a new draw and accepts or rejects it using a rule that keeps the chain on the posterior. After enough steps the empirical distribution of draws converges to $p(\theta, \beta, \alpha \mid X)$, so sample averages over draws equal posterior expectations.

In practice: a warmup phase (thrown away) lets the sampler adapt its internal tuning; the subsequent sampling phase collects the draws we keep. The library handles both; we only choose how many warmup steps and how many draws to collect. `py-irt` exposes this via `fit_MCMC`.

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

If a check fails: rerun with more warmup or reparameterise the offending latent.

### Use when

$S$ is small (hundreds), credible intervals must be calibrated.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
