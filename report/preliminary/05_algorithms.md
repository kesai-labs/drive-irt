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
| Variance underestimation  | $\sigma_k$ under-reports the true spread by roughly 2x {cite}`Natesan2016FP`. Do not publish SVI credible intervals; use NUTS.              |
| No posterior correlations | $\mathrm{Cov}_q(\theta_s, \beta_n) = 0$ by construction. Any downstream quantity needing the joint (e.g. $P(\theta_s > \theta_{s'})$) is miscalibrated. |

## NUTS

NUTS is an MCMC method: it produces posterior draws one at a time by running a chain whose long-run distribution equals the posterior. Unlike SVI, there is no guide family and no projection bias; just draws.

### Chain and draw primer

A **draw** is a complete snapshot of every latent: one number for every $\theta_s$, every $\beta_n$, every $\alpha_n$. For $S$ subjects and $N$ items of $\beta^3$-IRT, each draw is a single point in $\mathbb{R}^{S + 2N}$.

A **chain** is an ordered sequence of draws:

$$\underbrace{(\theta^{(0)}, \beta^{(0)}, \alpha^{(0)})}_{\text{draw }0} \;\to\; \underbrace{(\theta^{(1)}, \beta^{(1)}, \alpha^{(1)})}_{\text{draw }1} \;\to\; \cdots \;\to\; \underbrace{(\theta^{(T)}, \beta^{(T)}, \alpha^{(T)})}_{\text{draw }T}.$$

Draws are produced sequentially within a chain, so you cannot parallelise within it. Parallelism comes from running several independent chains started from different seeds, which is also what $\hat R$ compares.

**Advancing the chain.** Each arrow is a **transition**: a (possibly random) rule that takes the current draw as input and outputs the next one. Different MCMC algorithms differ only in how they build this rule. Gibbs samples one latent at a time from its full conditional. Metropolis-Hastings proposes a random move and accepts it with a fixed probability. HMC and NUTS simulate Hamiltonian physics. What they share is the job of the transition: push the chain towards the posterior and keep it there.

**Why long-run draws match the posterior.** Any MCMC transition is designed around two ingredients.

- *Stationarity.* The transition leaves $p(\theta, \beta, \alpha \mid X)$ invariant: if the current draw is distributed according to $p$, so is the next one. Once the chain reaches $p$, it stays there.
- *Ergodicity.* The transition has enough randomness that the chain eventually visits every region of the posterior, instead of getting stuck on a subset.

By the ergodic theorem, the empirical distribution of $\{(\theta^{(t)}, \beta^{(t)}, \alpha^{(t)})\}_{t=0}^{T}$ converges to $p(\theta, \beta, \alpha \mid X)$ as $T$ grows, and sample averages of any function of the draws estimate the corresponding posterior expectation. This is the MCMC framework; the NUTS-specific choice of transition, and why it satisfies both requirements, is the subject of the next two subsections.

### Pseudo-code

Warmup picks the step size $\varepsilon$ (how big each roll-step is) and the mass matrix $M$ (a rescaling of the momentum kick so the ball moves at a comparable pace along latents that live on different scales, e.g. $\theta \sim \mathcal{N}(0,1)$ but $\beta \sim \mathcal{N}(0, 3)$). After warmup both are frozen.

Neither $\varepsilon$ nor $M$ is a model parameter. They only control how the chain moves, not which distribution it samples from. Any valid choice eventually gives the same posterior; bad choices just mix slower. Unlike SVI, nothing is fit: SVI returns knobs $(\mu_k, \sigma_k)$ that define an approximate posterior, while NUTS returns draws that, as $T \to \infty$, are the posterior.

```python
# NUTS: collect exact posterior draws in two phases. Warmup tunes the
# sampler; sampling collects the draws we actually keep.

# --- warmup (e.g. 1000 steps) ---
# The sampler tries step sizes eps and learns a mass matrix M.
# eps: how big each gradient step is.
# M:   rescales the random momentum kick so the ball moves well
#      along latents of different scale.
# Warmup draws are thrown away.
eps, M = warmup(X, n_warmup=1000)

# --- sampling (e.g. 1000 draws) ---
# eps and M are frozen. Each call runs one trajectory:
#   1. fresh random momentum kick,
#   2. roll through the landscape following gradients of log p,
#   3. stop when the path starts to double back,
#   4. return the final location as the next posterior draw.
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

### Use when

$\beta^3$-IRT only. There is a competing remedy: the post-hoc sign-alignment pass described in [parameter uncertainty quantification](06_parameter_uncertainty_quantification.md), which flips mirror-basin seeds before aggregation instead of preventing them. Run plain SVI first. If $\hat\alpha$ flips sign between runs on the same data, either switch to this schedule or apply the alignment pass. NUTS is a third option and sidesteps both by sampling the posterior directly.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
