# IRT: Posterior Estimation

```{include} ../_includes/abstracts/05_posterior_estimation.md
:parser: myst_parser.sphinx_
```

## Overview

The IRT posterior $p(\theta, \beta, \alpha \mid X)$ has no closed form for any of the four IRT models (1PL, 2PL, Beta-IRT, $\beta^3$-IRT). Two algorithm families approximate it, sitting on opposite ends of a speed-fidelity tradeoff: stochastic variational inference (SVI) trades a controlled bias for seconds-per-fit; Markov chain Monte Carlo (MCMC) is unbiased in the sample limit but costs minutes to hours.

| Algorithm          | Family      | Output                  | Wall clock        | Bias                                                                       | Use when                                                               |
| ------------------ | ----------- | ----------------------- | ----------------- | -------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| Mean-field SVI     | variational | per-latent mean and SE  | seconds           | projects onto the chosen family; loses correlations; underestimates spread | default; large $S, N$; first-pass estimate                             |
| MCMC (NUTS / HMC)  | sampling    | $T$ joint draws         | minutes to hours  | none in the sample limit; cost scales with $S \cdot N$                     | $S$ in the hundreds; calibrated intervals or rank distributions needed |

Both are implemented directly on top of Pyro: SVI through `pyro.infer.SVI` with a `Trace_ELBO` loss, MCMC through `pyro.infer.mcmc.MCMC` driven by a NUTS kernel. The two sections below unpack each in turn: what the algorithm does, the knobs that matter, and how it can mislead.

## Stochastic Variational Inference (SVI)

SVI turns posterior inference into optimisation. Pick a tractable family of distributions $q_\phi$, called the **guide**, and tune its parameters $\phi$ until $q_\phi$ is as close to the true posterior $p$ as the family allows. A popular choice of guide used here is **mean-field**: factorise the guide into an independent product over the latents,

$$q_\phi(\theta, \beta, \alpha, \dots) \;=\; \prod_s q_{\phi_{\theta,s}}(\theta_s) \;\prod_n q_{\phi_{\beta,n}}(\beta_n) \;\prod_n q_{\phi_{\alpha,n}}(\alpha_n) \;\cdots,$$

with each factor matched to its latent's support: Normal on $\mathbb{R}$, logit-Normal on $(0, 1)$, LogNormal on $(0, \infty)$. Each factor is parameterised by $(\mu_k, \sigma_k)$. Point estimates fall out as the fitted means, $\hat\theta_s = \mu_{\theta,s}$ and so on; the companion $\sigma_k$ is the posterior standard deviation of latent $k$ under the guide.

The closeness measure is the Evidence Lower Bound (ELBO), the sum of two terms over every observation and every latent:

$$\text{ELBO}(\phi) = \underbrace{\sum_{s, n} \mathbb{E}_{q_\phi}[\log p(X_{s,n} \mid \theta_s, \beta_n, \alpha_n)]}_{\text{data fit}} \;-\; \underbrace{\sum_k \mathrm{KL}\bigl(q_{\phi_k} \,\|\, p_k\bigr)}_{\text{stay near prior}}.$$

```{margin}
**Reverse KL.** Maximising the ELBO is equivalent to minimising $\mathrm{KL}(q_\phi \,\|\, p(\cdot \mid X))$, the *reverse* Kullback-Leibler divergence. It penalises $q_\phi$ wherever it puts mass that the posterior does not, which makes it mode-seeking: a unimodal $q$ would rather miss a mode than smear across two. The forward KL would smear instead, but is intractable for the same reason the posterior is.
```

Two opposing pulls. The first term rewards explaining the data; the second penalises Kullback-Leibler (KL) divergence from the prior. Both are sums, so more data means more likelihood terms, which dominates the prior as $S \cdot N$ grows.

With a guide and an objective, the rest is gradient ascent.

```python
# Mean-field SVI: tune each factor's knobs mu_k and sigma_k (together: phi)
# so the guide q_phi matches the posterior as closely as mean-field allows.

# Initialise the knobs. One (mu_k, sigma_k) pair per latent (every theta_s,
# every beta_n, every alpha_n); mu_k starts at 0, sigma_k at 1.
init phi = (mu_k, sigma_k) for every latent k

for epoch in range(T):
    # ELBO: how well the current guide matches the posterior. Higher is
    # better. Computed by Monte Carlo:
    #   1. draw latents from q_phi via the reparameterisation trick
    #      (z = mu + sigma * eps, eps ~ N(0,1), so gradients flow through
    #      mu and sigma instead of the random sample),
    #   2. score them under the model and under q_phi,
    #   3. combine into a single number.
    # We minimise the negative.
    loss = -elbo(model, guide, X)

    loss.backward()         # gradient w.r.t. every mu_k, sigma_k
    adam.step()             # ClippedAdam nudges phi down the gradient

# Point estimates are just the fitted means.
theta_hat, beta_hat, alpha_hat = mu_theta, mu_beta, mu_alpha
```

The reparameterisation trick is the load-bearing detail: rewriting a Normal sample as $z = \mu + \sigma \epsilon$ with $\epsilon \sim \mathcal{N}(0, 1)$ moves the randomness off the parameter path, so $\nabla_\phi$ is well-defined. Without it the loop would not be differentiable.

Mean-field SVI is fast because it constrains $q_\phi$, and that same constraint introduces three predictable biases {cite}`Blei2017JASA`:

| Failure                   | Practical implication                                                                                                                                                                |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Mode-seeking              | If the posterior is multi-modal, $q_\phi$ lands on one mode and ignores the others; different seeds can pick different modes. Rerun with several seeds and check Kendall's $W$.       |
| Variance underestimation  | $\sigma_k$ under-reports the true posterior spread by roughly 2x in IRT benchmarks {cite}`Natesan2016FP`. Do not publish SVI credible intervals; cross-check with MCMC or a bootstrap. |
| No posterior correlations | $\mathrm{Cov}_q(\theta_s, \beta_n) = 0$ by construction. Any downstream quantity needing the joint (e.g. $P(\theta_s > \theta_{s'})$) is miscalibrated.                              |


## Markov Chain Monte Carlo (MCMC)

MCMC replaces SVI's optimisation with simulation. Instead of fitting a parametric stand-in, it builds a Markov chain whose long-run distribution is exactly the posterior, runs the chain forward, and keeps the visited states as draws. There is no guide family and no projection bias, just samples.

A draw is one complete assignment of every latent: one $\theta_s$ for every subject, one $\beta_n$ (and $\alpha_n$) for every item. A chain is an ordered sequence of draws:

$$\underbrace{(\theta^{(0)}, \beta^{(0)}, \alpha^{(0)})}_{\text{draw }0} \;\to\; \underbrace{(\theta^{(1)}, \beta^{(1)}, \alpha^{(1)})}_{\text{draw }1} \;\to\; \cdots \;\to\; \underbrace{(\theta^{(T)}, \beta^{(T)}, \alpha^{(T)})}_{\text{draw }T}.$$

Each step proposes a new draw and accepts or rejects it under a Metropolis-Hastings rule that keeps the stationary distribution equal to $p$. After enough steps the empirical distribution of draws converges to $p(\theta, \beta, \alpha \mid X)$, so sample averages over draws estimate posterior expectations.

### Sampler

The default sampler in modern probabilistic programming is the No-U-Turn Sampler (NUTS), a self-tuning extension of Hamiltonian Monte Carlo (HMC). HMC simulates each transition as the trajectory of a particle moving on a frictionless surface whose height is the negative log posterior; momentum kicks let the chain take long, low-rejection moves through high-dimensional space. NUTS removes HMC's main hyperparameter, the trajectory length, by extending each move until the path starts looping back on itself. The result scales to thousands of latents and rarely needs hand-tuning.

```{margin}
**Why HMC over plain Metropolis?** A random-walk Metropolis chain in $D$ dimensions takes step sizes $\sim 1/\sqrt{D}$ to keep acceptance rates reasonable, so it diffuses slowly through the posterior. HMC uses gradient information to take long directed moves, which is what makes it tractable on IRT scales where every subject and item adds a latent.
```

A run has two phases:

| Phase    | Purpose                                                                       | Kept? |
| -------- | ----------------------------------------------------------------------------- | ----- |
| Warmup   | Adapt step size and mass matrix to the local geometry of $p$; transient bias | No    |
| Sampling | Collect draws once tuning has stabilised                                      | Yes   |

We choose how many warmup steps and how many draws to keep; the configs default to $100$ warmup and $1000$ kept, which is enough for sanity but should be increased to $\geq 1000 / 1000$ before any reported result.

### Reparameterisation

Hierarchical priors create a funnel: when the population scale $u_\theta$ is small the conditional distribution of each $\theta_s$ collapses, and step sizes that worked elsewhere reject every proposal. The fix is **non-centred parameterisation**: sample a primitive $\tilde\theta_s \sim \mathcal{N}(0, 1)$ and define $\theta_s = \mu_\theta + \tilde\theta_s / \sqrt{u_\theta}$ deterministically. The chain now explores a fixed-geometry standard normal instead of a varying-scale conditional. Apply per-latent if divergences flag a specific group.

### Reading the draws

Once the chain has converged, every posterior quantity is a sample average over draws:

| Quantity   | Formula                                                   | Purpose                         |
| ---------- | --------------------------------------------------------- | ------------------------------- |
| Point est. | $\bar\theta_s = \frac1T \sum_t \theta_s^{(t)}$            | orders subjects                 |
| CI         | 5th-95th percentile or 90% HDI of $\theta_s^{(t)}$        | error bar on $\hat\theta_s$     |
| Rank CI    | per-draw `argsort` over $\theta^{(t)}$, count across $t$  | "how often is $s$ in top-$k$"   |

Monte Carlo error on each shrinks as $1/\sqrt{T_\text{eff}}$, where $T_\text{eff}$ is the effective sample size below.

### Sanity checks

A converged chain is not free; the four diagnostics below catch the common failure modes. Check all of them before trusting any number:

| Check                       | Rule of thumb            | Fails when                                       |
| --------------------------- | ------------------------ | ------------------------------------------------ |
| Gelman-Rubin $\hat R$       | $< 1.01$                 | chains from different starts disagree            |
| Effective sample size (ESS) | a few hundred per latent | draws too autocorrelated                         |
| Divergences                 | zero                     | sampler hit pathological curvature               |
| Energy BFMI                 | $> 0.3$                  | momentum resampling failing to refresh energy    |

$\hat R$ compares between-chain variance to within-chain variance: equal mass on the same posterior gives $\hat R = 1$. ESS estimates the number of effectively independent draws after autocorrelation; a few hundred is what gets the Monte Carlo error on a 95% interval below $5\%$ of the posterior SD. Divergences are NUTS's self-report that a trajectory hit a region of bad geometry, and even a handful biases the result. Bayesian Fraction of Missing Information (BFMI) below $0.3$ flags a different failure: the chain's energy is not refreshing fast enough between iterations, usually under a heavy-tailed prior.

If a check fails, increase warmup, reparameterise the offending latent (see above), or tighten the prior. Cranking up the number of draws does not fix any of these.

### Use when

$S$ is in the low hundreds and credible intervals or rank distributions need to be defensible. Wall clock scales linearly in $S \cdot N$ and with NUTS trajectory length, so multirun sweeps over hyperparameters stay on SVI; reserve MCMC for the final fit.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
