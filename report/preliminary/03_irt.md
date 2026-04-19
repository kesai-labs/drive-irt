# 3. IRT: Maths and Inference — A Tutorial

This chapter is the maths companion to [2. Ranking](02_ranking.md). It walks through the four IRT variants we actually use or consider — **1PL**, **2PL**, **β³-IRT**, and **non-parametric IRT** — and the three inference machines that fit them: **mean-field variational inference (SVI)**, **NUTS** (full-Bayesian HMC), and **Hierarchy-SVI** (the β³-specific coordinate-ascent trick). We close with **credible / confidence intervals**, because a point estimate without an interval is not a ranking.

Companion meeting notes: [06.04.26 Meeting Kashyap](https://www.notion.so/06-04-26-Meeting-Kashyap-33abe691ec9d80a08423ed27b9f0891f). Reference implementations: [nd-ball/py-irt](https://github.com/nd-ball/py-irt) and [yc14600/beta3_IRT](https://github.com/yc14600/beta3_IRT).

## 3.1 The setup in one picture

We have a response matrix $X \in \mathbb{R}^{S \times N}$ — **S subjects** (for us: submissions / planners) × **N items** (for us: scenes / routes). Entry $X_{s,n}$ is the score of subject $s$ on item $n$. IRT explains $X_{s,n}$ with **latent variables**:

| Symbol | Name | Per | Support | Meaning |
|---|---|---|---|---|
| $\theta_s$ | ability | subject | $\mathbb{R}$ (or $(0,1)$ for β³) | how good the subject is |
| $\beta_n$ (or $\delta_n$) | difficulty | item | same as $\theta$ | how hard the item is |
| $\alpha_n$ (or $a_n$) | discrimination | item | $\mathbb{R}_{&gt;0}$ | how sharply the item separates subjects |
| $c_n$ | guessing | item | $(0,1)$ | floor probability (only 3PL) |

The **item characteristic curve (ICC)** is the probability of success as a function of ability. Every IRT variant is a different choice of ICC and a different likelihood on top of it.

:::{note}
Intuition: averaging per-item scores treats all items as equally informative. IRT lets the data tell you which items matter — an item everybody solves contributes nothing; an item that splits top from bottom contributes a lot.
:::

## 3.2 The model zoo

### 3.2.1 1PL / Rasch — the baseline

**ICC**:
$$P(X_{s,n} = 1 \mid \theta_s, \beta_n) = \sigma(\theta_s - \beta_n), \qquad \sigma(z) = \frac{1}{1+e^{-z}}.$$

Only one item parameter (difficulty). Discrimination is fixed at 1. This is the "fewest knobs" model and the **right default in subject-poor regimes** — see [Schroeders & Gnambs 2025][^schroeders2025].

**Priors** (py-irt `vague`):
$$\theta_s \sim \mathcal{N}(0, 1), \qquad \beta_n \sim \mathcal{N}(0, 10^3).$$

**Pyro model / guide** (condensed from [`py_irt/models/one_param_logistic.py`](https://github.com/nd-ball/py-irt/blob/master/py_irt/models/one_param_logistic.py)):

```python
# ---- generative model ----
with plate("subjects", S):
    theta = sample("theta", Normal(0., 1.))
with plate("items", N):
    beta  = sample("beta",  Normal(0., 1e3))          # vague
with plate("obs", len(X)):
    sample("y", Bernoulli(logits=theta[s_idx] - beta[n_idx]), obs=y)

# ---- mean-field guide ----
mu_theta = param("mu_theta", zeros(S));  sd_theta = param("sd_theta", ones(S),  positive)
mu_beta  = param("mu_beta",  zeros(N));  sd_beta  = param("sd_beta",  1e3*ones(N), positive)
sample("theta", Normal(mu_theta, sd_theta))
sample("beta",  Normal(mu_beta,  sd_beta))
```

After training, the 1PL estimate of subject ability is just $\hat\theta_s = \mu_{\theta,s}$.

### 3.2.2 2PL — add discrimination

**ICC**:
$$P(X_{s,n} = 1 \mid \theta_s, \alpha_n, \beta_n) = \sigma\big(\alpha_n (\theta_s - \beta_n)\big).$$

Each item now has its own slope $\alpha_n$: steep = sharply discriminating, flat = weakly informative.

**Priors** (py-irt `vague`):
$$\theta_s \sim \mathcal{N}(0, 1), \qquad \beta_n \sim \mathcal{N}(0, 0.1), \qquad \alpha_n \sim \mathrm{LogNormal}(0, 0.1).$$

:::{tip}
Why LogNormal on $\alpha$? Discrimination must be positive — a negative slope would mean stronger subjects do *worse* on the item, which breaks the whole IRT story. `LogNormal` is the log-transformed Normal, which lives on $(0, \infty)$, so the sampler never sees a negative draw.
:::

**Pyro model / guide** ([`two_param_logistic.py`](https://github.com/nd-ball/py-irt/blob/master/py_irt/models/two_param_logistic.py)):

```python
with plate("subjects", S):
    theta = sample("theta", Normal(0., 1.))
with plate("items", N):
    beta  = sample("beta",  Normal(0., 0.1))
    alpha = sample("alpha", LogNormal(0., 0.1))        # positive slope
with plate("obs", len(X)):
    sample("y", Bernoulli(logits=alpha[n_idx]*(theta[s_idx] - beta[n_idx])), obs=y)

# Guide: independent Normals for theta, beta; LogNormal for alpha
# => q(theta, beta, alpha) = Prod_k Normal/LogNormal(mu_k, sd_k)
```

**Output**:
$$\hat\theta_s = \mu_{\theta,s}, \qquad \hat\beta_n = \mu_{\beta,n}, \qquad \hat\alpha_n = \exp(\mu_{\alpha,n}).$$

2PL is the default in [py-irt][^pyirt2019] and what [Kashyap's note](https://www.notion.so/06-04-26-Meeting-Kashyap-33abe691ec9d80a08423ed27b9f0891f) calls out as the working horse. **3PL** just adds $c_n$ (guessing floor) and replaces $\sigma(\cdot)$ with $c_n + (1-c_n)\sigma(\cdot)$ — rarely needed outside multiple-choice testing.

### 3.2.3 β³-IRT — continuous responses, no binarisation

**The problem with 2PL on navhard-style data**: our EPDMS scores are in $[0,1]$, not $\{0,1\}$. To fit 2PL you first binarise (threshold at $\tau$), and the ranking depends strongly on the choice of $\tau$ (Kashyap's meeting documents deltas up to 50 positions between thresholds). β³-IRT [Chen et al. 2019][^b3irt2019] models the continuous response directly.

**Generative model** (Eq. 3 of the paper):
$$X_{s,n} \sim \mathrm{Beta}(\alpha_{s,n}, \beta_{s,n}), \qquad \alpha_{s,n} = \left(\frac{\theta_s}{\delta_n}\right)^{a_n}, \qquad \beta_{s,n} = \left(\frac{1-\theta_s}{1-\delta_n}\right)^{a_n}.$$

Now **$\theta_s, \delta_n \in (0,1)$** — same scale as the response. The discrimination $a_n \in \mathbb{R}$ is a *power exponent*, not a slope.

**Expected response** (Eq. 4) has a clean form:
$$\mathbb{E}[X_{s,n}] = \frac{\alpha}{\alpha+\beta} = \sigma\!\big(a_n \cdot (\mathrm{logit}(\theta_s) - \mathrm{logit}(\delta_n))\big).$$

So β³ is *equivalent to 2PL in logit-space for the mean*, but uses a Beta likelihood around that mean — you get to keep the full continuous information.

**ICC regimes** (Fig. 2 of the paper) — this is what makes β³ richer than 2PL:

| $a_n$ range | ICC shape | Interpretation |
|---|---|---|
| $a_n &gt; 1$ | sigmoid (like 2PL) | standard discriminating item |
| $a_n = 1$ | parabolic, vertex at 0.5 | medium discrimination |
| $0 &lt; a_n &lt; 1$ | anti-sigmoid | weak discrimination |
| $a_n &lt; 0$ | **mirrored** — stronger subjects score lower | **flags noisy / mis-labelled items** |

**Priors**:
$$\theta_s \sim \mathrm{Beta}(1,1) \quad\text{(uniform)}, \qquad a_n \sim \mathcal{N}(1, \sigma_a^2).$$

For $\delta_n$, both the [official repo](https://github.com/yc14600/beta3_IRT/blob/master/betairt_test.py) and our Pyro port use a **data-informed prior**:

$$\delta_n \sim \mathrm{Beta}\Big(\sum_{s}(1-X_{s,n}),\;\sum_{s} X_{s,n}\Big).$$

An item that everyone fails has prior mass near 1 (hard); an item everyone passes has prior mass near 0 (easy). See [`alpasim_metric/ranking_algorithms/beta3_irt.py:122-126`](../../alpasim_metric/ranking_algorithms/beta3_irt.py#L122-L126).

**Why not a Beta guide?** Because we want the reparameterisation trick to give cheap gradients (§3.3.1). The Pyro port maps $(0,1)$-valued latents through a Logit-Normal:

$$q(\theta_s) = \sigma\big(\mathcal{N}(\mu_{\theta,s}, \sigma_{\theta,s})\big), \qquad q(\delta_n) = \sigma\big(\mathcal{N}(\mu_{\delta,n}, \sigma_{\delta,n})\big), \qquad q(a_n) = \mathcal{N}(\mu_{a,n}, \sigma_{a,n}).$$

### 3.2.4 Non-parametric IRT — no logistic, no Beta, no functional form

All of the above assume a specific ICC (logistic or sigmoid-of-logit). **Non-parametric IRT (NIRT)** drops the functional form and keeps only the *ordering*. Two schools:

**(a) Mokken (1971) — monotone homogeneity (MHM).** Assume:

1. **Unidimensionality** — one $\theta$ drives all responses.
2. **Local independence** — $P(X \mid \theta) = \prod_n P(X_n \mid \theta)$.
3. **Monotonicity** — $P_n(\theta)$ is non-decreasing in $\theta$, for every $n$.

Under MHM, the **sum score $X_+^{(s)} = \sum_n X_{s,n}$ stochastically orders $\theta$** (SOL theorem). Consequence: **you can rank subjects by raw sum score without ever estimating $\theta$**. No parameters, no gradient descent.

The quality of the scale is measured by **Loevinger–Mokken H coefficients**:

$$H_{ij} = \frac{\mathrm{Cov}(X_i, X_j)}{\mathrm{Cov}(X_i, X_j)_{\max}}, \qquad H_i = \frac{\sum_{j \ne i}\mathrm{Cov}(X_i, X_j)}{\sum_{j \ne i}\mathrm{Cov}(X_i, X_j)_{\max}}, \qquad H = \frac{\sum_{i&lt;j}\mathrm{Cov}(X_i, X_j)}{\sum_{i&lt;j}\mathrm{Cov}(X_i, X_j)_{\max}}.$$

where $\mathrm{Cov}_{\max}$ is the largest covariance compatible with the marginals (attained by a perfect Guttman pattern — everyone passes the easy items and fails the hard ones, in strict order).

**Rules of thumb** [Sijtsma & Molenaar 2002][^sijtsma2002]:

| $H$ | Scale quality |
|---|---|
| $&lt; 0.3$ | not a scale |
| $[0.3, 0.4)$ | weak |
| $[0.4, 0.5)$ | medium |
| $\ge 0.5$ | strong |

**(b) Ramsay (1991) — kernel-smoothed ICCs.** Rank-transform sum scores into pseudo-abilities $\theta_s = \Phi^{-1}\big(\mathrm{rank}(X_+^{(s)}) / (N+1)\big)$, then smooth:

$$\hat{P}_n(\theta) = \frac{\sum_s K\!\left(\tfrac{\theta - \theta_s}{h}\right) X_{s,n}}{\sum_s K\!\left(\tfrac{\theta - \theta_s}{h}\right)}.$$

This is Nadaraya–Watson regression of the response on rank-ability. **Gaussian** or **Epanechnikov** kernel, **Silverman bandwidth** $h = 1.06\,\hat\sigma\,N^{-1/5}$. See [Ramsay 1991][^ramsay1991]; R reference is [`KernSmoothIRT`](https://cran.r-project.org/package=KernSmoothIRT).

:::{tip}
Link: monotone ICC estimation *is* binary isotonic regression on rank-ability — solvable exactly by the Pool-Adjacent-Violators algorithm in $O(N)$. Ramsay's kernel smoother is the smoothed version of PAV. Modern monotone neural nets are the natural multidimensional extension, but are not yet standard practice.
:::

**Python status**: no mainstream NIRT package. `py-irt` and `girth` are parametric-only. Rolling your own H coefficient takes ~20 lines; the kernel smoother takes another ~20.

## 3.3 Inference — how to fit these models

We now have the *models*. The next question is: given data $X$, how do we get estimates (and intervals) for the latents? Three machines.

### 3.3.1 Mean-field VI (SVI) — the default

**The problem**: the posterior
$$p(\theta, \alpha, \beta \mid X) = \frac{p(X \mid \theta, \alpha, \beta)\,p(\theta, \alpha, \beta)}{p(X)}$$

is intractable because $p(X) = \int p(X, \theta, \alpha, \beta)\,d\theta\,d\alpha\,d\beta$ is a high-dimensional integral. **Variational inference** picks a tractable family $\mathcal{Q}$ and finds the member closest to the true posterior in KL divergence:

$$q^\star = \arg\min_{q \in \mathcal{Q}} \mathrm{KL}\big(q(\theta, \alpha, \beta)\;\|\;p(\theta, \alpha, \beta \mid X)\big).$$

Minimising that KL is equivalent to maximising the **ELBO** (evidence lower bound):

$$\underbrace{\mathbb{E}_q[\log p(X \mid \theta, \alpha, \beta)]}_{\text{reconstruction: explain the data}} \;-\; \underbrace{\mathrm{KL}\big(q(\theta, \alpha, \beta) \,\|\, p(\theta, \alpha, \beta)\big)}_{\text{regularisation: stay near prior}}.$$

**Mean-field assumption**: $q$ factorises across latents,
$$q(\theta, \alpha, \beta) = \prod_s q(\theta_s) \cdot \prod_n q(\alpha_n) \cdot \prod_n q(\beta_n),$$
and each factor is a simple distribution (Normal / LogNormal for 2PL; Logit-Normal for β³).

**Reparameterisation trick** — the thing that makes it actually work. Writing $\theta_s = \mu_s + \sigma_s \varepsilon$ with $\varepsilon \sim \mathcal{N}(0,1)$ makes $\mathbb{E}_q[\cdot]$ an expectation over the fixed noise $\varepsilon$; gradients of $\mu_s, \sigma_s$ flow through autodiff without the high-variance REINFORCE estimator.

**Training loop** (direct match to the scaffold from [Kashyap's meeting notes](https://www.notion.so/06-04-26-Meeting-Kashyap-33abe691ec9d80a08423ed27b9f0891f)):

```text
# --- Mean-field SVI, one epoch ---
for epoch in range(T):                                # py-irt default T = 2000
    # 1. Sample theta, alpha, beta via reparameterisation
    #    theta_s = mu_theta_s + sd_theta_s * eps,  eps ~ N(0,1)
    # 2. Forward through the likelihood: compute ELBO
    loss = -ELBO(model, guide, X)
    # 3. Backprop through reparameterisation → gradients w.r.t. all (mu_k, sd_k)
    loss.backward()
    # 4. Adam step (py-irt: lr=0.1, lr_decay=0.9999 exponential)
    adam.step()

# Output: point estimates from the guide
theta_hat = mu_theta
beta_hat  = mu_beta
alpha_hat = exp(mu_alpha)                              # LogNormal → exp of loc
```

ELBO decomposition, with the scaffold's mnemonic:

```text
ELBO =  E_q[ log p(X | θ, α, β) ]   -    KL( q(θ,α,β) || prior(θ,α,β) )
       \_________________________/       \________________________________/
       "do the params explain             "don't drift too far from
        the observed responses?"           the priors"
```

**TL;DR: gradient descent + KL regulariser.** Seconds on $S \times N = 10^4 \times 10^2$. Scales linearly. But —

:::{important}
**Known pathologies of mean-field VI** [Blei et al. 2017][^blei2017]:
- **Mode-seeking** — $\mathrm{KL}(q \| p)$ penalises $q$ mass where $p$ has none; $q$ collapses onto one mode of a multimodal posterior.
- **Variance underestimation** — $q$ is too compact; credible intervals are overconfident.
- **No posterior correlations** — mean-field forces $\mathrm{Cov}_q(\theta_s, \beta_n) = 0$. But in IRT, raising $\theta_s$ is *equivalent* to lowering $\beta_n$ under the likelihood $\sigma(\theta - \beta)$ — the posterior has a correlation ridge. Mean-field axis-aligns and loses it.

Evidence this bites IRT specifically: [Natesan et al. 2016][^natesan2016] find VB ability-SE = 1.02 vs MCMC = 0.47 for 2PL.
:::

### 3.3.2 NUTS — full-Bayesian HMC

When you need honest intervals — especially in the **subject-poor regime** we care about — step up to NUTS (No-U-Turn Sampler), an adaptive Hamiltonian Monte Carlo. No functional-form approximation; output is direct samples from the posterior.

**Hamiltonian picture.** Treat latents $q = (\theta, \alpha, \beta)$ as position. Add auxiliary **momentum** $p \sim \mathcal{N}(0, M)$. Hamiltonian:

$$H(q, p) = \underbrace{-\log \pi(q \mid X)}_{\text{potential }U(q)} + \underbrace{\tfrac{1}{2} p^\top M^{-1} p}_{\text{kinetic }K(p)}.$$

The stationary distribution of Hamiltonian dynamics is $\exp(-H)$ — marginalising $p$ gives back the target posterior $\pi(q\mid X)$. So simulating the physics (via **leapfrog** integration for reversibility) generates samples from the posterior.

**NUTS's clever bit** [Hoffman & Gelman 2014][^nuts2014]: instead of fixing the trajectory length $L$ by hand (standard HMC's failure mode), **build a balanced binary tree** by doubling: at depth $j$ simulate $2^j$ leapfrog steps, in a random direction. Stop at a **U-turn** — when the trajectory starts curving back on itself:

$$(q^+ - q^-) \cdot p^- &lt; 0 \quad \text{OR} \quad (q^+ - q^-) \cdot p^+ &lt; 0.$$

Step size $\varepsilon$ is adapted during warmup via **dual averaging** to hit target acceptance 0.8.

**Pseudocode**:

```text
# --- NUTS warmup + sampling ---
for t in range(T_warmup):                           # e.g. 1000
    p  = sample N(0, M)                             # fresh momentum
    build binary tree from (q, p), doubling
        direction random, until U-turn / divergence
    q  = sample uniformly from tree (slice sampling)
    update ε via dual averaging   → target accept 0.8
    (optionally adapt M from running cov)

for s in range(S_samples):                          # e.g. 1000
    (same tree-building, ε and M frozen)
    store q^(s)

# Output: posterior samples {q^(s)} = {theta^(s), alpha^(s), beta^(s)}
# Point estimate: posterior mean = (1/S) Σ q^(s)
# Interval:       posterior quantile or HDI
```

**Diagnostics** you must check:

- **$\hat R$ (Gelman–Rubin)**: compares within- vs between-chain variance. Want $\hat R &lt; 1.01$.
- **ESS (effective sample size)** after autocorrelation. Want $&gt;$ few hundred per quantity of interest.
- **Divergent transitions**: signals step size too large for a funnel — reparameterise (centered → non-centered).

**When to use NUTS over VI**: small $S$ (subject-poor), when you need correct intervals, or when identifiability is suspect (β³ has known sign-flip symmetry, §3.3.3). **Cost**: minutes to hours, vs VI's seconds. **py-irt has a `fit_MCMC` method** but it's not wired into the CLI — use NumPyro / PyMC directly.

### 3.3.3 Hierarchy-SVI — the β³-IRT special

β³-IRT has a **non-identifiability**: flipping the sign of $a_n$ and swapping how $\theta$ and $\delta$ enter the likelihood gives the same data likelihood. Joint SVI can drift into the mirror mode. [Chen et al. 2019][^b3irt2019] fix this by **alternating**: optimise local variables $(\theta, \delta)$ many steps, then take one step on global $a$. This lets local geometry stabilise *given* $a$ before $a$ moves.

**Two ELBOs**, one local, one global:
$$\mathcal{L}_{\text{local}} = \sum_{s,n} \mathbb{E}_q[\log p(X_{s,n} \mid \theta_s, \delta_n)] - \sum_s \mathrm{KL}(q(\theta_s)\|p(\theta_s)) - \sum_n \mathrm{KL}(q(\delta_n)\|p(\delta_n))$$
$$\mathcal{L}_{\text{global}} = \sum_{s,n} \mathbb{E}_q[\log p(X_{s,n} \mid a_n)] - \sum_n \mathrm{KL}(q(a_n)\|p(a_n))$$

**Algorithm**:

```text
# --- Hierarchy-SVI (Chen et al. 2019, Alg. 1) ---
for epoch in range(T):
    # Local phase: freeze a, update (theta, delta) for `local_iter` steps
    freeze(a_loc, a_scale)
    for _ in range(local_iter):                     # repo hardcoded to 10
        svi.step(data, loss=-L_local)
    # Global phase: freeze (theta, delta), take one step on a
    unfreeze(a_loc, a_scale); freeze(theta/delta params)
    svi.step(data, loss=-L_global)
```

This is exactly what [`alpasim_metric/ranking_algorithms/beta3_irt.py:197-223`](../../alpasim_metric/ranking_algorithms/beta3_irt.py#L197-L223) implements via `requires_grad` toggling.

### 3.3.4 Non-parametric IRT — no inference, only ranking

For Mokken-style NIRT the "inference" is just counting: rank subjects by $X_+^{(s)}$; compute $H$ from the response matrix; if $H_i &lt; 0.3$ for any item, either drop it or abandon the unidimensionality assumption. For Ramsay, the "inference" is a bandwidth choice and a kernel evaluation. No ELBO, no gradients.

## 3.4 Uncertainty — credible and confidence intervals

A point estimate without an interval is not a ranking. Below are the five machines and when to use each.

### 3.4.1 Fisher information (MLE story)

For 2PL:
$$I_n(\theta \mid \alpha_n, \beta_n) = \alpha_n^2\, P_n(\theta)\,Q_n(\theta), \qquad Q_n = 1 - P_n.$$

Total test information is additive: $I(\theta) = \sum_n I_n(\theta)$. **Cramér–Rao**:
$$\mathrm{SE}(\hat\theta) \approx 1 / \sqrt{I(\theta)}.$$

Peak height is $\alpha_n^2 / 4$ at $\theta = \beta_n$. **Practical implication**: if your benchmark clusters items at $\beta \approx 0$ but you are evaluating a very strong subject ($\theta \gg 0$), the SE is huge — rank differences at the top are not significant.

### 3.4.2 Parametric bootstrap

```text
theta_hat, alpha_hat, beta_hat = fit_irt(X)          # any inference engine
boot = []
for b in range(B):                                   # B ~ 500-2000
    # simulate new response matrix from the fitted model
    X_b = bernoulli(sigma(alpha_hat * (theta_hat[:,None] - beta_hat)))
    boot.append(fit_irt(X_b).theta)
theta_ci = percentile(boot, [2.5, 97.5], axis=0)
```

Assumes the model is correct. Cheap when `fit_irt` is fast (MLE/MAP/SVI).

### 3.4.3 Non-parametric bootstrap over items — the Arena recipe

```text
boot = []
for b in range(B):                                   # Arena uses B=100; prefer B≥500
    idx   = randint(0, N, size=N)                    # resample items with replacement
    theta = fit_irt(X[:, idx]).theta
    boot.append(theta)
lo, hi = percentile(boot, [2.5, 97.5], axis=0)
```

**Model-agnostic**: trusts only that items are exchangeable. Resample **items** for "what if I had chosen different routes"; resample **subjects** for "what if I had a different model pool". This is [Chatbot Arena][^arena2024]'s pattern, applicable to any fitter.

### 3.4.4 Posterior credible intervals (NUTS)

Given samples $\{\theta^{(s)}, \alpha^{(s)}, \beta^{(s)}\}_{s=1}^S$:

- **Percentile CI**: `np.percentile(samples, [2.5, 97.5])`.
- **HDI (highest density interval)**: narrowest interval holding 95% mass; `arviz.hdi(samples, 0.95)`. Preferred when posterior is skewed — common for $\theta$ at the tails where Fisher information is low.

### 3.4.5 Laplace approximation

If you already have a MAP $\hat\phi$, build the Hessian and invert:
$$\Sigma \approx \big[-\nabla^2 \log p(\phi \mid X)\big]^{-1}\Big|_{\hat\phi}, \qquad \mathrm{CI}(\phi_k) = \hat\phi_k \pm 1.96 \sqrt{\Sigma_{kk}}.$$

Good when the posterior is unimodal and near-Gaussian. Fails at the edges of $\theta$ and for low-info items.

### 3.4.6 Rank CIs — the metabench / Arena bar plot

Rank is a discrete function of $\theta$. Given *any* set of replicates (bootstrap or posterior):

```text
thetas = stack(boot)                                  # shape S × N_models
ranks  = argsort(-thetas, axis=1).argsort(axis=1) + 1 # shape S × N_models
rank_ci = percentile(ranks, [2.5, 97.5], axis=0)      # per model
P_top_k = (ranks &lt;= k).mean(axis=0)                   # prob model i is top-k
```

Arena's "statistically tied" is exactly the condition "rank CIs overlap".

### 3.4.7 Recipe table

| Inference | Parameter CI | Rank CI |
|---|---|---|
| MLE | Fisher / CRLB; parametric bootstrap | non-param bootstrap over items → rank quantiles |
| MAP | Laplace ($H^{-1}$ at MAP) | parametric bootstrap → rank quantiles |
| SVI (mean-field) | percentile of variational samples (optimistic!) | sample $\theta^{(s)} \sim q$, rank, quantile |
| NUTS | percentile or HDI of posterior | rank every draw, per-model quantiles + $P(\mathrm{rank} \le k)$ |

**Default for an IRT-for-LLM paper**: NUTS posterior + HDI for $\theta$ + rank-quantile bars. Fall back to non-parametric item bootstrap ($B \ge 500$) if NUTS is too slow.

## 3.5 Applied to AlpaSim / navhard

Our regime: $S \approx 20$–50, $N = 225$ routes (900 after expansion), continuous scores in $[0,1]$. Left branch of the [decision tree](02_ranking.md#choosing-a-method--decision-tree). Concrete recommendations:

1. **Ranking backbone**: β³-IRT on native continuous scores (no binarisation, no threshold sensitivity). Matches the Kashyap meeting's "must look deeper" TODO.
2. **Sanity anchor**: 1PL / Rasch on binarised scores, fit with **NUTS** (not mean-field), to get an honest reference ranking with credible intervals.
3. **Mokken $H$ as a scale-quality gate**: if $H &lt; 0.4$, unidimensionality is suspect and the single-θ story is weak — flag before reporting rankings.
4. **Intervals**: NUTS posterior HDIs on $\theta$; non-parametric bootstrap over items for a model-agnostic cross-check (Arena pattern).
5. **Stability probe**: follow the Kashyap meeting's open questions — "how variable is ranking across optimisations? How important is init?" — by reporting seed spread *alongside* the posterior intervals. If seed spread exceeds posterior width, the optimisation is the dominant source of noise, not the data.

## 3.6 Conclusions

:::{important}
- **1PL is the right default** in subject-poor regimes — fewer knobs, more stable, compatible with 2PL as a nested model.
- **2PL adds discrimination** at the cost of sample-size demand; LogNormal prior on $\alpha$ keeps slopes positive.
- **β³-IRT is the native model for continuous (0,1) responses** — no binarisation threshold, richer ICC family, negative $a_n$ flags noisy items.
- **Non-parametric IRT (Mokken + Ramsay)** buys assumption-checking and rank-by-sum-score without any functional-form commitment; the Python ecosystem is a gap worth filling.
- **Mean-field VI is fast but biased** — underestimates variance, loses the θ–β correlation ridge, should not be the only fitter reported.
- **NUTS is the honest ground truth** at our scale (small $S$): minutes of compute, correct intervals, identifiability diagnostics for free.
- **Hierarchy-SVI** is specifically the fix for β³'s sign-flip non-identifiability — not a general-purpose inference scheme.
- **Report intervals, not point estimates** — Fisher / bootstrap / HDI / Laplace / rank CIs are all cheap; micro-benchmark papers that ship point-only rankings [^microbench2025] are not reproducible in any honest sense.
:::

## References

[^pyirt2019]: Lalor, J. P., Wu, H. & Yu, H. (2019). Learning latent parameters without human response patterns. *EMNLP*. [`nd-ball/py-irt`](https://github.com/nd-ball/py-irt).
[^b3irt2019]: Chen, Y., Prudencio, R., Diethe, T. & Flach, P. (2019). β³-IRT: A new item response model and its applications. *AISTATS*. [arXiv:1903.04016](https://arxiv.org/abs/1903.04016). Code: [`yc14600/beta3_IRT`](https://github.com/yc14600/beta3_IRT).
[^blei2017]: Blei, D. M., Kucukelbir, A. & McAuliffe, J. D. (2017). Variational inference: A review for statisticians. *JASA*, 112. [arXiv:1601.00670](https://arxiv.org/abs/1601.00670).
[^nuts2014]: Hoffman, M. D. & Gelman, A. (2014). The No-U-Turn Sampler. *JMLR*, 15. [arXiv:1111.4246](https://arxiv.org/abs/1111.4246).
[^natesan2016]: Natesan, P., Nandakumar, R., Minka, T. & Rubright, J. D. (2016). Bayesian prior choice in IRT estimation using MCMC and variational Bayes. *Frontiers in Psychology*, 7. [link](https://www.frontiersin.org/articles/10.3389/fpsyg.2016.01422/full).
[^ramsay1991]: Ramsay, J. O. (1991). Kernel smoothing approaches to nonparametric item characteristic curve estimation. *Psychometrika*, 56.
[^sijtsma2002]: Sijtsma, K. & Molenaar, I. W. (2002). *Introduction to Nonparametric Item Response Theory*. Sage.
[^schroeders2025]: Schroeders, U. & Gnambs, T. (2025). Sample size requirements for unidimensional IRT models. *AMPPS*.
[^arena2024]: Chiang, W.-L. et al. (2024). Chatbot Arena: An open platform for evaluating LLMs by human preference. *ICML*. [arXiv:2403.04132](https://arxiv.org/abs/2403.04132).
[^microbench2025]: Madaan, L. et al. (2025). How Reliable is Language Model Micro-Benchmarking? [arXiv:2510.08730](https://arxiv.org/abs/2510.08730).
