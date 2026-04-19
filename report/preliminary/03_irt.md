# IRT: Maths and Inference - a Tutorial

Goal: a complete working picture of Item Response Theory without prior background. We cover four variants (**1PL**, **2PL**, **$\beta^3$-IRT**, **non-parametric IRT**), two fitting algorithms (**mean-field VI, NUTS**), and how to put **error bars** on the ranking.

References: [nd-ball/py-irt](https://github.com/nd-ball/py-irt), [yc14600/beta3_IRT](https://github.com/yc14600/beta3_IRT).

**Context for this note.** We are building a benchmark-evaluation layer on top of NAVSIMv2 (an open-loop autonomous-driving planner benchmark). The per-scene score produced by NAVSIMv2 is called **EPDMS** and lives in $[0, 1]$ (higher = better). **navhard** is the hard subset of NAVSIMv2 scenes. In the language below: a *subject* is a driving planner we evaluate; an *item* is a scene/route in navhard; the response $X_{s,n}$ is the planner's EPDMS on that scene. We want a defensible ranking of planners, with error bars - IRT is the tool we are evaluating for that job. Section numbering (§3.x) is retained from the parent document; nothing outside this note is required to follow it.

## 3.1 Setup

- Response matrix $X$ of shape $S \times N$.
  - $S$ = number of **subjects** (submissions / planners).
  - $N$ = number of **items** (scenes / routes).
  - $X_{s,n}$ = score of subject $s$ on item $n$. Binary for 1PL/2PL; continuous in $[0,1]$ for $\beta^3$.
- We want: a ranking of **subjects** by ability and of **items** by difficulty.
- Models differ in how many hidden numbers they use:

| Symbol | Name | Per | Means | Used by |
|---|---|---|---|---|
| $\theta_s$ | ability | subject | how good subject $s$ is | all |
| $\beta_n$ | difficulty | item | how hard item $n$ is | 1PL, 2PL, $\beta^3$ |
| $\alpha_n$ | discrimination | item | how sharply item $n$ separates strong from weak | 2PL, $\beta^3$ only |

1PL has two (ability, difficulty); 2PL and $\beta^3$ add discrimination; non-parametric IRT uses only the sum score.

## 3.2 The models

**What we want is the posterior** $p(\theta, \beta, \alpha \mid X)$. A point estimate of $\theta$ alone is not enough - the ranking is a function of uncertain latents, so we need a *distribution* over them to get error bars, rank CIs, and "model $i$ beats model $j$" probabilities. Concretely:

- posterior **mean** $\mathbb{E}[\theta_s \mid X]$ $\to$ the ranking score;
- posterior **spread** (quantile, HDI) $\to$ the error bar on that score;
- posterior **samples** $\to$ rank-CI and $P(\mathrm{rank} \le k)$ by per-draw argsort (§3.4.6).

Each model specifies the two ingredients that *define* the posterior via Bayes' rule:

- **Likelihood** $p(X \mid \theta, \beta, \alpha)$ - the data-generating story;
- **Priors** $p(\theta), p(\beta), p(\alpha)$ - before-data beliefs; also fixes scale/support (e.g. $\alpha > 0$).

**Vague vs hierarchical priors.** All models in this section use **vague (flat) priors** - hyperparameters are hard-coded, e.g. $\theta_s \sim \mathcal{N}(0, 1)$. A **hierarchical prior** instead learns those hyperparameters from data: $\theta_s \sim \mathcal{N}(\mu_\theta, \sigma_\theta)$ with $\mu_\theta, \sigma_\theta$ themselves drawn from priors. This is what `py-irt`'s `hierarchical` model does [^pyirt2019] - the population mean/variance of ability is inferred, not fixed. Useful when subjects come from a structured population.

The posterior itself is intractable (non-conjugate, high-dimensional), so §3.3 introduces two machines to reach it: **SVI** approximates it with a tractable family $q_\phi$ - the **guide** - tuned by ELBO maximisation; **NUTS** draws exact samples and needs no guide.

### 3.2.1 1-parameter logistic (1PL)

**Likelihood.** A subject passes if its ability beats the item's difficulty:

$$P(X_{s,n} = 1 \mid \theta_s, \beta_n) \;=\; \sigma(\theta_s - \beta_n), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.$$

**Priors** (Normal latents):

$$\theta_s \sim \mathcal{N}(0,\,1), \qquad \beta_n \sim \mathcal{N}(0,\,\sigma_\beta).$$

**Guide** (mean-field - independent Normal factors):

$$q(\theta, \beta) \;=\; \prod_s \mathcal{N}(\mu_{\theta,s}, \sigma_{\theta,s}) \;\cdot\; \prod_n \mathcal{N}(\mu_{\beta,n}, \sigma_{\beta,n}).$$

**Output**: $\hat\theta_s = \mu_{\theta,s}$, $\hat\beta_n = \mu_{\beta,n}$.

**Use when**: $S$ is small (tens). Fewer parameters, more stable [^schroeders2025].

### 3.2.2 2-parameter logistic (2PL)

Each item now has its own slope $\alpha_n$: steep = sharply discriminating, flat = uninformative.

**Likelihood.**

$$P(X_{s,n} = 1 \mid \theta_s, \alpha_n, \beta_n) \;=\; \sigma\!\big(\alpha_n (\theta_s - \beta_n)\big).$$

**Priors** (LogNormal on $\alpha$ to keep it positive):

$$\theta_s \sim \mathcal{N}(0,\,1), \qquad \beta_n \sim \mathcal{N}(0,\,\sigma_\beta), \qquad \alpha_n \sim \mathrm{LogNormal}(0,\,\sigma_\alpha).$$

**Guide** (mean-field):

$$q(\theta, \beta, \alpha) \;=\; \prod_k \mathcal{N}(\mu_k, \sigma_k) \qquad \text{(LogNormal factor for }\alpha\text{)}.$$

**Output**: $\hat\theta_s = \mu_{\theta,s}$, $\hat\beta_n = \mu_{\beta,n}$, $\hat\alpha_n = \exp(\mu_{\alpha,n})$.

:::{tip}
**Why LogNormal on $\alpha$?** Negative slope would mean strong subjects do worse - breaks the IRT story. LogNormal lives on $(0, \infty)$.
:::

**Use when**: $S$ in the hundreds. Default in [py-irt][^pyirt2019]. **3PL** adds a guessing floor $c_n$: $P = c_n + (1-c_n)\,\sigma(\alpha_n(\theta - \beta))$ - multiple-choice only.

### 3.2.3 $\beta^3$-IRT (continuous responses)

**Motivation.** EPDMS scores live in $[0, 1]$, not $\{0, 1\}$, so 1PL/2PL do not apply directly. Binarising at some threshold $\tau$ makes the ranking depend on $\tau$ (empirically, deltas of up to 50 positions between threshold choices). $\beta^3$-IRT [^b3irt2019] models the continuous response directly with a Beta likelihood. Latents $\theta, \beta$ live on the same $(0, 1)$ scale as the response; $\alpha$ is a power-exponent.

**Likelihood** (Eq. 3 of the paper):

$$X_{s,n} \sim \mathrm{Beta}(p_{s,n},\, q_{s,n}), \qquad p_{s,n} = \left(\frac{\theta_s}{\beta_n}\right)^{\alpha_n}, \qquad q_{s,n} = \left(\frac{1 - \theta_s}{1 - \beta_n}\right)^{\alpha_n}.$$

Expected response (Eq. 4):

$$\mathbb{E}[X_{s,n}] \;=\; \sigma\!\big(\alpha_n (\mathrm{logit}(\theta_s) - \mathrm{logit}(\beta_n))\big).$$

**Priors**:

$$\theta_s \sim \mathrm{Beta}(1, 1), \qquad \beta_n \sim \mathrm{Beta}\!\left(\sum_s (1 - X_{s,n}),\; \sum_s X_{s,n}\right), \qquad \alpha_n \sim \mathcal{N}(1,\, \sigma_\alpha).$$

Data-informed prior on $\beta$: an item everyone fails starts near 1 (hard); one everyone passes starts near 0 (easy). This is a notable departure from the typical uninformative-prior recipe and is what the original paper recommends.

**Guide** (logit-Normal keeps $\theta, \beta \in (0, 1)$ and enables reparameterisation):

$$q(\theta_s) = \sigma\!\big(\mathcal{N}(\mu_{\theta,s}, \sigma_{\theta,s})\big), \quad q(\beta_n) = \sigma\!\big(\mathcal{N}(\mu_{\beta,n}, \sigma_{\beta,n})\big), \quad q(\alpha_n) = \mathcal{N}(\mu_{\alpha,n}, \sigma_{\alpha,n}).$$

**Output**: $\hat\theta_s = \sigma(\mu_{\theta,s})$, $\hat\beta_n = \sigma(\mu_{\beta,n})$, $\hat\alpha_n = \mu_{\alpha,n}$.

The **Item Characteristic Curve (ICC)** is $\theta \mapsto \mathbb{E}[X_{s,n} \mid \theta]$ at fixed item $n$. In 2PL it is always a sigmoid (slope $\alpha_n$, midpoint $\beta_n$); $\beta^3$-IRT admits a richer family of shapes:

| $\alpha_n$ | ICC shape | Meaning |
|---|---|---|
| $\alpha_n > 1$ | sigmoid | standard discriminating item |
| $\alpha_n = 1$ | parabola, vertex at 0.5 | medium discrimination |
| $0 < \alpha_n < 1$ | anti-sigmoid | weak discrimination |
| $\alpha_n < 0$ | **mirrored** | **flags noisy / mis-labelled items** |

### 3.2.4 Non-parametric IRT: the Mokken $H$ diagnostic

**Context.** Non-parametric IRT (NIRT) is a 1970s-90s research program that drops the logistic/Beta link and keeps only monotonicity. As a *ranking* method it offers little beyond "add up the scores," and modern flexible-ICC work uses $\beta^3$-IRT or GP-IRT instead of Ramsay's 1991 kernel smoother. The Python ecosystem reflects this: `py-irt` and `girth` are parametric-only, and there is no mainstream NIRT package.

**What NIRT does give you that parametric IRT doesn't:** a standard test of whether the "one latent $\theta$ drives all responses" assumption - which every parametric IRT model makes - actually holds. That test is the **Loevinger-Mokken $H$ coefficient**, and it is worth keeping even if nothing else from NIRT is.

**Mokken (1971) - monotone homogeneity.** Assume:

1. One latent $\theta$ drives all responses.
2. Given $\theta$, item responses are independent.
3. $P_n(\theta)$ is non-decreasing in $\theta$ for every $n$.

Under (1)-(3), raw sum score $X_+^{(s)} = \sum_n X_{s,n}$ is a sufficient ordering of subjects - so if the assumptions hold, the full parametric machinery is not strictly needed to *rank*. The practical value is the converse: if sum-score ordering and 1PL $\hat\theta$ ordering disagree badly, one of the assumptions is violated.

**The $H$ coefficients** quantify how close the data is to a Guttman-scalable pattern (strong, weak alike always failing hard items; strong always passing easy ones):

$$H_{ij} = \frac{\mathrm{Cov}(X_i, X_j)}{\mathrm{Cov}(X_i, X_j)_{\max}}, \qquad H_i = \frac{\sum_{j \ne i} \mathrm{Cov}(X_i, X_j)}{\sum_{j \ne i} \mathrm{Cov}(X_i, X_j)_{\max}}, \qquad H = \frac{\sum_{i<j} \mathrm{Cov}(X_i, X_j)}{\sum_{i<j} \mathrm{Cov}(X_i, X_j)_{\max}}.$$

$\mathrm{Cov}_{\max}$ is the largest covariance compatible with the marginals (attained by a perfect Guttman pattern). Rules of thumb [^sijtsma2002]:

| $H$ | Quality |
|---|---|
| $< 0.3$ | not a scale |
| $[0.3, 0.4)$ | weak |
| $[0.4, 0.5)$ | medium |
| $\ge 0.5$ | strong |

Item-level $H_i < 0.3$ flags a bad item (not driven by $\theta$, e.g. noisy or measuring something else); scale-level $H < 0.3$ flags a bad *benchmark* (multi-dimensional, no single ability to estimate). Rolling $H$ from scratch is ~20 lines.

## 3.3 Fitting algorithms

Same latents, same priors - two ways to actually fit them.

### 3.3.1 Mean-field VI (SVI) - fast, biased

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
**Three failure modes of mean-field VI** [^blei2017]:
- **Mode-seeking**: $q$ collapses onto one mode.
- **Variance underestimation**: credible intervals are overconfident.
- **No posterior correlations**: mean-field forces $\mathrm{Cov}_q(\theta_s, \beta_n) = 0$, but in IRT raising $\theta_s$ is *equivalent* to lowering $\beta_n$ - the true posterior has a ridge. Mean-field loses it.

Evidence on IRT: [Natesan et al. 2016][^natesan2016] - VB ability-SE = 1.02 vs MCMC = 0.47 on 2PL.
:::

### 3.3.2 NUTS - slow, honest

**Idea.** Instead of approximating the posterior with a simple $q$, *draw samples* from it. Given enough samples, any summary (mean, quantile, rank) is just an empirical average - no closed form required.

**One-paragraph mental model.** Hamiltonian Monte Carlo (HMC) treats the negative log-posterior as a potential energy landscape; the sampler is a particle that gets kicked by random momentum and rolls through the landscape. Each stopping point is a posterior sample. Long trajectories mix well but waste compute; short ones get stuck. **NUTS** [^nuts2014] removes the tuning knob: it keeps extending the trajectory until it curves back on itself (a "U-turn"), then stops.

```python
# Warmup:   auto-tune step-size eps and mass matrix M   (e.g. 1000 steps)
# Sampling: eps, M frozen; produce S draws              (e.g. 1000 draws)
# Each draw is one (theta, beta, alpha) sample from p(. | X).
```

Posterior mean $\to$ point estimate. Posterior quantile / HDI $\to$ credible interval. Ranks are computed per-draw, so rank uncertainty comes for free.

**Sanity checks**: $\hat R < 1.01$ (chains agree), ESS of a few hundred per latent (samples are not autocorrelated to death), zero divergences (no pathological geometry).

**Use over VI when**: small $S$; you need correct intervals; identifiability is suspect ($\beta^3$'s sign-flip, §3.3.3).

**Where to find it**: NumPyro or PyMC. `py-irt` has `fit_MCMC` but it is not exposed in its CLI.

### 3.3.3 Hierarchy-SVI (the $\beta^3$-IRT special)

:::{warning}
The name is misleading: "hierarchical SVI" here is an **optimisation schedule**, not a hierarchical *prior* (§3.2's vague-vs-hierarchical box). Same flat priors as everyone else; only the ELBO update order changes.
:::

$\beta^3$-IRT has a **non-identifiability**: flipping the sign of $\alpha_n$ and reflecting the $\theta$/$\beta$ relationship gives the same likelihood. Joint SVI can drift into the mirror mode. Fix [^b3irt2019]: alternate between updating the local latents $(\theta, \beta)$ and the global $\alpha$ (a block-coordinate-ascent trick, borrowed from the global/local split in amortised VI).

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

### 3.3.4 Non-parametric IRT - no fitting

Rank subjects by $X_+^{(s)}$. Compute $H$. If $H_i < 0.3$ for any item, drop it or abandon unidimensionality.

## 3.4 Intervals

Six machines for putting error bars on $\hat\theta$; pick one that matches your fitter.

### 3.4.1 Fisher information (MLE story)

For 2PL:

$$I_n(\theta \mid \alpha_n, \beta_n) \;=\; \alpha_n^2 \, P_n(\theta)\,(1 - P_n(\theta)), \qquad I(\theta) = \sum_n I_n(\theta), \qquad \mathrm{SE}(\hat\theta) \approx \frac{1}{\sqrt{I(\theta)}}.$$

If items cluster at $\beta \approx 0$ but you evaluate a very strong subject ($\theta \gg 0$), $I(\theta)$ is small - SE blows up; rank differences at the top are not significant.

### 3.4.2 Parametric bootstrap

```python
theta_hat, beta_hat, alpha_hat = fit_irt(X)     # fit once

for b in range(B):                              # B = 500 ... 2000
    X_b        = Bernoulli( sigmoid( alpha_hat * (theta_hat[:, None] - beta_hat) ) )
    theta_b[b] = fit_irt(X_b).theta

CI_theta = percentile( theta_b, [2.5, 97.5] )
```

Trusts the model. Cheap when `fit_irt` is fast.

### 3.4.3 Non-parametric bootstrap over items (Arena recipe)

```python
for b in range(B):                              # prefer B >= 500; Chatbot Arena uses 100
    idx        = randint(0, N, size=N)          # resample items with replacement
    theta_b[b] = fit_irt( X[:, idx] ).theta

CI_theta = percentile( theta_b, [2.5, 97.5] )
```

**Model-agnostic.** Resample **items** for "what if the benchmark had different routes"; resample **subjects** for "what if the model pool were different". This is the recipe used by LMSYS Chatbot Arena for their LLM leaderboard confidence intervals [^arena2024].

### 3.4.4 Posterior credible intervals (NUTS)

Given samples $\{(\theta^{(s)}, \beta^{(s)}, \alpha^{(s)})\}$:

- **Percentile CI**: `np.percentile(samples, [2.5, 97.5])`.
- **HDI**: narrowest interval holding 95% mass (`arviz.hdi`). Preferred when the posterior is skewed.

### 3.4.5 Laplace approximation

Around a MAP point $\hat\phi$:

$$\Sigma \;\approx\; \big[-\nabla^2 \log p(\phi \mid X)\big]^{-1}\Big|_{\phi = \hat\phi}, \qquad \mathrm{CI}(\phi_k) \;=\; \hat\phi_k \pm 1.96\,\sqrt{\Sigma_{kk}}.$$

Good when the posterior is unimodal and near-Gaussian. Fails in the tails.

### 3.4.6 Rank CIs

Given any replicates (bootstrap or posterior):

```python
thetas  = stack(replicates)                     # shape (B, n_models)
ranks   = argsort(-thetas, axis=1).argsort(axis=1) + 1
rank_CI = percentile(ranks, [2.5, 97.5], axis=0)
P_top_k = mean(ranks <= k, axis=0)              # prob model i is top-k
```

Arena's "statistically tied" = rank CIs overlap.

### 3.4.7 Recipe table

| Fitter | Parameter CI | Rank CI |
|---|---|---|
| MLE | Fisher / CRLB; parametric bootstrap | bootstrap over items $\to$ rank quantiles |
| MAP | Laplace ($H^{-1}$ at MAP) | parametric bootstrap $\to$ rank quantiles |
| Mean-field VI | percentile of variational samples (optimistic!) | sample $\theta^{(b)} \sim q$, rank, quantile |
| NUTS | percentile or HDI of posterior | rank every draw; also $P(\mathrm{rank} \le k)$ |

**Default for a paper**: NUTS posterior + HDI on $\theta$ + rank-quantile bars. Fall back to non-parametric item bootstrap ($B \ge 500$) if NUTS is too slow.

## 3.5 Applied to our benchmark (navhard)

Regime: $S \approx 20$-$50$ planners, $N = 225$ navhard routes ($\sim 900$ after expansion to multiple variants per route), continuous EPDMS scores in $[0, 1]$.

1. **Ranking backbone**: $\beta^3$-IRT on native continuous scores.
2. **Sanity anchor**: 1PL on binarised scores, fitted with **NUTS** (not mean-field).
3. **Scale-quality gate**: compute Mokken $H$. If $H < 0.4$, flag unidimensionality.
4. **Intervals**: NUTS posterior HDIs on $\theta$, plus non-parametric bootstrap over items as a model-agnostic cross-check.
5. **Stability probe**: report seed spread alongside posterior intervals. If seed spread > posterior width, the optimiser is the dominant noise source.

## 3.6 Conclusions

:::{important}
- **1PL** is the right default in subject-poor regimes.
- **2PL** adds per-item discrimination at the cost of needing more subjects.
- **$\beta^3$-IRT** is the native model for continuous $(0, 1)$ responses; negative $\alpha_n$ flags noisy items.
- **Non-parametric IRT** is mostly historical as a ranking method, but its **Mokken $H$ coefficient** is the standard unidimensionality check for any IRT model - keep it as a diagnostic gate.
- **Mean-field VI** is fast but biased - underestimates variance, loses the $\theta$-$\beta$ correlation ridge; never the only fitter reported.
- **NUTS** is the honest ground truth at our scale: minutes of compute, correct intervals, identifiability diagnostics for free.
- **Hierarchy-SVI** is the specific fix for $\beta^3$'s sign-flip non-identifiability - not a general-purpose scheme.
- **Always report intervals.** Point-only rankings are not reproducible [^microbench2025].
:::

## References

[^pyirt2019]: Lalor, J. P., Wu, H. & Yu, H. (2019). Learning latent parameters without human response patterns. *EMNLP*. [`nd-ball/py-irt`](https://github.com/nd-ball/py-irt).
[^b3irt2019]: Chen, Y., Prudencio, R., Diethe, T. & Flach, P. (2019). $\beta^3$-IRT: A new item response model and its applications. *AISTATS*. [arXiv:1903.04016](https://arxiv.org/abs/1903.04016). Code: [`yc14600/beta3_IRT`](https://github.com/yc14600/beta3_IRT).
[^blei2017]: Blei, D. M., Kucukelbir, A. & McAuliffe, J. D. (2017). Variational inference: A review for statisticians. *JASA*, 112. [arXiv:1601.00670](https://arxiv.org/abs/1601.00670).
[^nuts2014]: Hoffman, M. D. & Gelman, A. (2014). The No-U-Turn Sampler. *JMLR*, 15. [arXiv:1111.4246](https://arxiv.org/abs/1111.4246).
[^natesan2016]: Natesan, P., Nandakumar, R., Minka, T. & Rubright, J. D. (2016). Bayesian prior choice in IRT estimation using MCMC and variational Bayes. *Frontiers in Psychology*, 7. [link](https://www.frontiersin.org/articles/10.3389/fpsyg.2016.01422/full).
[^ramsay1991]: Ramsay, J. O. (1991). Kernel smoothing approaches to nonparametric item characteristic curve estimation. *Psychometrika*, 56.
[^sijtsma2002]: Sijtsma, K. & Molenaar, I. W. (2002). *Introduction to Nonparametric Item Response Theory*. Sage.
[^schroeders2025]: Schroeders, U. & Gnambs, T. (2025). Sample size requirements for unidimensional IRT models. *AMPPS*.
[^arena2024]: Chiang, W.-L. et al. (2024). Chatbot Arena: An open platform for evaluating LLMs by human preference. *ICML*. [arXiv:2403.04132](https://arxiv.org/abs/2403.04132).
[^microbench2025]: Madaan, L. et al. (2025). How Reliable is Language Model Micro-Benchmarking? [arXiv:2510.08730](https://arxiv.org/abs/2510.08730).
