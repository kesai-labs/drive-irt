# IRT: Mathematical Models

```{include} ../_includes/abstracts/04_mathematical_models.md
:parser: myst_parser.sphinx_
```

## Overview

The starting point of IRT is a response matrix $X$ of shape $S \times N$, with $X_{s,n}$ the score subject $s$ obtained on item $n$. Every model in this section builds on that same picture, and only two axes separate them: (1) the latent parameters they model, and (2) the link function that ties those latents to the observed score. The two tables below lay out both axes side by side.

The latent parameters describe the underlying quantities that we try to fit from the response matrix:

| Symbol     | Name           | Per            | Means                                           | Used By        |
| ---------- | -------------- | -------------- | ----------------------------------------------- | -------------- |
| $\theta_s$ | Ability        | Subject        | How good subject $s$ is                         | All            |
| $\beta_n$  | Difficulty     | Item           | How hard item $n$ is                            | All            |
| $\alpha_n$ | Discrimination | Item           | How sharply item $n$ separates strong from weak | 2PL, $\beta^3$ |
| $\phi$     | Dispersion     | Global or item | How concentrated the Beta sits around its mean  | Beta           |

The noise model $p(X_{s,n} \mid \text{latents})$ links the latents to the responses:

| Model     | Response support | Noise model | Link to latents                                                                            |
| --------- | ---------------- | ----------- | ------------------------------------------------------------------------------------------ |
| 1PL       | $\{0, 1\}$       | Bernoulli   | $\sigma(\theta_s - \beta_n)$                                                               |
| 2PL       | $\{0, 1\}$       | Bernoulli   | $\sigma(\alpha_n (\theta_s - \beta_n))$                                                    |
| Beta      | $(0, 1)$         | Beta        | mean $\mu_{s,n} = \sigma(\theta_s - \beta_n)$, precision $\phi$                            |
| $\beta^3$ | $(0, 1)$         | Beta        | shape params $(\theta_s / \beta_n)^{\alpha_n}$ and $((1-\theta_s)/(1-\beta_n))^{\alpha_n}$ |


To fit the latents to the data, maximum likelihood is the obvious first try: pick the parameters that make the observed answers most probable. This approach, however, breaks on IRT. Take 1PL for example: a perfect scorer pushes $\hat\theta$ to infinity. Furthermore, shifting all $\theta$ and $\beta$ up by the same constant leaves the likelihood unchanged.

The Bayesian approach fixes this issue by providing prior distributions that the latents should respect. In particular, it treats the latents $(\theta, \beta, \alpha)$ as random variables and combines the likelihood with priors through Bayes' rule to find the posterior:

$$\underbrace{p(\theta, \beta, \alpha \mid X)}_{\text{posterior}} \;\propto\; \underbrace{p(X \mid \theta, \beta, \alpha)}_{\text{likelihood}} \cdot \underbrace{p(\theta)\, p(\beta)\, p(\alpha)}_{\text{prior}}.$$

The two right-hand factors pull in different directions. The likelihood pulls the latents toward whatever makes the observed scores most probable; the prior pulls them toward whatever was plausible before any data arrived, making the optimization a well-posed problem. Two types of priors show up in practice:

```{margin}
**Why hierarchical?** Three effects worth the extra parameters. (1) Sparse-data subjects shrink toward a group mean the data itself estimates, instead of toward a hand-picked $0$. (2) The prior strength $1/u_\theta$ self-calibrates from data, so no variance to guess. (3) $\mu_\theta, u_\theta$ themselves become quantities you can read off the posterior, useful when the population is what you care about.
```

| Family       | Idea                                                                                         | Example                                                                                                                                   |
| ------------ | -------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Vague        | Hyperparameters are fixed and deliberately wide; every latent stands on its own a priori     | $\theta_s \sim \mathcal{N}(0, 1)$, $\beta_n \sim \mathcal{N}(0, 10^3)$                                                                    |
| Hierarchical | Hyperparameters are themselves random variables; latents in the same group pool through them | $\theta_s \sim \mathcal{N}(\mu_\theta, 1/u_\theta)$, with $\mu_\theta \sim \mathcal{N}(0, 10^6)$ and $u_\theta \sim \mathrm{Gamma}(1, 1)$ |

Once we have a reasonable estimate of the posterior, the following quantities can be read off:

| Quantity | Definition                                                                                                         | Use                                                                                                                                                                                                       |
| -------- | ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Mean     | $\mathbb{E}[\theta_s \mid X]$                                                                                      | The scalar that orders subjects by ability                                                                                                                                                                |
| Spread   | Quantile range (e.g. 5th-95th percentile) or HDI (shortest interval covering a given mass, e.g. 90%)               | Error bar on $\hat\theta_s$                                                                                                                                                                               |
| Samples  | $T$ joint draws $\{\theta^{(t)}, \beta^{(t)}, \alpha^{(t)}\}_{t=1}^T$ from the posterior ($T \sim 10^3$ to $10^4$) | The samples give a distribution of rankings. Each draw orders subjects differently, so counting across draws answers questions like "how often is $s$ in the top $k$?" or "how often does $s$ beat $s'$?" |

## One-parameter logistic (1PL)

1PL is the original IRT model and the cleanest expression of the core idea: ability and difficulty live on the same axis, and the only thing that drives a response is which one is larger. Each subject gets a single ability $\theta_s$, each item a single difficulty $\beta_n$, and a subject passes if its ability beats the item's difficulty. With only two latents per cell, 1PL is also one of the most stable choices: fewer parameters means less to identify.

The likelihood is Bernoulli with a logistic link:

$$P(X_{s,n} = 1 \mid \theta_s, \beta_n) = \sigma(\theta_s - \beta_n), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.$$

A positive gap $\theta_s - \beta_n$ pushes the pass probability above $0.5$; a negative gap pushes it below.

Because the likelihood is Bernoulli, 1PL only accepts binary responses directly. Continuous scores in $[0, 1]$, such as EPDMS, need to be binarised at a threshold $\tau$ first, which adds a hyperparameter that has to be justified.

| Component             | 1PL                                                                                                                                                                                                           |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Vague priors          | $\theta_s \sim \mathcal{N}(0, 1)$<br>$\beta_n \sim \mathcal{N}(0, 10^3)$                                                                                                                                      |
| Hierarchical priors   | $\mu_\theta, \mu_\beta \sim \mathcal{N}(0, 10^6)$<br>$u_\theta, u_\beta \sim \mathrm{Gamma}(1, 1)$<br>$\theta_s \sim \mathcal{N}(\mu_\theta, 1/u_\theta)$<br>$\beta_n \sim \mathcal{N}(\mu_\beta, 1/u_\beta)$ |
| Point estimates       | $\hat\theta_s = \mu_{\theta,s}$<br>$\hat\beta_n = \mu_{\beta,n}$                                                                                                                                              |
| Posterior uncertainty | $\theta_s$: $\sigma_{\theta,s}$<br>$\beta_n$: $\sigma_{\beta,n}$                                                                                                                                              |
| Use when              | $S$ in the tens: fewer parameters, more stable {cite}`Schroeders2025AMPPS`                                                                                                                                    |

## Two-parameter logistic (2PL)

1PL gives every item the same slope. 2PL {cite}`Birnbaum1968Book` adds a per-item discrimination $\alpha_n$ that scales the ability-difficulty gap before the sigmoid:

$$P(X_{s,n} = 1 \mid \theta_s, \beta_n, \alpha_n) = \sigma\!\bigl(\alpha_n (\theta_s - \beta_n)\bigr).$$

```{margin}
**ICC.** The Item Characteristic Curve plots an item's predicted pass probability $P(X = 1 \mid \theta)$ against subject ability $\theta$. Difficulty $\beta_n$ shifts the curve left or right (it crosses $0.5$ at $\theta = \beta_n$); discrimination $\alpha_n$ sets its steepness at that crossing.
```

Larger $\alpha_n$ makes item $n$ more decisive (steeper ICC); smaller $\alpha_n$ makes it noisier. Discrimination must be positive (a strong subject should not pass less often than a weak one), so it is sampled in log space, which gives a LogNormal prior on $\alpha_n$ itself.

| Component             | 2PL                                                                                                                                                                                                                                                                                                                         |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Vague priors          | $\theta_s \sim \mathcal{N}(0, 1)$<br>$\beta_n \sim \mathcal{N}(0, 10^3)$<br>$\log \alpha_n \sim \mathcal{N}(0, 1)$                                                                                                                                                                                                          |
| Hierarchical priors   | $\mu_\theta, \mu_\beta, \mu_{\log \alpha} \sim \mathcal{N}(0, 10^6)$<br>$u_\theta, u_\beta, u_{\log \alpha} \sim \mathrm{Gamma}(1, 1)$<br>$\theta_s \sim \mathcal{N}(\mu_\theta, 1/u_\theta)$<br>$\beta_n \sim \mathcal{N}(\mu_\beta, 1/u_\beta)$<br>$\log \alpha_n \sim \mathcal{N}(\mu_{\log \alpha}, 1/u_{\log \alpha})$ |
| Point estimates       | $\hat\theta_s = \mu_{\theta,s}$<br>$\hat\beta_n = \mu_{\beta,n}$<br>$\hat \alpha_n = \exp(\mu_{\log \alpha, n})$                                                                                                                                                                                                            |
| Posterior uncertainty | $\theta_s$: $\sigma_{\theta,s}$<br>$\beta_n$: $\sigma_{\beta,n}$<br>$\alpha_n$ (delta method): $\hat \alpha_n \cdot \sigma_{\log \alpha, n}$                                                                                                                                                                                |
| Use when              | items are heterogeneous in how cleanly they separate strong from weak subjects, and $S$ is large enough to identify a per-item slope (typically $S$ in the low hundreds)                                                                                                                                                    |

## Beta-IRT

Beta-IRT {cite}`Noel2007APM` is the smallest change to 1PL that lets the response stay continuous. The latent geometry is identical: ability minus difficulty through a sigmoid sets the expected score, and only the noise model swaps. The Bernoulli on a binary outcome is replaced with a Beta on $X_{s,n}$ itself, so partial credit lands somewhere in $(0, 1)$ instead of being squeezed through a threshold.

```{margin}
**Beta refresher.** Think of a Bernoulli with unknown success rate $x$. The Beta $\mathrm{Beta}(x; a, b) \propto x^{a-1}(1 - x)^{b-1}$ on $(0, 1)$, $a, b > 0$, is the probability density over $x$ after observing $a$ pseudo-successes and $b$ pseudo-failures. Mean $a/(a+b)$ is the empirical rate; total $a + b$ is the strength of evidence (large gives a sharp peak, small a wide spread).
```

$$X_{s,n} \sim \mathrm{Beta}\bigl(\mu_{s,n}\, \phi,\; (1 - \mu_{s,n})\, \phi\bigr), \qquad \mu_{s,n} = \sigma(\theta_s - \beta_n).$$

The Beta's mean is exactly the 1PL probability $\sigma(\theta_s - \beta_n)$, so able subjects on easy items still pull the predicted score toward 1 and weak subjects on hard items pull it toward 0. The precision $\phi > 0$ controls how tightly draws cluster around that mean: large $\phi$ gives a sharp peak, small $\phi$ gives a spread-out distribution that can even become bimodal at $\phi < 1$ when $\mu$ is interior. $\phi$ is sampled in log space and may be a single global scalar or a per-item vector $\phi_n$ when route-specific dispersion matters (e.g. zero-inflated routes get their own $\phi_n$ rather than dragging the global precision down).

The expected response is

$$\mathbb{E}[X_{s,n}] = \sigma(\theta_s - \beta_n),$$

the same sigmoid as 1PL, so identifiability and prior choices on $(\theta, \beta)$ behave exactly as in 1PL:

| Component             | Beta-IRT                                                                                                                                                                                                                                                                                                    |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Vague priors          | $\theta_s \sim \mathcal{N}(0, 1)$<br>$\beta_n \sim \mathcal{N}(0, 10^3)$<br>$\log \phi \sim \mathcal{N}(0, 1)$ (global) or $\log \phi_n \sim \mathcal{N}(0, 1)$ iid (per-item)                                                                                                                              |
| Hierarchical priors   | $\mu_\theta, \mu_\beta \sim \mathcal{N}(0, 10^6)$<br>$u_\theta, u_\beta \sim \mathrm{Gamma}(1, 1)$<br>$\theta_s \sim \mathcal{N}(\mu_\theta, 1/u_\theta)$<br>$\beta_n \sim \mathcal{N}(\mu_\beta, 1/u_\beta)$<br>$\log \phi \sim \mathcal{N}(0, 1)$ (no hyperprior on the precision in either prior family) |
| Point estimates       | $\hat\theta_s = \mu_{\theta,s}$<br>$\hat\beta_n = \mu_{\beta,n}$<br>$\hat\phi = \exp(\mu_{\log\phi})$                                                                                                                                                                                                       |
| Posterior uncertainty | $\theta_s$: $\sigma_{\theta,s}$<br>$\beta_n$: $\sigma_{\beta,n}$<br>$\phi$ (delta method): $\hat\phi \cdot \sigma_{\log\phi}$                                                                                                                                                                               |
| Use when              | continuous responses in $(0, 1)$ where 1PL-style ordering captures the signal and per-item curvature (the $\beta^3$ exponent) is not needed                                                                                                                                                                 |

## $\beta^3$-IRT

$\beta^3$-IRT {cite}`Chen2019AISTATS` takes a different route to a continuous IRT than Beta-IRT does. Where Beta-IRT keeps 1PL's logit geometry and reparameterises the Beta through (mean, precision), $\beta^3$-IRT lifts the latents themselves onto the response scale: $\theta_s, \beta_n \in (0, 1)$, and the per-item discrimination $\alpha_n$ becomes a power exponent rather than a multiplicative slope.

The likelihood is a Beta written directly in its shape parameters:

$$X_{s,n} \sim \mathrm{Beta}(p_{s,n},\, q_{s,n}), \qquad p_{s,n} = \left(\frac{\theta_s}{\beta_n}\right)^{\alpha_n}, \qquad q_{s,n} = \left(\frac{1 - \theta_s}{1 - \beta_n}\right)^{\alpha_n}.$$

The shape parameters look ad hoc but are reverse-engineered: the ratios are chosen so that the Beta mean $p/(p+q)$ collapses cleanly to $\sigma\bigl(\alpha_n(\mathrm{logit}\,\theta_s - \mathrm{logit}\,\beta_n)\bigr)$. In other words, the parameterisation is whatever makes $\beta^3$-IRT reproduce the 2PL ICC.

The ratios then carry intuitive readings: $\theta_s/\beta_n$ compares ability to difficulty head-on. With $(p, q)$ as pseudo-successes and pseudo-failures, the Beta's mean tilts toward whichever ratio dominates, and the exponent $\alpha_n$ controls how sharply they push.

The expected response is the Beta mean $p/(p+q)$ rewritten in logit form,

$$\mathbb{E}[X_{s,n}] = \sigma\!\left(\alpha_n \left(\log\frac{\theta_s}{1 - \theta_s} - \log\frac{\beta_n}{1 - \beta_n}\right)\right),$$

which makes the link to 2PL transparent: latents differ in logit space, $\alpha_n$ scales that gap, and a sigmoid maps the result back to $(0, 1)$.
| Component             | $\beta^3$-IRT                                                                                                                                                                                                                                                          |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Priors                | $\theta_s \sim \mathrm{Beta}(1, 1)$<br>$\beta_n \sim \mathrm{Beta}\bigl(\sum_s (1 - X_{s,n}),\; \sum_s X_{s,n}\bigr)$ (data-informed empirical Bayes)<br>$\alpha_n \sim \mathcal{N}(1, 1)$ |
| Point estimates       | $\hat\theta_s = \sigma(\mu_{\theta,s})$<br>$\hat\beta_n = \sigma(\mu_{\beta,n})$<br>$\hat\alpha_n = \mu_{\alpha,n}$                                                                                                                                                    |
| Posterior uncertainty | $\mathrm{logit}(\theta_s)$: $\sigma_{\theta,s}$<br>$\mathrm{logit}(\beta_n)$: $\sigma_{\beta,n}$<br>$\alpha_n$: $\sigma_{\alpha,n}$                                                                                                                                    |
| Use when              | continuous responses in $(0, 1)$                                                                                                                                                                                                                                       |

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
