# IRT: Mathematical Models

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Overview

The goal is a joint ranking of **subjects** (submissions, planners) by ability and **items** (scenes, routes) by difficulty, read off a single response matrix. Item Response Theory (IRT) fits this ranking by assigning each subject and each item a handful of latent parameters and inferring them jointly from the data.

The input is a response matrix $X$ of shape $S \times N$, where $X_{s,n}$ is the score of subject $s$ on item $n$. We cover four variants (1PL, 2PL, $\beta^3$-IRT, non-parametric Mokken) that differ along two axes: how many latents they use, and what noise model links those latents to the score.

Latent parameters:

| Symbol     | Name           | Per     | Means                                           | Used By             |
| ---------- | -------------- | ------- | ----------------------------------------------- | ------------------- |
| $\theta_s$ | Ability        | Subject | How good subject $s$ is                         | All                 |
| $\beta_n$  | Difficulty     | Item    | How hard item $n$ is                            | 1PL, 2PL, $\beta^3$ |
| $\alpha_n$ | Discrimination | Item    | How sharply item $n$ separates strong from weak | 2PL, $\beta^3$      |

Noise models aka. the likelihood $p(X_{s,n} \mid \text{latents})$:

| Model     | Response support      | Noise model           | Link to latents                                                                            |
| --------- | --------------------- | --------------------- | ------------------------------------------------------------------------------------------ |
| 1PL       | $\{0, 1\}$            | Bernoulli             | $\sigma(\theta_s - \beta_n)$                                                               |
| 2PL       | $\{0, 1\}$            | Bernoulli             | $\sigma(\alpha_n(\theta_s - \beta_n))$                                                     |
| $\beta^3$ | $[0, 1]$              | Beta                  | shape params $(\theta_s / \beta_n)^{\alpha_n}$ and $((1-\theta_s)/(1-\beta_n))^{\alpha_n}$ |
| Mokken    | $\{0, 1\}$ or ordinal | none (non-parametric) | monotone $P_n(\theta)$ only                                                                |


## Posterior

The frequentist alternative is MLE ($\arg\max p(X \mid \theta, \beta, \alpha)$), maximising the likelihood alone. In IRT it breaks: perfect scorers get $\hat\theta = \pm\infty$, and 1PL/2PL is invariant to a shared shift of $\theta$ and $\beta$ so the location is unidentified.

IRT therefore goes Bayesian: treat the latents $(\theta, \beta, \alpha)$ as random variables and compute their joint posterior by Bayes' rule,

$$p(\theta, \beta, \alpha \mid X) \;\propto\; p(X \mid \theta, \beta, \alpha) \cdot p(\theta)\, p(\beta)\, p(\alpha),$$

combining a likelihood with priors on the latents. From this posterior we read off three quantities:

| Quantity | Definition                                                                                                         | Use                                                                                                                                                                                                                                 |
| -------- | ------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Mean     | $\mathbb{E}[\theta_s \mid X]$                                                                                      | the scalar that orders subjects by ability                                                                                                                                                                                          |
| Spread   | quantile range (e.g. 5th-95th percentile) or HDI (shortest interval covering a given mass, e.g. 90%)               | error bar on $\hat\theta_s$                                                                                                                                                                                                         |
| Samples  | $T$ joint draws $\{\theta^{(t)}, \beta^{(t)}, \alpha^{(t)}\}_{t=1}^T$ from the posterior ($T \sim 10^3$ to $10^4$) | the mean gives one ranking; samples give a *distribution* of rankings. Each draw orders subjects differently, so counting across draws answers questions like "how often is $s$ in the top $k$?" or "how often does $s$ beat $s'$?" |

The posterior is non-conjugate and high-dimensional, so it has no closed form. Two algorithm families estimate it:

| Algorithm | How it works                                                                                                             | Speed                                                                                                  | Accuracy                                                  | Use when                                     |
| --------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------- | -------------------------------------------- |
| SVI       | **Stochastic Variational Inference**: approximate the posterior by tuning a simpler distribution (the guide) to match it | fast, seconds to minutes for thousands of subjects; scales to large $S, N$                             | biased: projects the true posterior onto the guide family | default, quick answers                       |
| NUTS      | **No-U-Turn Sampler**: adaptive Hamiltonian Monte Carlo; draws exact samples, no guide needed                            | slow; each step needs a full pass over $X$ to compute gradients, so wall-clock scales with $S \cdot N$ | exact in the sample limit                                 | $S, N$ small (hundreds), correlations matter |

The **guide** $q_\phi(\theta, \beta, \alpha)$ is SVI's approximation to the true posterior. Think of it as a *shape* we pick in advance (e.g. "one Normal per latent") with *knobs* $\phi$ (the means and standard deviations of those Normals); SVI turns the knobs until $q_\phi$ matches the true posterior as closely as the chosen shape allows.

SVI is the default in `py-irt`. In practice, run SVI first for a quick answer and NUTS on the same model to check SVI is not missing important posterior structure.

## Priors

A prior tells the model what each latent should look like before it sees the data. In IRT this is not optional: the likelihood alone is under-determined. Perfect scorers have infinite MLEs, 1PL and 2PL are invariant to a shared shift of $\theta$ and $\beta$, and some latents need constrained support. A prior is what turns this under-determined problem into a well-posed posterior, and it does three jobs at once:

| Job                    | Without a Prior                                                                                        | What the Prior Does                                                         |
| ---------------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------- |
| Regularise             | Subjects who pass (or fail) every item have $\hat\theta_s = \pm\infty$                                 | A finite-variance prior pulls those estimates back to plausible values      |
| Pin Scale and Location | 1PL/2PL likelihood is invariant to a shared shift of $\theta$ and $\beta$                              | $\theta_s \sim \mathcal{N}(0, 1)$ so $\hat\theta$ is comparable across runs |
| Enforce Support        | Latents can drift into impossible regions: $\alpha_n \le 0$ would mean strong subjects would do worse, | LogNormal on $\alpha$                                                       |

Three families of priors show up in practice:

| Family       | Idea                                              | Example                                                                                          | Where It's Used                                                            |
| ------------ | ------------------------------------------------- | ------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------- |
| Vague (flat) | Wide, hard-coded hyperparameters                  | $\theta_s \sim \mathcal{N}(0, 1)$, $\beta_n \sim \mathcal{N}(0, 3)$                              | Default in `py-irt`                                                        |
| Hierarchical | Hyperparameters themselves drawn from hyperpriors | $\theta_s \sim \mathcal{N}(\mu_\theta, \sigma_\theta)$, with $\mu_\theta, \sigma_\theta$ learned | `py-irt`'s `hierarchical`; structured subject pools {cite}`Lalor2019EMNLP` |
| <!--         | Data-informed                                     | Prior set from a summary of $X$                                                                  | $\beta_n \sim \mathrm{Beta}(\sum_s(1 - X_{s,n}), \sum_s X_{s,n})$          | $\beta^3$-IRT {cite}`Chen2019AISTATS` | --> |

Vague prior factorises fully, both across the three groups and within each group: $p(\theta) = \prod_s p(\theta_s)$, $p(\beta) = \prod_n p(\beta_n)$, $p(\alpha) = \prod_n p(\alpha_n)$. Before seeing any data we treat every latent as independent: one subject's ability tells us nothing about another subject's, about any item's difficulty, or about any item's discrimination.

Hierarchical priors relax within-group independence by tying subjects through a shared hyperprior. Those priors pool information across subjects instead of treating every $\theta_s$ as a priori independent, which helps when the subject pool is structured (e.g. two groups of planners with different mean ability). <!--The data-informed Beta above concentrates near 1 for items everyone fails (hard) and near 0 for items everyone passes (easy), a notable departure from the usual uninformative-prior recipe.-->

Prior strength scales inversely with sample size. With $S$ in the tens the prior visibly pulls the posterior; with $S$ in the hundreds or more the likelihood dominates and the choice of vague prior barely matters. This is one reason 1PL (fewer parameters, weaker prior dependence) is recommended in subject-poor regimes {cite}`Schroeders2025AMPPS`.

## One-parameter logistic (1PL)

A subject passes if its ability beats the item's difficulty:

$$P(X_{s,n} = 1 \mid \theta_s, \beta_n) = \sigma(\theta_s - \beta_n), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.$$

The guide is mean-field with independent Normal factors:

$$q(\theta, \beta) = \prod_s \mathcal{N}(\mu_{\theta,s}, \sigma_{\theta,s}) \cdot \prod_n \mathcal{N}(\mu_{\beta,n}, \sigma_{\beta,n}).$$

| Piece                 | 1PL                                                                                                                                                                                     |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Vague priors          | $\theta_s \sim \mathcal{N}(0, 1)$<br>$\beta_n \sim \mathcal{N}(0, \sigma_\beta)$                                                                                                        |
| Hierarchical priors   | $\theta_s \sim \mathcal{N}(\mu_\theta, \sigma_\theta)$<br>$\beta_n \sim \mathcal{N}(\mu_\beta, \sigma_\beta)$<br>$\mu_\theta, \sigma_\theta, \mu_\beta, \sigma_\beta$ learned from data |
| Point estimates       | $\hat\theta_s = \mu_{\theta,s}$<br>$\hat\beta_n = \mu_{\beta,n}$                                                                                                                        |
| Posterior uncertainty | $\theta_s$: $\sigma_{\theta,s}$<br>$\beta_n$: $\sigma_{\beta,n}$                                                                                                                        |
| Use when              | $S$ in the tens: fewer parameters, more stable {cite}`Schroeders2025AMPPS`                                                                                                              |

## Two-parameter logistic (2PL)

Each item now has its own slope $\alpha_n$: steep means sharply discriminating, flat means uninformative.

$$P(X_{s,n} = 1 \mid \theta_s, \alpha_n, \beta_n) = \sigma(\alpha_n (\theta_s - \beta_n)).$$

The guide is mean-field, $q(\theta, \beta, \alpha) = \prod_k \mathcal{N}(\mu_k, \sigma_k)$, with a LogNormal factor for $\alpha$.

| Piece                 | 2PL                                                                                                                                                                                                                 |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Vague priors          | $\theta_s \sim \mathcal{N}(0, 1)$<br>$\beta_n \sim \mathcal{N}(0, \sigma_\beta)$<br>$\alpha_n \sim \mathrm{LogNormal}(0, \sigma_\alpha)$                                                                            |
| Hierarchical priors   | $\theta_s \sim \mathcal{N}(\mu_\theta, \sigma_\theta)$<br>$\beta_n \sim \mathcal{N}(\mu_\beta, \sigma_\beta)$<br>$\alpha_n \sim \mathrm{LogNormal}(\mu_\alpha, \sigma_\alpha)$<br>hyperparameters learned from data |
| Point estimates       | $\hat\theta_s = \mu_{\theta,s}$<br>$\hat\beta_n = \mu_{\beta,n}$<br>$\hat\alpha_n = \exp(\mu_{\alpha,n})$                                                                                                           |
| Posterior uncertainty | $\theta_s$: $\sigma_{\theta,s}$<br>$\beta_n$: $\sigma_{\beta,n}$<br>$\log\alpha_n$: $\sigma_{\alpha,n}$                                                                                                             |
| Use when              | $S$ in the hundreds; default in [py-irt](https://github.com/nd-ball/py-irt) {cite}`Lalor2019EMNLP`                                                                                                                  |

## $\beta^3$-IRT

EPDMS scores live in $[0, 1]$, not $\{0, 1\}$, so 1PL and 2PL do not apply directly. Binarising at some threshold $\tau$ introduces another hyper-parameter that needs justification.

$\beta^3$-IRT {cite}`Chen2019AISTATS` models the continuous response directly with a Beta likelihood. Latents $\theta, \beta$ live on the same $(0, 1)$ scale as the response; $\alpha$ is a power exponent.

### The Beta distribution as a noise model

The Beta distribution is a natural fit because it is supported on $[0, 1]$, matching the response range. It is parametrised by two shape numbers $p, q > 0$ whose behaviour is summarised by two facts:

| Quantity      | Formula     | Controls                                                                                        |
| ------------- | ----------- | ----------------------------------------------------------------------------------------------- |
| Mean          | $p / (p+q)$ | where the mass sits: $p > q$ leans toward 1, $p < q$ leans toward 0, $p = q$ centers on 0.5     |
| Concentration | $p + q$     | how tightly the mass concentrates around the mean: small sum is diffuse, large sum is a spike |

So the modelling task reduces to a recipe: build $(p, q)$ from $(\theta, \beta, \alpha)$ such that able subjects on easy items get $p > q$ (high score) and weak subjects on hard items get $p < q$ (low score).

### Likelihood

$$X_{s,n} \sim \mathrm{Beta}(p_{s,n},\, q_{s,n}), \qquad \mathrm{Beta}(x;\, p, q) = \frac{x^{p-1} (1 - x)^{q-1}}{B(p, q)},$$

$$p_{s,n} = \left(\frac{\theta_s}{\beta_n}\right)^{\alpha_n}, \qquad q_{s,n} = \left(\frac{1 - \theta_s}{1 - \beta_n}\right)^{\alpha_n}.$$

Here $B(p, q)$ is the Beta function, which normalises the PDF to integrate to 1.

The recipe pairs two complementary ratios. The first, $\theta_s / \beta_n$, compares ability to difficulty. The second, $(1 - \theta_s)/(1 - \beta_n)$, is the mirror comparison on the complement: how the subject's headroom above perfect compares to the item's headroom below trivial. The decisive property is what happens at the boundary $\theta_s = \beta_n$: both ratios collapse to 1, giving $\mathrm{Beta}(1, 1)$ — the uniform distribution on $[0, 1]$. A subject whose ability exactly matches the item's difficulty could land anywhere, with expected score 0.5. Move $\theta_s$ above $\beta_n$ and the first ratio exceeds 1 while the second drops below 1, so $p > q$ and the mass shifts toward high scores; move it below and the mirror happens.

The exponent $\alpha_n$ plays the same role it does in 2PL — per-item discrimination — but enters as a power rather than a multiplier because we are working in ratio-space rather than difference-space. Larger $\alpha_n$ amplifies small gaps between $\theta_s$ and $\beta_n$ into large gaps between $p$ and $q$, steepening the item's response curve; smaller $\alpha_n$ damps them. Unlike 2PL, $\alpha_n$ here is unconstrained in sign, which the ICC section below exploits as a diagnostic.

### Expected response

$$\mathbb{E}[X_{s,n}] = \sigma\!\left(\alpha_n \left(\log\frac{\theta_s}{1 - \theta_s} - \log\frac{\beta_n}{1 - \beta_n}\right)\right).$$

This is just the mean of $\mathrm{Beta}(p_{s,n}, q_{s,n})$, rewritten. Applying $p/(p+q)$ to the ratios above and simplifying turns the ratio-exponent form into a sigmoid of logit-differences. Two things are worth noting about this.

First, it is the ICC. The curve $\theta \mapsto \mathbb{E}[X_{s,n} \mid \theta]$ plotted in the ICC section is exactly this expression, which is why it appears here and not for 1PL/2PL — in those models the expected response of a Bernoulli is trivially the success probability, so no separate derivation is needed.

Second, it reveals β³-IRT's structural relationship to 2PL. Compare:

$$\text{2PL ICC:} \quad \sigma(\alpha_n(\theta_s - \beta_n)), \qquad \text{with } \theta, \beta \in \mathbb{R}$$

$$\beta^3\text{ ICC:} \quad \sigma(\alpha_n(\mathrm{logit}(\theta_s) - \mathrm{logit}(\beta_n))), \qquad \text{with } \theta, \beta \in (0, 1)$$

β³-IRT is 2PL applied in logit-space. Logit-transform the $(0, 1)$-scale ability and difficulty and the mean response is literally the 2PL ICC. The genuine difference between the two models is not the link but the noise: 2PL draws $\{0, 1\}$ outcomes from a Bernoulli whose mean is that sigmoid, β³-IRT draws continuous outcomes in $[0, 1]$ from a Beta whose mean is that sigmoid. The Beta-vs-Bernoulli choice is what lets β³ accept fractional scores directly instead of needing a threshold.

### Priors, estimates, and guide

| Piece                 | $\beta^3$-IRT                                                                                                                                              |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Priors                | $\theta_s \sim \mathrm{Beta}(1, 1)$<br>$\beta_n \sim \mathrm{Beta}(\sum_s (1 - X_{s,n}), \sum_s X_{s,n})$<br>$\alpha_n \sim \mathcal{N}(1, \sigma_\alpha)$ |
| Point estimates       | $\hat\theta_s = \sigma(\mu_{\theta,s})$<br>$\hat\beta_n = \sigma(\mu_{\beta,n})$<br>$\hat\alpha_n = \mu_{\alpha,n}$                                        |
| Posterior uncertainty | $\mathrm{logit}(\theta_s)$: $\sigma_{\theta,s}$<br>$\mathrm{logit}(\beta_n)$: $\sigma_{\beta,n}$<br>$\alpha_n$: $\sigma_{\alpha,n}$                        |
| Use when              | continuous responses in $[0, 1]$                                                                                                                           |

The $\theta_s \sim \mathrm{Beta}(1, 1)$ prior is uniform on $(0, 1)$: no a priori preference for any ability. The $\beta_n$ prior is data-informed (empirical Bayes): the first shape parameter accumulates points lost on item $n$, the second accumulates points scored, so the prior concentrates near 1 for items everyone fails (hard) and near 0 for items everyone passes (easy). The $\alpha_n$ prior centres discrimination at 1, with a Normal (not LogNormal) so the posterior can flip sign if the data demands it — see the ICC section on mirrored items.

:::{admonition} Implementation note: the SVI guide
:class: note, dropdown

The guide uses logit-Normal for $\theta, \beta$ (respects $(0, 1)$, enables reparameterisation) and Normal for $\alpha$:

$$\begin{aligned}
q(\theta_s) &= \sigma\!\left(\mathcal{N}(\mu_{\theta,s}, \sigma_{\theta,s})\right) \\
q(\beta_n)  &= \sigma\!\left(\mathcal{N}(\mu_{\beta,n}, \sigma_{\beta,n})\right) \\
q(\alpha_n) &= \mathcal{N}(\mu_{\alpha,n}, \sigma_{\alpha,n})
\end{aligned}$$

The logit-Normal for $\theta, \beta$ is a standard trick: sample an unconstrained Normal and squash it through a sigmoid to land in $(0, 1)$. This keeps the guide differentiable for SVI while respecting the latent's support. Unused under NUTS.
:::                                                                                                                      |

<!--
## Item Characteristic Curve (ICC)

The Item Characteristic Curve for item $n$ is the map $\theta \mapsto \mathbb{E}[X_{s,n} \mid \theta]$: the expected response of a subject with ability $\theta$. For Bernoulli likelihoods (1PL, 2PL) this coincides with $P(X_{s,n} = 1 \mid \theta)$; for $\beta^3$-IRT it is the mean of the Beta likelihood.

| Model         | ICC                                                                                                      | Shape behaviour                                                                         |
| ------------- | -------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| 1PL           | $\sigma(\theta - \beta_n)$                                                                               | same slope for every item; only the midpoint $\beta_n$ varies                           |
| 2PL           | $\sigma(\alpha_n(\theta - \beta_n))$                                                                     | per-item slope $\alpha_n$: steep means sharply discriminating, flat means uninformative |
| $\beta^3$-IRT | $\sigma\!\left(\alpha_n \left(\log\frac{\theta}{1-\theta} - \log\frac{\beta_n}{1-\beta_n}\right)\right)$ | richer family indexed by $\alpha_n$, see next table                                     |

For $\beta^3$-IRT, the $\alpha_n$ exponent produces four qualitatively different ICC shapes:

| $\alpha_n$         | ICC shape               | Meaning                           |
| ------------------ | ----------------------- | --------------------------------- |
| $\alpha_n > 1$     | sigmoid                 | standard discriminating item      |
| $\alpha_n = 1$     | parabola, vertex at 0.5 | medium discrimination             |
| $0 < \alpha_n < 1$ | anti-sigmoid            | weak discrimination               |
| $\alpha_n < 0$     | mirrored                | flags noisy or mis-labelled items |

The sign-flip in the last row is a genuine non-identifiability, not just a diagnostic. Joint SVI can drift into the mirror mode and needs a dedicated alternating-update schedule to stay on the correct branch {cite}`Chen2019AISTATS`.

## Non-parametric IRT: the Mokken $H$ diagnostic

**Context.** Non-parametric IRT (NIRT) is a 1970s to 1990s research programme that drops the logistic or Beta link and keeps only monotonicity. As a ranking method it offers little beyond "add up the scores," and modern flexible-ICC work uses $\beta^3$-IRT or GP-IRT instead of Ramsay's 1991 kernel smoother {cite}`Ramsay1991Psychometrika`. The Python ecosystem reflects this: `py-irt` and `girth` are parametric-only, and there is no mainstream NIRT package.

What NIRT does give us that parametric IRT does not: a standard test of whether the "one latent $\theta$ drives all responses" assumption actually holds. That test is the **Loevinger-Mokken $H$ coefficient**, and it is worth keeping even if nothing else from NIRT is.

**Mokken (1971), monotone homogeneity.** Assume:

1. One latent $\theta$ drives all responses.
2. Given $\theta$, item responses are independent.
3. $P_n(\theta)$ is non-decreasing in $\theta$ for every $n$.

Under (1) to (3), the raw sum score $X_+^{(s)} = \sum_n X_{s,n}$ is a sufficient ordering of subjects. So if the assumptions hold, the full parametric machinery is not strictly needed to rank. The practical value is the converse: if sum-score ordering and 1PL $\hat\theta$ ordering disagree badly, one of the assumptions is violated.

**The $H$ coefficients** quantify how close the data is to a Guttman-scalable pattern (weak subjects always failing hard items, strong subjects always passing easy ones):

$$H_{ij} = \frac{\mathrm{Cov}(X_i, X_j)}{\mathrm{Cov}(X_i, X_j)_{\max}}, \qquad H_i = \frac{\sum_{j \ne i} \mathrm{Cov}(X_i, X_j)}{\sum_{j \ne i} \mathrm{Cov}(X_i, X_j)_{\max}}, \qquad H = \frac{\sum_{i<j} \mathrm{Cov}(X_i, X_j)}{\sum_{i<j} \mathrm{Cov}(X_i, X_j)_{\max}}.$$

$\mathrm{Cov}_{\max}$ is the largest covariance compatible with the marginals, attained by a perfect Guttman pattern. Rules of thumb {cite}`Sijtsma2002Book`:

| $H$          | Quality     |
| ------------ | ----------- |
| $< 0.3$      | not a scale |
| $[0.3, 0.4)$ | weak        |
| $[0.4, 0.5)$ | medium      |
| $\ge 0.5$    | strong      |

Item-level $H_i < 0.3$ flags a bad item (not driven by $\theta$, e.g. noisy or measuring something else). Scale-level $H < 0.3$ flags a bad benchmark (multi-dimensional, no single ability to estimate). Rolling $H$ from scratch is around 20 lines.
-->

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
