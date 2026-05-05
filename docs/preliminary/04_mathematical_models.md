# IRT: Mathematical Models

```{include} ../_includes/abstracts/04_mathematical_models.md
:parser: myst_parser.sphinx_
```

## Overview

The goal is a joint ranking of **subjects** (submissions, planners) by ability and **items** (scenes, routes) by difficulty, read off a single response matrix. Item Response Theory (IRT) fits this ranking by assigning each subject and each item a handful of latent parameters and inferring them jointly from the data.

The input is a response matrix $X$ of shape $S \times N$, where $X_{s,n}$ is the score of subject $s$ on item $n$. We cover four variants (1PL, 2PL, Beta-IRT, $\beta^3$-IRT) that differ along two axes: how many latents they use, and what noise model links those latents to the score.

Latent parameters:

| Symbol     | Name           | Per             | Means                                           | Used By             |
| ---------- | -------------- | --------------- | ----------------------------------------------- | ------------------- |
| $\theta_s$ | Ability        | Subject         | How good subject $s$ is                         | All                 |
| $\beta_n$  | Difficulty     | Item            | How hard item $n$ is                            | All                 |
| $a_n$      | Discrimination | Item            | How sharply item $n$ separates strong from weak | 2PL                 |
| $\alpha_n$ | Discrimination | Item            | How sharply item $n$ separates strong from weak | $\beta^3$           |
| $\phi$     | Dispersion     | Global or item  | How concentrated the Beta sits around its mean  | Beta                |

Noise models aka. the likelihood $p(X_{s,n} \mid \text{latents})$:

| Model     | Response support      | Noise model | Link to latents                                                                                |
| --------- | --------------------- | ----------- | ---------------------------------------------------------------------------------------------- |
| 1PL       | $\{0, 1\}$            | Bernoulli   | $\sigma(\theta_s - \beta_n)$                                                                   |
| 2PL       | $\{0, 1\}$            | Bernoulli   | $\sigma(a_n (\theta_s - \beta_n))$                                                             |
| Beta      | $[0, 1]$              | Beta        | mean $\mu_{s,n} = \sigma(\theta_s - \beta_n)$, precision $\phi$                                |
| $\beta^3$ | $[0, 1]$              | Beta        | shape params $(\theta_s / \beta_n)^{\alpha_n}$ and $((1-\theta_s)/(1-\beta_n))^{\alpha_n}$     |


## Posterior

The frequentist alternative is MLE ($\arg\max p(X \mid \theta, \beta, \alpha)$), maximising the likelihood alone. In IRT it breaks: perfect scorers get $\hat\theta = \pm\infty$, and 1PL is invariant to a shared shift of $\theta$ and $\beta$ so the location is unidentified.

IRT therefore goes Bayesian: treat the latents $(\theta, \beta, \alpha)$ as random variables and compute their joint posterior by Bayes' rule,

$$p(\theta, \beta, \alpha \mid X) \;\propto\; p(X \mid \theta, \beta, \alpha) \cdot p(\theta)\, p(\beta)\, p(\alpha),$$

combining a likelihood with priors on the latents. From this posterior we read off three quantities:

| Quantity | Definition                                                                                                         | Use                                                                                                                                                                                                                                 |
| -------- | ------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Mean     | $\mathbb{E}[\theta_s \mid X]$                                                                                      | the scalar that orders subjects by ability                                                                                                                                                                                          |
| Spread   | quantile range (e.g. 5th-95th percentile) or HDI (shortest interval covering a given mass, e.g. 90%)               | error bar on $\hat\theta_s$                                                                                                                                                                                                         |
| Samples  | $T$ joint draws $\{\theta^{(t)}, \beta^{(t)}, \alpha^{(t)}\}_{t=1}^T$ from the posterior ($T \sim 10^3$ to $10^4$) | the mean gives one ranking; samples give a *distribution* of rankings. Each draw orders subjects differently, so counting across draws answers questions like "how often is $s$ in the top $k$?" or "how often does $s$ beat $s'$?" |

## Priors

A prior tells the model what each latent should look like before it sees the data. In IRT this is not optional: the likelihood alone is under-determined. Perfect scorers have infinite MLEs, 1PL is invariant to a shared shift of $\theta$ and $\beta$, and some latents need constrained support. A prior is what turns this under-determined problem into a well-posed posterior, and it does three jobs at once:

| Job                    | Without a Prior                                                                                        | What the Prior Does                                                         |
| ---------------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------- |
| Regularise             | Subjects who pass (or fail) every item have $\hat\theta_s = \pm\infty$                                 | A finite-variance prior pulls those estimates back to plausible values      |
| Pin Scale and Location | 1PL likelihood is invariant to a shared shift of $\theta$ and $\beta$                                  | $\theta_s \sim \mathcal{N}(0, 1)$ so $\hat\theta$ is comparable across runs |
| Enforce Support        | Latents can drift into impossible regions: $\alpha_n \le 0$ would mean strong subjects would do worse, | LogNormal on $\alpha$                                                       |

Three families of priors show up in practice:

| Family       | Idea                                              | Example                                                                                                                                | Where It's Used                                                                          |
| ------------ | ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Vague (flat) | Wide, hard-coded hyperparameters                  | $\theta_s \sim \mathcal{N}(0, 1)$, $\beta_n \sim \mathcal{N}(0, 10^3)$                                                                 | `py-irt`'s `vague`; our `priors: vague`                                                  |
| Hierarchical | Hyperparameters themselves drawn from hyperpriors | $\theta_s \sim \mathcal{N}(\mu_\theta, 1/u_\theta)$, with $\mu_\theta \sim \mathcal{N}(0, 10^6)$ and $u_\theta \sim \mathrm{Gamma}(1, 1)$ | `py-irt`'s `hierarchical`; our `priors: hierarchical` (default), structured subject pools {cite}`Lalor2019EMNLP` |

Vague prior factorises fully, both across the three groups and within each group: $p(\theta) = \prod_s p(\theta_s)$, $p(\beta) = \prod_n p(\beta_n)$, $p(\alpha) = \prod_n p(\alpha_n)$. Before seeing any data we treat every latent as independent: one subject's ability tells us nothing about another subject's, about any item's difficulty, or about any item's discrimination.

Hierarchical priors relax within-group independence by tying subjects through a shared hyperprior. Those priors pool information across subjects instead of treating every $\theta_s$ as a priori independent, which helps when the subject pool is structured (e.g. two groups of planners with different mean ability). <!--The data-informed Beta above concentrates near 1 for items everyone fails (hard) and near 0 for items everyone passes (easy), a notable departure from the usual uninformative-prior recipe.-->

Prior strength scales inversely with sample size. With $S$ in the tens the prior visibly pulls the posterior; with $S$ in the hundreds or more the likelihood dominates and the choice of vague prior barely matters. This is one reason 1PL (fewer parameters, weaker prior dependence) is recommended in subject-poor regimes {cite}`Schroeders2025AMPPS`.

## One-parameter logistic (1PL)

A subject passes if its ability beats the item's difficulty:

$$P(X_{s,n} = 1 \mid \theta_s, \beta_n) = \sigma(\theta_s - \beta_n), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.$$

The guide is mean-field with independent Normal factors:

$$q(\theta, \beta) = \prod_s \mathcal{N}(\mu_{\theta,s}, \sigma_{\theta,s}) \cdot \prod_n \mathcal{N}(\mu_{\beta,n}, \sigma_{\beta,n}).$$

| Piece                 | 1PL                                                                                                                                                                                                                                                                                            |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Vague priors          | $\theta_s \sim \mathcal{N}(0, 1)$<br>$\beta_n \sim \mathcal{N}(0, 10^3)$                                                                                                                                                                                                                       |
| Hierarchical priors   | $\mu_\theta, \mu_\beta \sim \mathcal{N}(0, 10^6)$<br>$u_\theta, u_\beta \sim \mathrm{Gamma}(1, 1)$<br>$\theta_s \sim \mathcal{N}(\mu_\theta, 1/u_\theta)$<br>$\beta_n \sim \mathcal{N}(\mu_\beta, 1/u_\beta)$                                                                                   |
| Point estimates       | $\hat\theta_s = \mu_{\theta,s}$<br>$\hat\beta_n = \mu_{\beta,n}$                                                                                                                                                                                                                               |
| Posterior uncertainty | $\theta_s$: $\sigma_{\theta,s}$<br>$\beta_n$: $\sigma_{\beta,n}$                                                                                                                                                                                                                               |
| Use when              | $S$ in the tens: fewer parameters, more stable {cite}`Schroeders2025AMPPS`                                                                                                                                                                                                                     |

Two implementation choices are worth flagging. First, the vague difficulty prior $\mathcal{N}(0, 10^3)$ is much wider than the ability prior $\mathcal{N}(0, 1)$: ability carries the location/scale identifiability constraint on its own, and difficulty is left effectively flat. Second, under the hierarchical prior the $u$ variables enter as $\sigma = 1/u$ rather than the more conventional $\sigma = 1/\sqrt{u}$ precision parameterization. This is inherited from `py-irt` for behavioral parity rather than from a Bayesian first-principles derivation; it makes the Gamma(1, 1) hyperprior pull harder toward small spreads than a precision reading of the same code would suggest.

## Two-parameter logistic (2PL)

1PL gives every item the same slope. 2PL {cite}`Birnbaum1968Book` adds a per-item discrimination $a_n$ that scales the (ability, difficulty) gap before the sigmoid:

$$P(X_{s,n} = 1 \mid \theta_s, \beta_n, a_n) = \sigma\!\bigl(a_n (\theta_s - \beta_n)\bigr).$$

Larger $a_n$ makes item $n$ more decisive (steeper ICC); smaller $a_n$ makes it noisier. Discrimination must be positive (a strong subject should not pass less often than a weak one), so it is sampled in log space: $\log a_n \sim \mathcal{N}(\cdot)$, which gives a LogNormal posterior on $a_n$ itself. The guide is mean-field with independent Normal factors on $\theta$, $\beta$, and $\log a$.

| Piece                 | 2PL                                                                                                                                                                                                                                                                                                                                                                |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Vague priors          | $\theta_s \sim \mathcal{N}(0, 1)$<br>$\beta_n \sim \mathcal{N}(0, 10^3)$<br>$\log a_n \sim \mathcal{N}(0, 1)$                                                                                                                                                                                                                                                      |
| Hierarchical priors   | $\mu_\theta, \mu_\beta, \mu_{\log a} \sim \mathcal{N}(0, 10^6)$<br>$u_\theta, u_\beta, u_{\log a} \sim \mathrm{Gamma}(1, 1)$<br>$\theta_s \sim \mathcal{N}(\mu_\theta, 1/u_\theta)$<br>$\beta_n \sim \mathcal{N}(\mu_\beta, 1/u_\beta)$<br>$\log a_n \sim \mathcal{N}(\mu_{\log a}, 1/u_{\log a})$                                                                  |
| Point estimates       | $\hat\theta_s = \mu_{\theta,s}$<br>$\hat\beta_n = \mu_{\beta,n}$<br>$\hat a_n = \exp(\mu_{\log a, n})$                                                                                                                                                                                                                                                              |
| Posterior uncertainty | $\theta_s$: $\sigma_{\theta,s}$<br>$\beta_n$: $\sigma_{\beta,n}$<br>$a_n$ (delta method): $\hat a_n \cdot \sigma_{\log a, n}$                                                                                                                                                                                                                                      |
| Use when              | items are heterogeneous in how cleanly they separate strong from weak subjects, and $S$ is large enough to identify a per-item slope (typically $S$ in the low hundreds)                                                                                                                                                                                           |

The 1PL implementation flags carry over: ability stays under the unit-scale prior to pin location, difficulty is left effectively flat at $\mathcal{N}(0, 10^3)$, and the $u = 1/\sigma$ parameterization in the hierarchical prior is inherited from `py-irt`. The new piece is the discrimination axis: $\log a_n$ is centered at 0 (so $a_n = 1$ matches 1PL before the data speaks), and a per-step gradient-norm clip guards against the rare exploding-gradient draw when $a_n (\theta_s - \beta_n)$ spikes during early SVI epochs.

## Beta-IRT

EPDMS scores live in $[0, 1]$, not $\{0, 1\}$, but the 1PL latent geometry is well suited to ordinal-style data. Beta-IRT {cite}`Noel2007APM` keeps that geometry and swaps the Bernoulli for a Beta on the response itself:

$$X_{s,n} \sim \mathrm{Beta}\bigl(\mu_{s,n}\, \phi,\; (1 - \mu_{s,n})\, \phi\bigr), \qquad \mu_{s,n} = \sigma(\theta_s - \beta_n).$$

The Beta's mean is exactly the 1PL probability $\sigma(\theta_s - \beta_n)$, so able subjects on easy items still pull the predicted score toward 1 and weak subjects on hard items pull it toward 0. The precision $\phi > 0$ controls how tightly draws cluster around that mean: large $\phi$ gives a sharp peak, small $\phi$ gives a spread-out distribution that can even become bimodal at $\phi < 1$ when $\mu$ is interior. $\phi$ is sampled in log space and may be a single global scalar or a per-item vector $\phi_n$ when route-specific dispersion matters (e.g. zero-inflated routes get their own $\phi_n$ rather than dragging the global precision down).

The expected response is

$$\mathbb{E}[X_{s,n}] = \sigma(\theta_s - \beta_n),$$

the same sigmoid as 1PL, so identifiability and prior choices on $(\theta, \beta)$ behave exactly as 1PL: ability carries the location/scale pin, difficulty is left flat, and a perfect or zero scorer is regularised by the prior on $\theta$ rather than blowing up. Beta-IRT is what 1PL becomes when the response is allowed to be partial credit instead of pass/fail.

| Piece                 | Beta-IRT                                                                                                                                                                                                                                                                                                                                                                                                  |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Vague priors          | $\theta_s \sim \mathcal{N}(0, 1)$<br>$\beta_n \sim \mathcal{N}(0, 10^3)$<br>$\log \phi \sim \mathcal{N}(0, 1)$ (global) or $\log \phi_n \sim \mathcal{N}(0, 1)$ iid (per-item)                                                                                                                                                                                                                                  |
| Hierarchical priors   | $\mu_\theta, \mu_\beta \sim \mathcal{N}(0, 10^6)$<br>$u_\theta, u_\beta \sim \mathrm{Gamma}(1, 1)$<br>$\theta_s \sim \mathcal{N}(\mu_\theta, 1/u_\theta)$<br>$\beta_n \sim \mathcal{N}(\mu_\beta, 1/u_\beta)$<br>$\log \phi \sim \mathcal{N}(0, 1)$ (no hyperprior on the precision in either prior family)                                                                                                 |
| Point estimates       | $\hat\theta_s = \mu_{\theta,s}$<br>$\hat\beta_n = \mu_{\beta,n}$<br>$\hat\phi = \exp(\mu_{\log\phi})$                                                                                                                                                                                                                                                                                                       |
| Posterior uncertainty | $\theta_s$: $\sigma_{\theta,s}$<br>$\beta_n$: $\sigma_{\beta,n}$<br>$\phi$ (delta method): $\hat\phi \cdot \sigma_{\log\phi}$                                                                                                                                                                                                                                                                                |
| Use when              | continuous responses in $[0, 1]$ where 1PL-style ordering captures the signal and per-item curvature (the $\beta^3$ exponent) is not needed                                                                                                                                                                                                                                                                |

Two notes on the precision. First, $\phi$ is purely a dispersion nuisance under global mode: it does not enter the ranking. Per-item $\phi_n$ does not enter the ranking either, but it lets routes with mostly-zero or mostly-one responses widen or narrow their fit independently rather than forcing one global concentration to compromise across the matrix. Second, the response is clipped to $[\varepsilon, 1 - \varepsilon]$ with $\varepsilon = 10^{-6}$ before fitting so the Beta log-pdf stays finite at exact-pass and exact-fail cells. A nontrivial mass at exactly 0 is best handled by the zero-inflated extension rather than by tightening that clip.

## $\beta^3$-IRT

EPDMS scores live in $[0, 1]$, not $\{0, 1\}$, so 1PL does not apply directly. Binarising at some threshold $\tau$ introduces another hyper-parameter that needs justification.

$\beta^3$-IRT {cite}`Chen2019AISTATS` models the continuous response directly with a Beta likelihood. Latents $\theta, \beta$ live on the same $(0, 1)$ scale as the response; $\alpha$ is a power exponent.

### The Beta distribution as a noise model

We need a distribution for scores in $[0, 1]$. The Beta distribution fits: it lives on that range and has two shape numbers $p, q > 0$ that control its behaviour in two simple ways.

| Quantity      | Formula     | What it does                                                                        |
| ------------- | ----------- | ----------------------------------------------------------------------------------- |
| Mean          | $p / (p+q)$ | Where the mass sits. $p > q$ leans high, $p < q$ leans low, $p = q$ centers on 0.5. |
| Concentration | $p + q$     | How peaked the distribution is. Small sum: spread out. Large sum: sharp.            |

The job of the model is to build $(p, q)$ from $(\theta, \beta, \alpha)$ so that the right things happen: able subjects on easy items get $p > q$ and score high, weak subjects on hard items get $p < q$ and score low.

### Likelihood

$$X_{s,n} \sim \mathrm{Beta}(p_{s,n},\, q_{s,n}), \qquad \mathrm{Beta}(x;\, p, q) = \frac{x^{p-1} (1 - x)^{q-1}}{B(p, q)},$$

$$p_{s,n} = \left(\frac{\theta_s}{\beta_n}\right)^{\alpha_n}, \qquad q_{s,n} = \left(\frac{1 - \theta_s}{1 - \beta_n}\right)^{\alpha_n}.$$

Here $B(p, q)$ is the Beta function, which normalises the PDF to integrate to 1.

The two ratios are a paired comparison. $\theta_s / \beta_n$ compares ability to difficulty. $(1 - \theta_s)/(1 - \beta_n)$ does the same comparison on the flip side: how much room the subject has to grow against how much room the item has to get easier. The key case is $\theta_s = \beta_n$: both ratios become 1, giving $\mathrm{Beta}(1, 1)$, which is uniform on $[0, 1]$. A subject whose ability exactly matches the item's difficulty could score anywhere, with an average of 0.5. If $\theta_s$ is above $\beta_n$, the first ratio is bigger than 1 and the second is smaller, so $p > q$ and the scores lean high. Below, the opposite.

The exponent $\alpha_n$ is per-item discrimination. It enters as a power here rather than a multiplier because we are working with ratios, not differences. Larger $\alpha_n$ turns small gaps between $\theta_s$ and $\beta_n$ into big gaps between $p$ and $q$, making the item more decisive. Smaller $\alpha_n$ softens the effect. $\alpha_n$ is also allowed to be negative, which flips $p$ and $q$ and flags items that behave backwards (good subjects doing worse than bad ones), usually a sign of a mis-labelled or broken item.

### Expected response

$$\mathbb{E}[X_{s,n}] = \sigma\!\left(\alpha_n \left(\log\frac{\theta_s}{1 - \theta_s} - \log\frac{\beta_n}{1 - \beta_n}\right)\right).$$

This is the score the model predicts on average for subject $s$ on item $n$. It is just the mean of $\mathrm{Beta}(p_{s,n}, q_{s,n})$, that is, $p/(p+q)$, rewritten in a tidier form. 1PL does not get its own expected-response line because the expected value of a Bernoulli is trivially the probability of a 1; here the algebra is non-trivial enough to be worth writing out.

### Priors, estimates, and guide

| Piece                 | $\beta^3$-IRT                                                                                                                                                                          |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Priors                | $\theta_s \sim \mathrm{Beta}(1, 1)$<br>$\beta_n \sim \mathrm{Beta}(1, 1)$<br>$\alpha \sim \mathcal{N}(1, 1)$ (single global, shared across items)                                                |
| Point estimates       | $\hat\theta_s = \sigma(\mu_{\theta,s})$<br>$\hat\beta_n = \sigma(\mu_{\beta,n})$                                                                                                         |
| Posterior uncertainty | $\mathrm{logit}(\theta_s)$: $\sigma_{\theta,s}$<br>$\mathrm{logit}(\beta_n)$: $\sigma_{\beta,n}$                                                                                         |
| Use when              | continuous responses in $[0, 1]$                                                                                                                                                       |

Both $\theta_s$ and $\beta_n$ get a uniform $\mathrm{Beta}(1, 1)$ prior on $(0, 1)$: no opinion about ability or difficulty before seeing data. The previous data-informed empirical-Bayes prior on $\beta_n$ pinned saturation routes to corner difficulties and was removed. Discrimination is shared globally rather than per-item: a single scalar $\alpha \sim \mathcal{N}(1, 1)$ enters as a power on both ratios, so the ICC family flips between sigmoidal ($\alpha > 1$), parabolic ($\alpha = 1$), and anti-sigmoidal ($0 < \alpha < 1$) but never differs across items. Per-item $\alpha_n$ is intentionally not supported: at NavHard's subject count it is not identifiable, while a single global $\alpha$ is identifiable across all $S \times N$ cells and unlocks the non-parabolic shapes the paper's headline result depends on. The prior mean $1$ breaks the sign symmetry between $(\theta, \beta, \alpha)$ and $(\theta, \beta, -\alpha)$ that the paper flags.

:::{admonition} Implementation note: the SVI guide
:class: note, dropdown

The guide uses logit-Normal for $\theta, \beta$ (respects $(0, 1)$, enables reparameterisation):

$$\begin{aligned}
q(\theta_s) &= \sigma\!\left(\mathcal{N}(\mu_{\theta,s}, \sigma_{\theta,s})\right) \\
q(\beta_n)  &= \sigma\!\left(\mathcal{N}(\mu_{\beta,n}, \sigma_{\beta,n})\right)
\end{aligned}$$

Sample from an unconstrained Normal, squash through a sigmoid, and land in $(0, 1)$. This keeps the guide differentiable for SVI while respecting the latent's support. Unused under MCMC.
:::

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
