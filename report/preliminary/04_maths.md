# IRT: Mathematical Models

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

The modelling layer of Item Response Theory. We cover four variants: **1PL**, **2PL**, **$\beta^3$-IRT**, and **non-parametric IRT (Mokken)**.

References: [nd-ball/py-irt](https://github.com/nd-ball/py-irt), [yc14600/beta3_IRT](https://github.com/yc14600/beta3_IRT).

## Setup

Response matrix $X$ of shape $S \times N$.

- $S$: number of **subjects** (submissions, planners).
- $N$: number of **items** (scenes, routes).
- $X_{s,n}$:
  - Score of subject $s$ on item $n$.
  - Binary for 1PL and 2PL; continuous in $[0,1]$ for $\beta^3$.

We want a ranking of **subjects** by ability and of **items** by difficulty. Models differ along two axes: how many hidden numbers they use, and what noise model links those numbers to the response.

Latent parameters:

| Symbol     | Name           | Per     | Means                                           | Used by             |
| ---------- | -------------- | ------- | ----------------------------------------------- | ------------------- |
| $\theta_s$ | ability        | subject | how good subject $s$ is                         | all                 |
| $\beta_n$  | difficulty     | item    | how hard item $n$ is                            | 1PL, 2PL, $\beta^3$ |
| $\alpha_n$ | discrimination | item    | how sharply item $n$ separates strong from weak | 2PL, $\beta^3$ only |

Noise models (the likelihood $p(X_{s,n} \mid \text{latents})$):

| Model      | Response support   | Noise model | Link to latents                                                              |
| ---------- | ------------------ | ----------- | ---------------------------------------------------------------------------- |
| 1PL        | $\{0, 1\}$         | Bernoulli   | $\sigma(\theta_s - \beta_n)$                                                 |
| 2PL        | $\{0, 1\}$         | Bernoulli   | $\sigma(\alpha_n(\theta_s - \beta_n))$                                       |
| $\beta^3$  | $[0, 1]$           | Beta        | shape params $(\theta_s / \beta_n)^{\alpha_n}, ((1-\theta_s)/(1-\beta_n))^{\alpha_n}$ |
| Mokken     | $\{0, 1\}$ or ordinal | none (non-parametric) | monotone $P_n(\theta)$ only                                     |


## General model

Our goal is the posterior $p(\theta, \beta, \alpha \mid X)$: the joint distribution over all latents after seeing the responses. From the posterior we read off three things:

- Posterior **mean** $\mathbb{E}[\theta_s \mid X]$: the scalar used to rank subjects.
- Posterior **spread**: how wide the posterior of $\theta_s$ is around its mean. Summarised by a quantile range (e.g. 5th-95th percentile) or an HDI (highest-density interval, the shortest interval containing a given mass, e.g. 90%). This is the error bar on $\hat\theta_s$.
- Posterior **samples**: $T$ draws $\{\theta^{(t)}, \beta^{(t)}, \alpha^{(t)}\}_{t=1}^T$ from the posterior ($T$ is a user-chosen sample budget, typically $10^3$ to $10^4$). Each draw induces a full ranking via `argsort`. Aggregating over draws gives rank confidence intervals and tail probabilities like $P(\mathrm{rank}(s) \le k)$ or $P(s \text{ beats } s')$.

Each model specifies the two ingredients that define the posterior via Bayes' rule:

- **Likelihood** $p(X \mid \theta, \beta, \alpha)$: the data-generating story.
- **Priors** $p(\theta), p(\beta), p(\alpha)$: before-data beliefs. Also fixes scale and support (e.g. $\alpha > 0$).

## Priors

The prior does three jobs in an IRT model:

1. **Regularise.** Subjects who pass every item or fail every item have no MLE ($\hat\theta_s = \pm\infty$); a finite-variance prior pulls their estimates back to plausible values. Same for items that all subjects pass or fail.
2. **Fix the scale and location.** In 1PL and 2PL, the likelihood depends only on $\theta_s - \beta_n$: shifting all $\theta$ up and all $\beta$ up by the same constant leaves it unchanged. 2PL has an additional scale ambiguity, since $(\alpha_n, \theta_s - \beta_n)$ and $(c\alpha_n, (\theta_s - \beta_n)/c)$ give the same likelihood. Fixing $\theta_s \sim \mathcal{N}(0, 1)$ anchors both the mean and the scale, which makes $\hat\theta$ comparable across runs.
3. **Constrain support.** $\alpha > 0$ (so strong subjects pass more often, not less) is enforced by a LogNormal prior. $\theta, \beta \in (0, 1)$ in $\beta^3$-IRT is enforced by Beta priors.

**Vague (flat) priors** use wide, hard-coded hyperparameters, e.g. $\theta_s \sim \mathcal{N}(0, 1)$, $\beta_n \sim \mathcal{N}(0, 3)$. They encode little prior information beyond the scale and support fixes above, and are the default in `py-irt` and `girth`.

**Hierarchical priors** learn the hyperparameters from data: $\theta_s \sim \mathcal{N}(\mu_\theta, \sigma_\theta)$, with $\mu_\theta, \sigma_\theta$ themselves drawn from hyperpriors. This is `py-irt`'s `hierarchical` model {cite}`Lalor2019EMNLP`. Useful when subjects come from a structured population (e.g. two groups of planners with different mean ability): the model pools information across subjects instead of treating every $\theta_s$ as a priori independent.

**Data-informed priors** use a summary of $X$ to set the prior. $\beta^3$-IRT's $\beta_n \sim \mathrm{Beta}(\sum_s(1-X_{s,n}), \sum_s X_{s,n})$ is an example: an item everyone fails gets a prior concentrated near 1 (hard), one everyone passes near 0 (easy). This is a notable departure from the usual uninformative-prior recipe and is what the original paper recommends {cite}`Chen2019AISTATS`.

**Prior strength vs data.** With $S$ in the tens, the prior visibly pulls the posterior. With $S$ in the hundreds or more, the likelihood dominates and the choice of vague prior barely matters. This is one reason 1PL (fewer parameters, weaker prior dependence) is recommended in subject-poor regimes {cite}`Schroeders2025AMPPS`.

## Posterior estimation

The posterior $p(\theta, \beta, \alpha \mid X)$ is non-conjugate and high-dimensional, so it has no closed form. Two algorithm families estimate it.

**Stochastic Variational Inference (SVI).** Pick a tractable family $q_\phi(\theta, \beta, \alpha)$ (the *guide*) parameterised by $\phi$, then tune $\phi$ to minimise $\mathrm{KL}(q_\phi \,\|\, p)$. Equivalent to maximising the **ELBO** (evidence lower bound)

$$\mathcal{L}(\phi) = \mathbb{E}_{q_\phi}[\log p(X, \theta, \beta, \alpha)] - \mathbb{E}_{q_\phi}[\log q_\phi(\theta, \beta, \alpha)].$$

Typical guide choices:

- **Mean-field**: $q_\phi = \prod_k q_k(\cdot)$, one independent factor per latent. Fast but underestimates posterior spread and ignores posterior correlations.
- **Logit-Normal / LogNormal factors**: used when latents are bounded ($\theta, \beta \in (0, 1)$) or positive ($\alpha > 0$). Keeps the variational distribution on the correct support and enables the reparameterisation trick for low-variance gradients.

SVI is the default in `py-irt`. Fast (seconds to minutes for thousands of subjects), scales to large $S, N$, but biased: the posterior you get is the projection of the true posterior onto the guide family.

**No-U-Turn Sampler (NUTS).** An adaptive variant of Hamiltonian Monte Carlo that draws exact samples from the posterior without needing a guide. Correct in the limit of infinite samples, but slow: each leapfrog step evaluates the full joint density, so wall-clock scales with $S \cdot N$. Use when $S, N$ are small (hundreds) and getting the posterior correlations right matters.

In practice, run SVI first for a quick answer and NUTS on the same model to check SVI is not missing important posterior structure.

## Item Characteristic Curve (ICC)

The Item Characteristic Curve for item $n$ is the map $\theta \mapsto \mathbb{E}[X_{s,n} \mid \theta]$: the expected response of a subject with ability $\theta$. Its shape depends on the model:

- **1PL**: sigmoid $\sigma(\theta - \beta_n)$. Same slope for every item; only the midpoint $\beta_n$ varies.
- **2PL**: sigmoid $\sigma(\alpha_n(\theta - \beta_n))$. Per-item slope $\alpha_n$ (steep means sharply discriminating, flat means uninformative).
- **$\beta^3$-IRT**: $\sigma(\alpha_n(\mathrm{logit}(\theta) - \mathrm{logit}(\beta_n)))$, a richer family indexed by $\alpha_n$:

| $\alpha_n$         | ICC shape               | Meaning                               |
| ------------------ | ----------------------- | ------------------------------------- |
| $\alpha_n > 1$     | sigmoid                 | standard discriminating item          |
| $\alpha_n = 1$     | parabola, vertex at 0.5 | medium discrimination                 |
| $0 < \alpha_n < 1$ | anti-sigmoid            | weak discrimination                   |
| $\alpha_n < 0$     | **mirrored**            | **flags noisy or mis-labelled items** |

The sign-flip in the last row is a genuine non-identifiability, not just a diagnostic. Joint SVI can drift into the mirror mode and needs a dedicated alternating-update schedule to stay on the correct branch {cite}`Chen2019AISTATS`.

## One-parameter logistic (1PL)

**Likelihood.** A subject passes if its ability beats the item's difficulty:

$$P(X_{s,n} = 1 \mid \theta_s, \beta_n) \;=\; \sigma(\theta_s - \beta_n), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.$$

**Priors** (Normal latents):

$$\theta_s \sim \mathcal{N}(0,\,1), \qquad \beta_n \sim \mathcal{N}(0,\,\sigma_\beta).$$

**Guide** (mean-field, independent Normal factors):

$$q(\theta, \beta) \;=\; \prod_s \mathcal{N}(\mu_{\theta,s}, \sigma_{\theta,s}) \;\cdot\; \prod_n \mathcal{N}(\mu_{\beta,n}, \sigma_{\beta,n}).$$

**Output**: $\hat\theta_s = \mu_{\theta,s}$, $\hat\beta_n = \mu_{\beta,n}$.

**Use when**: $S$ is small (tens). Fewer parameters, more stable {cite}`Schroeders2025AMPPS`.

## Two-parameter logistic (2PL)

Each item now has its own slope $\alpha_n$: steep means sharply discriminating, flat means uninformative.

**Likelihood.**

$$P(X_{s,n} = 1 \mid \theta_s, \alpha_n, \beta_n) \;=\; \sigma\!\big(\alpha_n (\theta_s - \beta_n)\big).$$

**Priors** (LogNormal on $\alpha$ to keep it positive):

$$\theta_s \sim \mathcal{N}(0,\,1), \qquad \beta_n \sim \mathcal{N}(0,\,\sigma_\beta), \qquad \alpha_n \sim \mathrm{LogNormal}(0,\,\sigma_\alpha).$$

**Guide** (mean-field):

$$q(\theta, \beta, \alpha) \;=\; \prod_k \mathcal{N}(\mu_k, \sigma_k) \qquad \text{(LogNormal factor for }\alpha\text{)}.$$

**Output**: $\hat\theta_s = \mu_{\theta,s}$, $\hat\beta_n = \mu_{\beta,n}$, $\hat\alpha_n = \exp(\mu_{\alpha,n})$.

Note that LogNormal on $\alpha$ keeps it on $(0, \infty)$: a negative slope would mean strong subjects do worse, which breaks the IRT story.

**Use when**: $S$ in the hundreds. Default in [py-irt](https://github.com/nd-ball/py-irt) {cite}`Lalor2019EMNLP`.

**3PL** adds a guessing floor $c_n$: $P = c_n + (1-c_n)\,\sigma(\alpha_n(\theta - \beta))$. Multiple-choice only.

## $\beta^3$-IRT (continuous responses)

**Motivation.** EPDMS scores live in $[0, 1]$, not $\{0, 1\}$, so 1PL and 2PL do not apply directly. Binarising at some threshold $\tau$ makes the ranking depend on $\tau$ (empirically, deltas of up to 50 positions between threshold choices). $\beta^3$-IRT {cite}`Chen2019AISTATS` models the continuous response directly with a Beta likelihood. Latents $\theta, \beta$ live on the same $(0, 1)$ scale as the response. $\alpha$ is a power exponent.

**Likelihood** (Eq. 3 of the paper):

$$X_{s,n} \sim \mathrm{Beta}(p_{s,n},\, q_{s,n}), \qquad p_{s,n} = \left(\frac{\theta_s}{\beta_n}\right)^{\alpha_n}, \qquad q_{s,n} = \left(\frac{1 - \theta_s}{1 - \beta_n}\right)^{\alpha_n}.$$

Expected response (Eq. 4):

$$\mathbb{E}[X_{s,n}] \;=\; \sigma\!\big(\alpha_n (\mathrm{logit}(\theta_s) - \mathrm{logit}(\beta_n))\big).$$

**Priors**:

$$\theta_s \sim \mathrm{Beta}(1, 1), \qquad \beta_n \sim \mathrm{Beta}\!\left(\sum_s (1 - X_{s,n}),\; \sum_s X_{s,n}\right), \qquad \alpha_n \sim \mathcal{N}(1,\, \sigma_\alpha).$$

The data-informed prior on $\beta$ starts an item everyone fails near 1 (hard), and one everyone passes near 0 (easy). This is a notable departure from the typical uninformative-prior recipe, and is what the original paper recommends.

**Guide** (logit-Normal keeps $\theta, \beta \in (0, 1)$ and enables reparameterisation):

$$q(\theta_s) = \sigma\!\big(\mathcal{N}(\mu_{\theta,s}, \sigma_{\theta,s})\big), \quad q(\beta_n) = \sigma\!\big(\mathcal{N}(\mu_{\beta,n}, \sigma_{\beta,n})\big), \quad q(\alpha_n) = \mathcal{N}(\mu_{\alpha,n}, \sigma_{\alpha,n}).$$

**Output**: $\hat\theta_s = \sigma(\mu_{\theta,s})$, $\hat\beta_n = \sigma(\mu_{\beta,n})$, $\hat\alpha_n = \mu_{\alpha,n}$.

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

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
