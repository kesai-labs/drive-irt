# IRT: Mathematical Models

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

The modelling layer of Item Response Theory. We cover four variants: **1PL**, **2PL**, **$\beta^3$-IRT**, and **non-parametric IRT (Mokken)**. For each we specify the likelihood, priors, and variational guide that define the posterior.

**Context.** We are building a benchmark-evaluation layer on top of NAVSIMv2, an open-loop autonomous-driving planner benchmark. The per-scene score it produces is **EPDMS**, in $[0, 1]$ (higher is better). **navhard** is the hard subset of NAVSIMv2 scenes. Vocabulary: a *subject* is a driving planner; an *item* is a scene in navhard; the response $X_{s,n}$ is the planner's EPDMS on that scene. We want a defensible ranking of planners, with error bars. IRT is the tool we are evaluating for that job.

References: [nd-ball/py-irt](https://github.com/nd-ball/py-irt), [yc14600/beta3_IRT](https://github.com/yc14600/beta3_IRT).

## Setup

Response matrix $X$ of shape $S \times N$.

- $S$: number of **subjects** (submissions, planners).
- $N$: number of **items** (scenes, routes).
- $X_{s,n}$: score of subject $s$ on item $n$. Binary for 1PL and 2PL; continuous in $[0,1]$ for $\beta^3$.

We want a ranking of **subjects** by ability and of **items** by difficulty.

Models differ in how many hidden numbers they use:

| Symbol | Name | Per | Means | Used by |
|---|---|---|---|---|
| $\theta_s$ | ability | subject | how good subject $s$ is | all |
| $\beta_n$ | difficulty | item | how hard item $n$ is | 1PL, 2PL, $\beta^3$ |
| $\alpha_n$ | discrimination | item | how sharply item $n$ separates strong from weak | 2PL, $\beta^3$ only |

1PL has two latents (ability, difficulty). 2PL and $\beta^3$ add discrimination. Non-parametric IRT uses only the sum score.

## The models

What we want is the posterior $p(\theta, \beta, \alpha \mid X)$. A point estimate of $\theta$ is not enough. The ranking is a function of uncertain latents, so we need a *distribution* over them to get error bars, rank CIs, and "model $i$ beats model $j$" probabilities.

- posterior **mean** $\mathbb{E}[\theta_s \mid X]$: the ranking score.
- posterior **spread** (quantile, HDI): the error bar on that score.
- posterior **samples**: rank CIs and $P(\mathrm{rank} \le k)$ via per-draw argsort.

Each model specifies the two ingredients that define the posterior via Bayes' rule:

- **Likelihood** $p(X \mid \theta, \beta, \alpha)$: the data-generating story.
- **Priors** $p(\theta), p(\beta), p(\alpha)$: before-data beliefs. Also fixes scale and support (e.g. $\alpha > 0$).

**Vague vs hierarchical priors.** All models below use vague (flat) priors with hard-coded hyperparameters, e.g. $\theta_s \sim \mathcal{N}(0, 1)$. A hierarchical prior instead learns those hyperparameters from data: $\theta_s \sim \mathcal{N}(\mu_\theta, \sigma_\theta)$, with $\mu_\theta, \sigma_\theta$ themselves drawn from priors. This is what `py-irt`'s `hierarchical` model does {cite}`Lalor2019EMNLP`. Useful when subjects come from a structured population.

The posterior itself is intractable (non-conjugate, high-dimensional). Two families of algorithms reach it. SVI approximates it with a tractable family $q_\phi$ (the *guide*) tuned by ELBO maximisation. NUTS draws exact samples and needs no guide.

### 1-parameter logistic (1PL)

**Likelihood.** A subject passes if its ability beats the item's difficulty:

$$P(X_{s,n} = 1 \mid \theta_s, \beta_n) \;=\; \sigma(\theta_s - \beta_n), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.$$

**Priors** (Normal latents):

$$\theta_s \sim \mathcal{N}(0,\,1), \qquad \beta_n \sim \mathcal{N}(0,\,\sigma_\beta).$$

**Guide** (mean-field, independent Normal factors):

$$q(\theta, \beta) \;=\; \prod_s \mathcal{N}(\mu_{\theta,s}, \sigma_{\theta,s}) \;\cdot\; \prod_n \mathcal{N}(\mu_{\beta,n}, \sigma_{\beta,n}).$$

**Output**: $\hat\theta_s = \mu_{\theta,s}$, $\hat\beta_n = \mu_{\beta,n}$.

**Use when**: $S$ is small (tens). Fewer parameters, more stable {cite}`Schroeders2025AMPPS`.

### 2-parameter logistic (2PL)

Each item now has its own slope $\alpha_n$: steep means sharply discriminating, flat means uninformative.

**Likelihood.**

$$P(X_{s,n} = 1 \mid \theta_s, \alpha_n, \beta_n) \;=\; \sigma\!\big(\alpha_n (\theta_s - \beta_n)\big).$$

**Priors** (LogNormal on $\alpha$ to keep it positive):

$$\theta_s \sim \mathcal{N}(0,\,1), \qquad \beta_n \sim \mathcal{N}(0,\,\sigma_\beta), \qquad \alpha_n \sim \mathrm{LogNormal}(0,\,\sigma_\alpha).$$

**Guide** (mean-field):

$$q(\theta, \beta, \alpha) \;=\; \prod_k \mathcal{N}(\mu_k, \sigma_k) \qquad \text{(LogNormal factor for }\alpha\text{)}.$$

**Output**: $\hat\theta_s = \mu_{\theta,s}$, $\hat\beta_n = \mu_{\beta,n}$, $\hat\alpha_n = \exp(\mu_{\alpha,n})$.

:::{tip}
**Why LogNormal on $\alpha$?** A negative slope would mean strong subjects do worse, which breaks the IRT story. LogNormal lives on $(0, \infty)$.
:::

**Use when**: $S$ in the hundreds. Default in [py-irt](https://github.com/nd-ball/py-irt) {cite}`Lalor2019EMNLP`.

**3PL** adds a guessing floor $c_n$: $P = c_n + (1-c_n)\,\sigma(\alpha_n(\theta - \beta))$. Multiple-choice only.

### $\beta^3$-IRT (continuous responses)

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

The **Item Characteristic Curve (ICC)** is $\theta \mapsto \mathbb{E}[X_{s,n} \mid \theta]$ at fixed item $n$. In 2PL it is always a sigmoid (slope $\alpha_n$, midpoint $\beta_n$). $\beta^3$-IRT admits a richer family:

| $\alpha_n$ | ICC shape | Meaning |
|---|---|---|
| $\alpha_n > 1$ | sigmoid | standard discriminating item |
| $\alpha_n = 1$ | parabola, vertex at 0.5 | medium discrimination |
| $0 < \alpha_n < 1$ | anti-sigmoid | weak discrimination |
| $\alpha_n < 0$ | **mirrored** | **flags noisy or mis-labelled items** |

The sign-flip in the last row is a genuine non-identifiability, not just a diagnostic. Joint SVI can drift into the mirror mode and needs a dedicated alternating-update schedule to stay on the correct branch {cite}`Chen2019AISTATS`.

### Non-parametric IRT: the Mokken $H$ diagnostic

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

| $H$ | Quality |
|---|---|
| $< 0.3$ | not a scale |
| $[0.3, 0.4)$ | weak |
| $[0.4, 0.5)$ | medium |
| $\ge 0.5$ | strong |

Item-level $H_i < 0.3$ flags a bad item (not driven by $\theta$, e.g. noisy or measuring something else). Scale-level $H < 0.3$ flags a bad benchmark (multi-dimensional, no single ability to estimate). Rolling $H$ from scratch is around 20 lines.

## Conclusions

- **1PL** is the right default in subject-poor regimes {cite}`Schroeders2025AMPPS`.
- **2PL** adds per-item discrimination at the cost of needing more subjects {cite}`Lalor2019EMNLP`.
- **$\beta^3$-IRT** {cite}`Chen2019AISTATS` is the native model for continuous $(0, 1)$ responses. Negative $\alpha_n$ flags noisy items, but the sign-flip is also a non-identifiability that needs a dedicated optimisation schedule.
- **Non-parametric IRT** is mostly historical as a ranking method. Its **Mokken $H$ coefficient** {cite}`Mokken1971Book,Sijtsma2002Book` is the standard unidimensionality check for any IRT model. Keep it as a diagnostic gate.
- Every parametric model above defines a posterior but does not *compute* it. Inference machinery and error bars are separate concerns.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
