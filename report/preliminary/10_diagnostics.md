# Diagnostics

## Hierarchy-SVI

The name is misleading: this is an optimisation schedule, not a hierarchical prior. Priors are unchanged. "Hierarchy" refers to alternating between the *local* level of the model (per-subject $\theta_s$, per-item $\beta_n$) and the *global* level (per-item discrimination $\alpha_n$, shared across every response to item $n$).

### The sign-flip

$\beta^3$-IRT has a discrete likelihood symmetry: flipping $\alpha_n \to -\alpha_n$ and $(\theta_s, \beta_n) \to (1 - \theta_s, 1 - \beta_n)$ leaves every response probability unchanged. The posterior therefore has two symmetric modes, one on each side of $\alpha = 0$. The consequence for ranking is destructive: if a run lands in the mirror mode, the best subject has $\hat\theta_s \approx 0.1$ instead of $0.9$, and the rank order inverts.

Joint SVI is gradient descent on all latents at once. Early in training $(\theta, \beta)$ sit near $0.5$ and the gradient on $\alpha$ is weak and noisy, so $\alpha_n$ can cross zero and drag the locals into the mirror basin. Once there the ELBO is locally just as high, and the optimiser will not come back.

### The fix

The fix {cite}`Chen2019AISTATS` breaks the joint update into two phases. Freeze $\alpha$ for several SVI steps while $(\theta, \beta)$ concentrate away from $0.5$, then update $\alpha$ once with the locals frozen. The anchoring logic: once $(\theta, \beta)$ have picked a side, the sign of $\alpha$ needed to fit the data is unambiguous, so the $\alpha$-step has a clean ascent direction. The schedule is *preventive*. It keeps training out of the mirror basin, rather than correcting afterwards.

```python
# Hierarchy-SVI: same SVI inner loop as plain SVI, but only a subset of
# phi is trainable at a time. Freezing alpha while (theta, beta) settle
# prevents alpha from drifting across zero into the mirror mode.

for epoch in range(T):
    # --- local phase: learn subject and item latents ---
    # Freeze alpha (turn off its gradients); unfreeze (theta, beta).
    # Run local_iter SVI steps: alpha is held fixed, (theta, beta) update.
    freeze(alpha_params)
    unfreeze(theta_params, beta_params)
    for _ in range(local_iter):                 # beta3_IRT repo: 10
        svi.step(X)                             # one ELBO gradient step

    # --- global phase: learn discrimination ---
    # Flip the freeze pattern; take one SVI step on alpha only.
    freeze(theta_params, beta_params)
    unfreeze(alpha_params)
    svi.step(X)
```

Freezing is implemented by toggling `requires_grad` on the variational parameters each phase.

## Rank stability diagnostics

Three scalar summaries describe the ordering end-to-end, complementing per-subject intervals:

- Kendall $\tau$ between two replicate rankings: fraction of pairs with consistent order, minus the fraction with inverted order. Range $[-1, 1]$.
- Kendall's $W$ across $B$ replicates: global concordance in $[0, 1]$. $W \ge 0.9$ means near-identical orderings across replicates. $W \le 0.5$ means the replicate-level ordering is unstable.
- Per-subject rank entropy $H_s = -\sum_k p_{s,k} \log p_{s,k}$ with $p_{s,k} = P(r_s = k)$. Entropy near $\log S$ means subject $s$'s rank is effectively uniform across replicates.

Two axes of stability are worth reporting side by side: a data-side $W$ from the item bootstrap, and a training-side $W$ from seed refits. If data-side $W$ is high but seed $W$ is low, the optimiser is the dominant noise source rather than the benchmark. {cite}`Goldstein1996JRSSA` makes the broader case that a ranking is useful only to the extent these stability summaries are high; a league table with $W \approx 0.5$ is not a ranking.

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
