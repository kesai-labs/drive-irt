# Extension: Zero and One Inflation

```{include} ../_includes/abstracts/10_zero_inflated_model.md
:parser: myst_parser.sphinx_
```

## Why Beta3-IRT Cannot Absorb Boundary Spikes

NavHard scores live in $[0, 1]$ and are not smoothly distributed across that range. About one route attempt in ten ends with a hard zero (collision, off-road, scene incompletion), and a small share lands at exact one. The histogram below shows the empirical distribution.

```{eval-rst}
.. plot::
   :alt: Histogram of NavHard scores with visible spikes at zero and one
   :caption: NavHard score distribution across all subject-route cells. The bar at zero is the catastrophic-failure spike; the bar at one is the perfect-run spike. Beta3-IRT must fit both spikes through its interior density, which it cannot do.

   import numpy as np
   import matplotlib.pyplot as plt

   from alpasim_metric.common import colors
   from alpasim_metric.common.help import setup_plot_style
   from alpasim_metric.datasets import NavHardLeaderboard

   setup_plot_style()

   ds = NavHardLeaderboard(deduplicate_submissions=True)
   ds.load()
   x = ds.response_matrix.ravel()

   frac_zero = float((x == 0).mean())
   frac_one = float((x == 1).mean())
   frac_interior = 1.0 - frac_zero - frac_one

   fig, ax = plt.subplots(figsize=(6.4, 3.6))
   ax.set_axisbelow(True)
   ax.hist(
       x,
       bins=np.linspace(0, 1, 51),
       color=colors.TASK_COLOR,
       edgecolor="black",
       linewidth=0.9,
       alpha=1.0,
   )
   ax.set_xlabel("Score")
   ax.set_ylabel("Count")
   ax.set_xlim(-0.01, 1.01)

   stats_text = (
       f"frac = 0  {frac_zero:.3f}\n"
       f"frac = 1  {frac_one:.3f}\n"
       f"interior  {frac_interior:.3f}\n"
       f"n         {len(x)}"
   )
   ax.text(
       0.985, 0.95, stats_text,
       transform=ax.transAxes, ha="right", va="top",
       family="monospace", fontsize=9, color="#333333",
       bbox=dict(boxstyle="round,pad=0.4",
                 facecolor="white", edgecolor="#dddddd", linewidth=0.6),
   )
   fig.tight_layout()
```

A short reminder of how Beta3-IRT shapes the per-cell density. Each subject-route cell gets a Beta distribution on $(0, 1)$ with shapes

$$\alpha_{s,n} = \left(\tfrac{\theta_s}{\delta_n}\right)^{\gamma_n}, \qquad \beta_{s,n} = \left(\tfrac{1 - \theta_s}{1 - \delta_n}\right)^{\gamma_n},$$

where $\theta_s$ is subject ability, $\delta_n$ is route difficulty, and $\gamma_n$ is route discrimination. The Beta density is zero at both endpoints whenever its shape parameters are at least one. Push a shape below one and the density blows up at that endpoint, but the resulting Beta is U-shaped, not point-mass-shaped.

Either way, a Beta cannot put finite mass on the single point $\{0\}$. The only knob Beta3-IRT can turn to chase the zero spike is $\gamma_n$ collapsing toward zero, which forces every per-cell Beta into a U-shape and corrupts the interior fit. The fix is to peel each spike off into its own mixture branch, leaving $\gamma_n$ free to shape the interior {cite}`Lambert1992Technometrics,Ospina2010CSDA`.

## Mixture Likelihood

The model decides the score by asking two yes/no questions per cell, then sampling from the interior Beta if neither question fires:

1. With probability $\pi^0_n$, the score is exactly $0$ (catastrophic failure).
2. Otherwise, with probability $\pi^1_n$, the score is exactly $1$ (clean pass).
3. Otherwise, the score is interior and drawn from $\mathrm{Beta}(\alpha_{s,n}, \beta_{s,n})$ with the standard Beta3-IRT shapes above.

This nested-Bernoulli formulation {cite}`Ospina2010CSDA` keeps each rate $\pi^0_n, \pi^1_n \in (0, 1)$ unconstrained, so independent Beta priors and an SVI guide factorize cleanly:

$$
\Pr(X_{s,n} = 0) = \pi^0_n, \qquad
\Pr(X_{s,n} = 1 \mid X_{s,n} > 0) = \pi^1_n, \qquad
\Pr(X_{s,n} = x \mid 0 < X_{s,n} < 1) = \mathrm{Beta}(x;\, \alpha_{s,n},\, \beta_{s,n}).
$$

Per-cell log-likelihood splits into the same three branches:

$$
\ell_{s,n} =
\begin{cases}
\log \pi^0_n & X_{s,n} = 0, \\
\log(1 - \pi^0_n) + \log \pi^1_n & X_{s,n} = 1, \\
\log(1 - \pi^0_n) + \log(1 - \pi^1_n) + \log\mathrm{Beta}(X_{s,n};\, \alpha_{s,n},\, \beta_{s,n}) & 0 < X_{s,n} < 1.
\end{cases}
$$

Three things are worth noting:

- The interior branch ranks subjects through $\theta_s$ exactly as in plain Beta3-IRT. The mixture only pulls the boundary mass off, it does not change what the interior fit is doing.
- Setting $\pi^1_n \equiv 0$ recovers the zero-only form (ZIB) for scoring variants without an upper spike. NavHard's upper-spike share is small but nonzero, so we keep both branches.
- The boundary rates are per route, not per subject. Two routes with identical interior difficulty can still differ in how often they trigger a hard failure.

## Reparameterisations

Several formulations of the boundary process co-exist in the literature. They define the same likelihood and differ only in priors and identifiability. The two that matter here:

**Nested conditional (used here).** Two unconstrained per-route rates $\pi^0_n, \pi^1_n \in (0, 1)$. Independent Beta priors are simple and SVI guides factorize.

**Ability-dependent {cite}`Molenaar2022PMET,ZopluogluLockwood2024JOI`.** The boundary indicator becomes its own IRT response: a graded response model on the three-category variable $\{0, \text{interior}, 1\}$, with per-route thresholds and a discrimination tied to the interior Beta. Strong subjects are explicitly less likely to crash and more likely to top out, so the boundary mass also identifies $\theta_s$.

Two more forms appear in the literature for completeness: a mixed discrete-continuous reparametrisation in $(\alpha_n, \nu_n)$ {cite}`Ospina2010CSDA` that is convenient when only the total boundary mass is informative, and a regression link $\pi^0_n = \mathrm{logit}^{-1}(z_n^\top \beta^0)$ that lets route-level covariates drive the spike rates. The same link-based template appears for one-inflated zero-truncated count responses {cite}`Godwin2024arxiv`.

## Choice for Alpasim

The ability-dependent form extracts more signal: the boundary mass itself helps identify $\theta_s$ instead of being consumed by an unrelated nuisance rate. The cost is that the boundary process and the interior Beta now compete for the same $\theta_s$ signal, identifiability tightens, and the per-route thresholds need an ordering constraint.

Per-route subject counts at NavHard scale are modest (95 subjects, 225 routes), so we use the ability-independent nested-Bernoulli form. It gives the boundary branches enough room to absorb failure-rate variance without letting them tug on the interior ranking.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
