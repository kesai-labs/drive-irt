# Extension: Zero and One Inflation

```{include} ../_includes/abstracts/10_zero_inflated_model.md
:parser: myst_parser.sphinx_
```

## Why Beta3-IRT Cannot Absorb Boundary Spikes

NavHard scores live in $[0, 1]$ and are not smoothly distributed across that range. About one route attempt in ten ends with a hard zero (collision, off-road, scene incompletion), and a small share lands at exactly one. The histogram below shows the empirical distribution.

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

Recall the Beta3-IRT shape. Each cell is $\mathrm{Beta}(a_{s,n}, b_{s,n})$ on $(0, 1)$ with

$$a_{s,n} = \left(\tfrac{\theta_s}{\beta_n}\right)^{\alpha_n}, \qquad b_{s,n} = \left(\tfrac{1 - \theta_s}{1 - \beta_n}\right)^{\alpha_n},$$

where $\theta_s$ is the subject's ability, $\beta_n$ is the route's difficulty, and $\alpha_n$ is the route's discrimination. With both shapes at least one, the density vanishes at the endpoints; push a shape below one and it blows up there as a continuous U-shape, never a point mass.

So a Beta cannot place finite mass on $\{0\}$. The only Beta3 knob for chasing the zero spike is to shrink $\alpha_n$, which collapses each per-cell Beta into a U-shape and ruins the interior fit. The fix is to peel each spike off into its own mixture branch, leaving $\alpha_n$ free to shape the interior {cite}`Lambert1992Technometrics,Ospina2010CSDA`.

## Mixture Likelihood

The model decides the score by asking two yes/no questions per cell, then sampling from the interior Beta if neither question fires:


1. With probability $\pi^0_n$, the score is exactly $0$ (catastrophic failure).
2. Otherwise, with probability $\pi^1_n$, the score is exactly $1$ (clean pass).
3. Otherwise, the score is interior and drawn from $\mathrm{Beta}(a_{s,n}, b_{s,n})$ with the standard Beta3-IRT shapes above.

This nested-Bernoulli formulation {cite}`Ospina2010CSDA` keeps each rate $\pi^0_n, \pi^1_n \in (0, 1)$ unconstrained, so the independent Beta priors and the SVI guide factorize cleanly:

$$
\begin{aligned}
\Pr(X_{s,n} = 0) &= \pi^0_n, \\
\Pr(X_{s,n} = 1 \mid X_{s,n} > 0) &= \pi^1_n, \\
\Pr(X_{s,n} = x \mid 0 < X_{s,n} < 1) &= \mathrm{Beta}(x;\, a_{s,n},\, b_{s,n}).
\end{aligned}
$$

Weighting each branch by its probability and using $\mathbb{E}[\mathrm{Beta}(a, b)] = a / (a + b)$ gives the expected score:

$$
\mathbb{E}[X_{s,n}] = (1 - \pi^0_n)\!\left[\pi^1_n + (1 - \pi^1_n)\,\frac{a_{s,n}}{a_{s,n} + b_{s,n}}\right].
$$

The interior branch ranks subjects through $\theta_s$ exactly as in plain Beta3-IRT. The mixture only pulls the boundary mass off; it does not change what the interior fit is doing. Note also that the boundary rates are per route, not per subject.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
