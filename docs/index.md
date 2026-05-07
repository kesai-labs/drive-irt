---
myst:
  html_meta:
    description: "Documentation for Alpasim Metric."
---

# Leaderboard Design

**Authors:** Long Nguyen, Kashyap Chitta

**Updated:** {sub-ref}`today`

## Preface

This documentation is a technical appendix to the development of a new leaderboard for the NavHard benchmark and the Alpasim competition. It provides the basics needed to understand, develop, and debug the ranking pipeline.

Two research questions form the starting point of this project:

::::{grid} 1 2 2 2
:gutter: 3
:margin: 3 0 3 0

:::{grid-item-card} {octicon}`telescope;1.2em;sd-text-primary` &nbsp; Efficient Evaluation
Can we make the benchmarking of E2E driving models more efficient by keeping only the test routes that meaningfully separate policies, and how aggressively can we trim before the rankings break down?
:::

:::{grid-item-card} {octicon}`trophy;1.2em;sd-text-primary` &nbsp; Comparative Ranking
Can we make the ranking more informative by judging each policy not only on its raw Driving Score but also on how its peers fared on the same routes?
:::

::::

```{include} _includes/structure.md
:parser: myst_parser.sphinx_
```

## Notation

The same symbols recur across sections. Each section reintroduces what it needs, but the table below collects everything in one place for quick reference.

**Indices and the response matrix.**

| Symbol                  | Meaning                                                            |
| ----------------------- | ------------------------------------------------------------------ |
| $S$                     | Number of subjects (driving policies on the leaderboard)           |
| $N$                     | Number of items (routes in the benchmark)                          |
| $s \in \{1, \dots, S\}$ | Subject index                                                      |
| $n \in \{1, \dots, N\}$ | Item index                                                         |
| $X$                     | Response matrix of shape $S \times N$                              |
| $X_{s,n}$               | Score subject $s$ obtained on item $n$ (binary, $[0,1]$, or count) |
| $\bar{X}_s$             | Average Driving Score, $\frac{1}{N}\sum_n X_{s,n}$                 |

**Latents.**

| Symbol                                    | Per                | Meaning                                                            | Models                |
| ----------------------------------------- | ------------------ | ------------------------------------------------------------------ | --------------------- |
| $\theta_s$                                | Subject            | Ability of subject $s$                                             | All                   |
| $\beta_n$                                 | Item               | Difficulty of item $n$                                             | All                   |
| $\alpha_n$                                | Item               | Discrimination of item $n$                                         | 2PL, $\beta^3$, MIRT  |
| $\phi$                                    | Global or item     | Beta dispersion / precision                                        | Beta-IRT              |
| $\pi^0_n,\, \pi^1_n$                      | Item               | Boundary mass at $0$ and $1$                                       | Zero/one inflation    |
| $\vec\theta_s, \vec\beta_n, \vec\alpha_n$ | As scalar versions | Vector latents in $\mathbb{R}^D$ for multi-dimensional skills      | MIRT                  |
| $D$                                       | Global             | Number of latent skill dimensions                                  | MIRT                  |
| $Q \in \{0,1\}^{N \times D}$              | Item-by-skill      | Which skills route $n$ exercises                                   | Confirmatory MIRT     |

**Distributions and link.**

| Symbol                          | Meaning                                                       |
| ------------------------------- | ------------------------------------------------------------- |
| $\sigma(z) = 1 / (1 + e^{-z})$  | Sigmoid (logistic) link                                       |
| $\mathcal{N}(\mu, \sigma^2)$    | Normal with mean $\mu$, variance $\sigma^2$                   |
| $\mathrm{Beta}(a, b)$           | Beta on $(0, 1)$ with shape parameters $a, b > 0$             |
| $\mathrm{LogNormal}$            | Prior for positive-support latents ($\alpha_n$, $\phi$)       |
| $\mathrm{Gamma}(a, b)$          | Hyperprior on precision parameters in hierarchical priors     |

**Posterior estimation.**

| Symbol                                            | Meaning                                                                |
| ------------------------------------------------- | ---------------------------------------------------------------------- |
| $p(\theta, \beta, \alpha \mid X)$                 | Posterior over latents given the response matrix                       |
| $q_\phi$                                          | Variational guide; $\phi$ collects all guide parameters                |
| $\mu_k,\, \sigma_k$                               | Per-latent guide mean and standard deviation                           |
| $\hat\theta_s,\, \hat\beta_n,\, \hat\alpha_n$     | Point estimates (posterior means)                                      |
| $T$                                               | Number of posterior draws (MCMC)                                       |
| $\hat R$                                          | Gelman-Rubin convergence statistic                                     |
| $T_\text{eff}$                                    | Effective sample size after autocorrelation correction                 |

**Goodness of fit.**

| Symbol                       | Meaning                                                              |
| ---------------------------- | -------------------------------------------------------------------- |
| $\hat p_{s,n}$               | Model's expected response in cell $(s, n)$                           |
| $g_{s,n}$                    | Confident-violation indicator on a binary response                   |
| $\tilde g_{s,n}$             | Confident-violation magnitude on a continuous response               |
| $z_{s,n}$                    | Standardised residual used by Outfit and Infit                       |
| $\hat\nu_{s,n}$              | Model-predicted variance in cell $(s, n)$                            |

**Vocabulary.** *Subject* and *driving policy* are interchangeable; *item* and *route* are interchangeable. The first member of each pair is the IRT term, the second is the self-driving term, and the documentation switches between them depending on what is being discussed.

```{toctree}
:hidden:
:glob:
:numbered:
:caption: Preliminary

preliminary/*
```
