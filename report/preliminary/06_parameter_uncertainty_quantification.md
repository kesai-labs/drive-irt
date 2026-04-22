# IRT: Parameter Uncertainty Quantification

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Overview

A fitted IRT model returns point estimates $\hat\theta, \hat\beta, \hat\alpha$. A rank-order comparison of systems needs two things on top: **parameter uncertainty** (an error bar on each $\hat\theta_s$) and **ranking uncertainty** (a confidence interval on each rank). This page covers the first.

Five recipes. The first four treat the training pipeline as deterministic and target *data-side* or *posterior* uncertainty given a single fit; the fifth (seed variance) is orthogonal and targets *training-side* uncertainty. Rows below are ordered by their payoff-per-effort relative to our current setup (SVI fit via `py-irt`): the top row is the recommended next step, the second row is what we already have, and rows further down require progressively larger detours from the current workflow.

| Recipe                          | Fitter | What it uses                                         | Cost                | Trust assumption               | Adoption cost from our SVI baseline                                    |
| ------------------------------- | ------ | ---------------------------------------------------- | ------------------- | ------------------------------ | ---------------------------------------------------------------------- |
| Non-parametric bootstrap        | Any    | Resample items or subjects                           | $B \times$ one fit  | Rows / columns are i.i.d.      | Wrap the existing SVI fit in a column-resample loop (minor)            |
| Variational per-factor $\sigma$ | SVI    | Guide parameters                                     | Free, from the fit  | Factors are independent        | None: current baseline, but known to under-report spread               |
| Parametric bootstrap            | Any    | Simulate from fitted model                           | $B \times$ one fit  | Model is the truth             | Same loop as non-parametric plus a Beta simulator (minor)              |
| Posterior percentile / HDI      | NUTS   | MCMC draws                                           | One long MCMC run   | Exact in the sample limit      | Swap fitter from SVI to NUTS (major); gold standard for paper figures  |
| Seed variance                   | Any    | Refits over many seeds, aggregated after linking     | $N_\text{seed}$ fits | Seeds proxy training-side noise | None: seed multirun already runs; adds a cross-seed linking step       |

The first row is the single biggest-bang-for-buck change: keep the existing SVI fitter, wrap it in a resample loop, get model-agnostic intervals that do not trust the likelihood form. The mean-field $\sigma$ we already report is cheap but optimistic (under-reports spread by roughly a factor of two in published IRT benchmarks {cite}`Natesan2016FP`), so it is a first-pass signal rather than a paper-grade interval. NUTS is the gold standard but costs a fitter swap. Seed variance is orthogonal to the first four and captures a different source of noise (training path, not data sampling).

## Non-parametric bootstrap

Resample rows or columns of $X$ with replacement, refit, collect replicates. Model-agnostic: does not trust the likelihood form. This is the recommended next step on top of the current SVI fit.

**Algorithm (item bootstrap).** For $b = 1, \dots, B$:

1. Draw $N$ indices $i_1, \dots, i_N$ i.i.d. uniform from $\{1, \dots, N\}$.
2. Refit on the column-subset $X[:, i_{1:N}]$ to obtain $\hat\theta^{(b)}$.

Resample **items** (columns) to answer "what if the benchmark had drawn a different set of routes?". Resample **subjects** (rows) to answer "what if the model pool had been different?". LMSYS Chatbot Arena uses item-bootstrap with $B = 100$ for its LLM leaderboard intervals {cite}`Chiang2024ICML`.

| Piece         | Non-parametric bootstrap                                     |
| ------------- | ------------------------------------------------------------ |
| Requires      | Any fitter; no likelihood assumption                         |
| Produces      | Replicate set; CI by percentile                              |
| Resample unit | Items (benchmark variability) or subjects (pool variability) |
| Typical $B$   | Arena uses $B = 100$; 500+ preferred for papers              |
| Cost          | $B$ full refits                                              |
| Limitations   | Noisy for small $N$; loses items duplicated in a draw        |

## Variational per-factor $\sigma$

Mean-field SVI fits a guide $q_\phi = \prod_k \mathcal{N}(\mu_k, \sigma_k)$ (or LogNormal / logit-Normal factors). The per-factor spread $\sigma_k$ is already a free parameter of the fit, so a Gaussian CI is a one-liner:

$$\mathrm{CI}(\theta_s) \;\approx\; \hat\theta_s \;\pm\; 1.96\, \sigma_{\theta, s}.$$

Cheap and in-band with the fit. This is what we currently report. But mean-field ignores posterior correlations and routinely under-reports spread by roughly a factor of two in published IRT benchmarks {cite}`Natesan2016FP`. Use as a first-pass signal, cross-check with a bootstrap or NUTS for any figure that appears in a paper.

| Piece       | Variational $\sigma$                                                     |
| ----------- | ------------------------------------------------------------------------ |
| Requires    | An SVI fit with a mean-field Normal / logit-Normal guide                 |
| Produces    | Per-factor SE (no correlations captured)                                 |
| Cost        | Zero beyond the fit itself                                               |
| Limitations | Systematically under-reports spread; misses correlations between latents |

## Parametric bootstrap

Resimulate responses from the fitted model, refit, collect replicates. The fitted parameters $(\hat\theta, \hat\beta, \hat\alpha)$ play the role of truth.

**Algorithm.** For $b = 1, \dots, B$:

1. Simulate $X^{(b)}_{s,n} \sim p(\cdot \mid \hat\theta_s, \hat\beta_n, \hat\alpha_n)$ for every $(s, n)$.
2. Refit the model on $X^{(b)}$ to obtain a new estimate $\hat\theta^{(b)}$.

The replicate set $\{\hat\theta^{(b)}\}_{b=1}^B$ yields per-subject percentile CIs:

$$\mathrm{CI}(\theta_s) = \big[Q_{0.025}(\hat\theta_s^{(1:B)}),\; Q_{0.975}(\hat\theta_s^{(1:B)})\big].$$

| Piece             | Parametric bootstrap                                                  |
| ----------------- | --------------------------------------------------------------------- |
| Requires          | A fitted model plus a simulator                                       |
| Produces          | Replicate set; CI by percentile; rank distribution by post-processing |
| Typical $B$       | 500 working minimum, 2000 paper-ready                                 |
| Monte Carlo error | Shrinks as $1/\sqrt{B}$                                               |
| Cost              | $B$ full refits                                                       |
| Limitations       | Underestimates uncertainty if the model is misspecified               |

Well-suited to SVI (seconds per fit), prohibitive with NUTS. Dominated by the non-parametric version when we do not want to bet on the likelihood being correctly specified.

## Posterior credible intervals (NUTS)

Given $T$ NUTS draws $\{\theta^{(t)}\}_{t=1}^T$ (typical: $1000$ warmup, $T = 1000$ kept), every subject's posterior is already available as a sample cloud. Two readouts:

$$\mathrm{Percentile\ CI}_s = \big[Q_{0.025}\big(\theta_s^{(1:T)}\big),\; Q_{0.975}\big(\theta_s^{(1:T)}\big)\big], \qquad \mathrm{HDI}_s = \text{shortest interval containing 95\% of } \theta_s^{(1:T)}.$$

| Piece      | Percentile CI                               | HDI                                                  |
| ---------- | ------------------------------------------- | ---------------------------------------------------- |
| Shape      | 2.5% in each tail, symmetric in probability | Shortest interval with 95% mass                      |
| Best for   | Near-symmetric posteriors                   | Skewed posteriors (e.g. $\alpha_n$ under LogNormal)  |
| Invariance | Invariant to monotone reparameterisation    | Depends on parameterisation                          |
| Routine    | `numpy.percentile`                          | `arviz.hdi`                                          |

Report HDI when the posterior is asymmetric; report percentile when reparameterisation-invariance matters. Requires moving off `py-irt`'s default SVI path onto a NUTS fitter (e.g. NumPyro), so the adoption cost is larger than the two bootstraps, but the resulting intervals are the gold standard for a paper figure.

## Seed variance

The four recipes above target *data-side* uncertainty (bootstraps) or *posterior* uncertainty given a single fit (variational $\sigma$, NUTS). None of them sees the randomness introduced by the training procedure itself: initialisation of variational parameters, SGD/Adam trajectory, data shuffling during the fit. Running the same fit with $N$ different seeds and reading the empirical spread of $\hat\theta^{(s)}$ across seeds targets exactly this axis.

**Algorithm.** For $s = 1, \dots, N_\text{seed}$:

1. Refit the model on the full $X$ with seed $s$.
2. Apply a linking transform to place every seed's parameters on a common scale. For 1PL under a hierarchical prior, this reduces to centring each seed's abilities and difficulties by the same per-seed constant; more care is needed for $\beta^3$-IRT.
3. Per subject, report the mean and an interval over linked abilities: either $\mu \pm z\,\sigma$ or a percentile CI depending on sample size.

The axis is orthogonal to the first four recipes: seed variance captures training-path noise that a single-fit CI cannot see, and data-side CIs capture what a single seed cannot. Both can be reported together.

| Piece         | Seed variance                                                                                  |
| ------------- | ---------------------------------------------------------------------------------------------- |
| Requires      | Multiple independent refits (seed multirun); a linking rule to align scales across seeds       |
| Produces      | Per-subject cross-seed mean and empirical spread (variance, percentile CI, or bootstrap CI)    |
| Typical $N$   | 20 to 30 seeds for stable mean; 5 for sanity check                                             |
| Cost          | $N_\text{seed}$ full refits                                                                    |
| Limitations   | Seeds are not a random sample from any population; misses data-side and hyperparameter variance |

**What the literature says about seed-only intervals.** Four findings frame the tradeoff and none of them argue against reporting seed variance; they argue against reading it as the full uncertainty.

- Training-side variance decomposes. {cite}`Bouthillier2021MLSys` estimated variance contributions in common ML benchmarks and found data split, hyperparameter choice, and weight initialisation usually dominate seed variance. Seed variance is a lower bound on real between-run variability, not an upper bound.
- Single-seed reporting is misleading. {cite}`Picard2021arXiv` scanned 10000 seeds on CIFAR-10 and found that even when variance is modest, outlier seeds routinely produce notably better or worse fits than average. Reporting a single seed or a favourable few overstates what a fresh run would produce.
- Small-$N$ seed reporting needs specialised tools. {cite}`Agarwal2021NeurIPS` (rliable) shows that mean and median across a handful of seeds are statistically unreliable and proposes the interquartile mean with stratified-bootstrap CIs as more robust aggregate metrics. Applicable here because most of our sweeps land in the $N = 5$ to $20$ range.
- Seeds alone do not form a real population. Seed 42 is deterministic, not a draw from a distribution. CIs constructed from seed variance have no clean frequentist interpretation; they describe spread across an arbitrary choice of runs, not a generative process. Reporting them as "spread across seeds" rather than "95% CI" is honest framing.

**Multi-mode risk.** Seed aggregation assumes each refit converges into the same posterior basin up to a benign affine shift. Two failure modes break this. First, mean-field SVI minimises reverse KL, which is mode-seeking: if the posterior has well-separated modes, different seeds can land in different basins, and mean $\pm$ std across basins gives a number that does not correspond to any mode. Second, $\beta^3$-IRT has a discrete likelihood symmetry where flipping $\alpha_n \to -\alpha_n$ and $(\theta_s, \beta_n) \to (1 - \theta_s, 1 - \beta_n)$ leaves the likelihood unchanged; the affine linking step that handles the 1PL shift does not collapse this mirror mode, and seeds that land in the mirror contribute destructive interference when aggregated.

Cheap diagnostics before computing seed statistics: histogram $\hat\alpha_n$ per seed for each item (bimodality at $\pm a$ signals sign-flip); correlate each seed's $\hat\alpha$ vector with a reference seed (strong negative correlation flags a mirror-basin seed); compute Kendall's $W$ across seeds and flag $W \lesssim 0.8$ under a hierarchical prior even after linking.

For 1PL the continuous shift is the only symmetry and linking is sufficient. For $\beta^3$-IRT, add a sign-alignment pass: if $\hat\alpha^{(s)}$ correlates negatively with a reference, flip that seed by $(\alpha, \theta, \beta) \to (-\alpha, 1 - \theta, 1 - \beta)$ before aggregation. If a large fraction of seeds land in the mirror basin, switch to an optimiser schedule designed to guard against it, or to NUTS with careful initialisation.

**Practical use.** Treat seed variance as a complementary diagnostic alongside one of the first four recipes. If seed spread exceeds the posterior CI width, the optimiser is the dominant noise source rather than the data or the model, and posterior-only intervals understate real uncertainty. If seed spread is small compared to the posterior CI, single-seed reporting is defensible. A linking step, plus mode-alignment for $\beta^3$-IRT, is a prerequisite for meaningful seed aggregation.

## Applied to our benchmark (navhard)

Regime: $S \approx 20$ to $50$ planners, $N = 225$ navhard routes (around 900 after expansion to multiple variants per route), continuous EPDMS scores in $[0, 1]$.

Pragmatic recommendation: keep the SVI fitter and use the non-parametric item bootstrap ($B \ge 500$) as the primary parameter CI. Retain the guide $\sigma_k$ as a cheap sanity overlay. Move to NUTS percentile / HDI only for the final paper figure if the bootstrap intervals hint at posterior skew.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
