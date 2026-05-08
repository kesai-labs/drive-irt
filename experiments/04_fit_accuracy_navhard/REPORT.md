# Fit Accuracy Diagnostics on NavHard

**Question.** For a single seed at YAML defaults, how close is each fitted model's expected response $\hat p_{s,n}$ to the observed $X_{s,n}$ on the live NavHard leaderboard, and where does each family disagree confidently with the data?

This experiment runs the NavHard-applicable diagnostics from [docs/preliminary/07_goodness_of_fit.md](../../docs/preliminary/07_goodness_of_fit.md). Synthetic data recovery (the first row of the doc 07 table) needs a known ground-truth dataset and is out of scope here. Outfit / infit are deferred.

## Protocol

Six single-seed unidim fits on the live NavHard leaderboard at YAML defaults:

- `1PL` (`ranking_algorithms=1pl_irt`, threshold 0.7, hierarchical priors)
- `2PL` (`ranking_algorithms=2pl_irt`, threshold 0.7, hierarchical priors)
- `Beta` (`ranking_algorithms=beta_irt`, continuous response, hierarchical priors)
- `Beta3` (`ranking_algorithms=beta3_irt`, paper-faithful per-item gamma)
- `ZOIB` (`ranking_algorithms=zoi_beta_irt`, hierarchical priors)
- `ZOIB3` (`ranking_algorithms=zoi_beta3_irt`, paper-faithful per-item gamma)

Run: [script.sh](script.sh). Outputs land at `outputs/experiments/04_fit_accuracy_navhard/{method}/`.

Aggregation: [aggregate.py](aggregate.py). Per-method drilldown: [notebook.py](notebook.py).

The matrix is $S = 91$ subjects by $N = 225$ items.

### Diagnostic 1: Mean Fit, Residual, Reliability

For each method, reconstruct the predicted matrix $\hat p_{s,n}$ and compare against the observed $X_{s,n}$:

- **1PL, 2PL, Beta:** $\hat p_{s,n} = \sigma(a_n (\theta_s - \beta_n))$ with $a_n = 1$ for 1PL and Beta.
- **Beta3:** $\hat p_{s,n} = \sigma(\alpha_n (\operatorname{logit}\theta_s - \operatorname{logit}\beta_n))$ on $\theta, \beta \in (0, 1)$.
- **ZOIB / ZOIB3:** marginal expected response $E[X_{s,n}] = (1 - \pi_0) (\pi_1 + (1 - \pi_1) \mu_{\text{inner}})$ collapses both spikes against the observed $X$.

Three predictive checks per method: per-cell scatter $\hat p$ vs $X$, residual hexbin $X - \hat p$ vs $\hat p$, reliability curve binned into ten equal-mass deciles of $\hat p$.

### Diagnostic 2: Confident Violation g (Binary 1PL / 2PL)

A cell is a confident violation when the 95% per-factor CIs on $\theta_s$ and $\beta_n$ are disjoint and the binarised outcome contradicts the implied ordering:

$$g_{s,n} = \mathbb{1}[q_{97.5}(\theta_s) < q_{2.5}(\beta_n)] \cdot X^{\text{bin}}_{s,n} + \mathbb{1}[q_{2.5}(\theta_s) > q_{97.5}(\beta_n)] \cdot (1 - X^{\text{bin}}_{s,n}).$$

The 95% CI is read off the variational guide as $\hat\mu \pm 1.96\,\hat\sigma$, the Gaussian recipe from [docs/preliminary/06_parameter_uncertainty_quantification.md](../../docs/preliminary/06_parameter_uncertainty_quantification.md). $X^{\text{bin}} = \mathbb{1}[X \geq 0.7]$ matches the dataset threshold the algorithm was fitted on.

### Diagnostic 3: Classification Metrics (Binary 1PL / 2PL)

Treat $X^{\text{bin}}$ as the ground-truth label and $\hat X = \mathbb{1}[\hat p > 0.5]$ as the model's binary prediction. Report accuracy, precision, recall, F1.

### Diagnostic 4: Continuous Violation Magnitude g_tilde (Beta, Beta3, ZOIB, ZOIB3)

Replace each binary indicator on $X$ with the signed gap to the model's expected response:

$$\tilde g_{s,n} = \mathbb{1}[q_{97.5}(\theta_s) < q_{2.5}(\beta_n)] \cdot \max(X_{s,n} - \hat p_{s,n}, 0) + \mathbb{1}[q_{2.5}(\theta_s) > q_{97.5}(\beta_n)] \cdot \max(\hat p_{s,n} - X_{s,n}, 0).$$

Same disjoint-CI gate as $g$. For Beta3 / ZOIB3 the latents live in $(0, 1)$, so the per-factor stds (delta-method propagated by the algorithm) carry directly into the 95% CI on the same scale; CI bounds are clipped to $[0, 1]$ before the comparison.

## Headline

Per-method fit-accuracy summary on the live NavHard leaderboard, single seed at YAML defaults. `disjoint_frac` is the share of cells with non-overlapping 95% CIs on $\theta$ and $\beta$ (only those cells are eligible for $g$ / $\tilde g$). `g_global` and `g_tilde_global` are the per-cell average over $S \times N$. ECE is the mean absolute gap between the binned-mean $\hat p$ and the binned-mean $X$ across the ten reliability deciles.

| Method |  RMSE |   MAE | Disjoint Frac |           Violation | Accuracy |    F1 |   ECE |
| ------ | ----: | ----: | ------------: | ------------------: | -------: | ----: | ----: |
| 1PL    | 0.351 | 0.287 |         0.819 |        0.0563 ($g$) |    0.872 | 0.543 | 0.244 |
| 2PL    | 0.351 | 0.287 |         0.824 |        0.0569 ($g$) |    0.875 | 0.554 | 0.243 |
| Beta   | 0.220 | 0.174 |         0.726 | 0.0819 ($\tilde g$) |      n/a |   n/a | 0.061 |
| Beta3  | 0.221 | 0.173 |         0.437 | 0.0490 ($\tilde g$) |      n/a |   n/a | 0.066 |
| ZOIB   | 0.215 | 0.173 |         0.594 | 0.0383 ($\tilde g$) |      n/a |   n/a | 0.029 |
| ZOIB3  | 0.231 | 0.190 |         0.100 | 0.0019 ($\tilde g$) |      n/a |   n/a | 0.069 |

Fit walltime ranged from 15 minutes (1PL) to 66 minutes (ZOIB3) on this 256-thread box with all six jobs running in parallel.

## Synthesis

Each column is one method. Top row: per-cell scatter of $\hat p$ vs $X$ with the $y = x$ reference. Middle row: residual hexbin $X - \hat p$ vs $\hat p$. Bottom row: reliability curve binned into ten equal-mass deciles of $\hat p$. In-axes stats blocks carry the headline numbers per panel.

![Synthesis: fit accuracy diagnostics on NavHard](synthesis.png)

Noteworthy patterns:

- The two binary families (1PL, 2PL) sit on top of each other on every per-cell metric. Adding the per-item discrimination $a_n$ moves accuracy from 0.872 to 0.875 and F1 from 0.543 to 0.554. The discrimination is not buying meaningful goodness of fit on this matrix.
- Beta-family RMSE (~0.22) is well below 1PL/2PL RMSE (~0.35). The gap is mechanical: 1PL/2PL predict a probability in $[0, 1]$ but compare against a binarised outcome in $\{0, 1\}$, so residuals concentrate at the extremes. RMSE is not directly comparable across the binary / continuous split.
- ZOIB is the strongest continuous fit on this matrix: lowest $\tilde g$ among the families that pay the disjoint-CI cost meaningfully (0.0383 vs Beta 0.0819, Beta3 0.0490) and the lowest ECE overall (0.029). The two boundary spikes absorb mass that would otherwise force $\hat p$ away from the truth.
- ZOIB3 hits the lowest $\tilde g$ overall (0.0019) but only because its disjoint fraction collapses to 10%. The model rarely makes confident orderings, so the gate fires on very few cells. ZOIB3's $\tilde g$ should not be read as a quality signal next to the other rows; its ECE (0.069) sits at the bottom of the continuous family.
- The reliability curves on the bottom row read as: 1PL / 2PL show the typical S shape of binarised IRT under threshold 0.7 (the bottom three deciles undershoot, top three overshoot). Beta / Beta3 / ZOIB sit close to the diagonal across the middle deciles and bend below it past $\hat p \approx 0.7$, the standard signature of a Beta-family overconfident at the upper end. ZOIB3's curve is short because $\hat p$ never spans much of $[0, 1]$.
- Top-row scatter plots show two horizontal bands at $X \in \{0, 1\}$ for the binary families (binarisation artifact) and a diagonal cloud for the four continuous families. The ZOIB column adds a vertical strip at $X = 0$, the zero spike that the model handles separately.
- The same handful of subjects shows up at the top of the per-row $g$ / $\tilde g$ ranking across families: three submissions from team `8b4aa439` and one from `8c94eb94`. These are candidates for the "aberrant driving policy" caveat in doc 07: a corrupted submission or a specialisation the unidim model cannot represent. $g$ alone cannot tell the two apart.

## Conclusions

- Use the binary classification metrics (accuracy 0.87, F1 0.54) as the headline goodness-of-fit number for 1PL / 2PL on this matrix. Per-cell RMSE is dominated by the binarisation, not by model fit.
- ZOIB is the strongest continuous fit on this matrix at single seed: lowest RMSE (0.215), lowest MAE on the continuous family floor (0.173), lowest ECE (0.029), and lowest $\tilde g$ among the families with non-trivial disjoint fraction (0.0383 at 0.594 disjoint frac).
- Beta3 and ZOIB3 under-resolve $\theta$ and $\beta$ on the (0, 1) scale: disjoint fractions 0.44 and 0.10. Their $\tilde g$ numbers are not directly comparable against Beta and ZOIB and should be read alongside the disjoint fraction.
- Reliability curves for the continuous families bend below the diagonal past $\hat p \approx 0.7$. The fit is overconfident on top-end items. Either a per-item dispersion (already in Beta and ZOIB via $\phi_n$) is not enough or a heavier-tailed likelihood would absorb the bend; this is a candidate for follow-up.
- The overlap of top-row $g$ / $\tilde g$ subjects across families flags a small set of submissions that no IRT family in this experiment fits well. Treating those as a label-quality issue (corruption check) is cheaper than treating them as a model-class issue (move to MIRT) and is the next thing to do before re-running this experiment with multidim models.
- Single-seed numbers carry the SVI gradient noise on top of the diagnostic. 2PL, Beta3, and ZOIB3 are the noisiest of the six on cross-seed Spearman at YAML defaults, so the third decimal of any number above is not stable across reruns; refit under multiple seeds before treating tight differences as load-bearing.
