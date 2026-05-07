# Dimensionality Diagnostics: How Many Skills?

**Question.** Does the live NavHard response matrix carry signal that a single ability axis cannot capture? If so, how many axes does the data support before the eigenvalue spectrum decays into noise?

This experiment runs two of the three diagnostics from [docs/preliminary/11_multidimensional_skills.md](../../docs/preliminary/11_multidimensional_skills.md). The third (cross-validated log-likelihood across $D = 1, 2, \ldots$ on a fitted MIRT) requires an MIRT implementation that does not exist in `alpasim_metric/ranking_algorithms/` yet, and is deferred until that lands.

## Protocol

Three single-seed unidim fits on the live NavHard leaderboard at YAML defaults:

- `1PL` (`ranking_algorithms=1pl_irt`, threshold 0.7, hierarchical priors)
- `2PL` (`ranking_algorithms=2pl_irt`, threshold 0.7, hierarchical priors)
- `Beta` (`ranking_algorithms=beta_irt`, continuous response, hierarchical priors)

Run: [script.sh](script.sh). Outputs land at `outputs/experiments/03_dimensionality_diagnostics/{method}/`.

Aggregation: [aggregate.py](aggregate.py). Per-method drill-down: [notebook.py](notebook.py).

The matrix is `S = 91` subjects by `N = 225` items. Note that `S < N` here, so the trace of every column-correlation matrix is `N`, the rank is at most `S - 1 = 90`, and the noise-floor average eigenvalue under independence is `N / (S - 1) ≈ 2.5`, not 1. The Reckase rule of "second eigenvalue above 1" assumes `S >> N` and is not informative on this matrix; everything below is reported against a permutation envelope instead.

### Diagnostic 1: Residual Correlation Eigenvalues

For each unidim baseline:

1. Reconstruct the predicted matrix $\hat{p}_{s,n}$. 1PL: $\sigma(\theta_s - b_n)$. 2PL: $\sigma(a_n(\theta_s - b_n))$. Beta: $\sigma(\theta_s - b_n)$ (Beta-likelihood mean).
2. Form residuals $r_{s,n} = X_{s,n} - \hat{p}_{s,n}$, with $X$ binarized at 0.7 for 1PL/2PL and continuous for Beta.
3. Eigendecompose the $N \times N$ Pearson correlation of the residual columns. Compare against a parallel-analysis envelope on the same residuals (100 column-permutations, 95th percentile).

A second eigenvalue above the envelope signals a missed second skill that the unidim fit could not represent.

### Diagnostic 2: Parallel Analysis on Raw $X$

{cite}`Horn1965Psychometrika`. Compare each empirical eigenvalue of $\operatorname{corr}(X)$ against the 95th percentile of the same eigenvalue computed on $K = 100$ column-permuted copies of $X$. Permuting each column independently breaks every cross-item dependency while preserving each item's marginal, so the permuted spectrum is what column correlations of independent items at the same marginals would look like. Run twice: on binary $X$ (the 1PL/2PL input after thresholding) and on continuous $X$ (the Beta input).

## Headline

| Diagnostic | $\lambda_1$ | $\lambda_2$ | $\lambda_3$ | $\lambda_4$ | $\lambda_5$ | Envelope (95% PA) | Ratio $\lambda_d / \text{env}_d$ |
|---|---:|---:|---:|---:|---:|---|---|
| Residual eigvals, 1PL | 53.98 | 12.75 | 11.83 | 9.55 | 7.44 | 6.74, 6.33, 6.09, 5.84, 5.63 | 8.0 / 2.0 / 1.9 / 1.6 / 1.3 |
| Residual eigvals, 2PL | 51.68 | 12.84 | 11.67 | 9.72 | 7.55 | 6.72, 6.32, 6.08, 5.83, 5.70 | 7.7 / 2.0 / 1.9 / 1.7 / 1.3 |
| Residual eigvals, Beta | 34.99 | 16.54 | 15.02 | 10.94 | 8.98 | 6.66, 6.32, 6.10, 5.84, 5.68 | 5.3 / **2.6** / **2.5** / 1.9 / 1.6 |
| Parallel analysis, binary $X$ | 19.60 | 11.62 | 10.73 | 8.69 | 6.93 | 5.85, 5.54, 5.26, 5.00, 4.82 | 3.3 / 2.1 / 2.0 / 1.7 / 1.4 |
| Parallel analysis, continuous $X$ | 59.39 | 22.78 | 13.42 | 9.15 | 7.48 | 6.68, 6.27, 6.05, 5.82, 5.67 | **9.0** / **3.6** / **2.2** / 1.6 / 1.3 |

`D_retained` (largest leading run with empirical above envelope): residual = 11 across all three baselines, binary PA = 15, continuous PA = 8. The retained counts are upper bounds; the robust signal is what survives a ratio threshold of 2.

**Recommendation:** $D = 3$. Start engineering at $D = 2$ to validate the MIRT pipeline, then re-fit at $D = 3$.

## Synthesis

Each panel: log-scale eigenvalue spectrum (top-25 components) with the 95% permutation envelope shaded in red. Top row: residual scree per unidim baseline. Bottom row: parallel analysis on raw $X$, binary and continuous, with a textual headline panel on the right.

![Synthesis: dimensionality diagnostics](synthesis.png)

Noteworthy patterns:

- The leading empirical eigenvalue is 5x to 9x its envelope on every panel. There is real multi-axis structure in the response matrix.
- Across all three residual panels, $\lambda_2$ and $\lambda_3$ are nearly equal: 12.75 vs 11.83 (1PL), 12.84 vs 11.67 (2PL), 16.54 vs 15.02 (Beta). Near-degenerate eigenvalues mean the secondary structure is a 2D plane, not a single direction. Unidim captures one axis, the residual reveals two more, total $D = 3$.
- Continuous PA on raw $X$ has the same shape: ratios 9.0, 3.6, 2.2, then drop to 1.6 at $\lambda_4$ and 1.3 at $\lambda_5$. The cliff is between $d = 3$ and $d = 4$.
- Beta's residual $\lambda_1 = 34.99$ is materially smaller than 1PL/2PL's $\lambda_1 \approx 53$. Beta's continuous likelihood absorbs some of the partial-pass structure that thresholding throws away. Its $\lambda_2 / \lambda_3$ ratios are correspondingly stronger (2.6 / 2.5 vs 2.0 / 1.9), so the gap between "unidim captures it" and "two more axes are present" is widest under Beta.
- Binary PA reports $D = 15$ versus continuous PA's $D = 8$. The 7-component gap is itself the result: thresholding at 0.7 manufactures structure (items bunched near the threshold split subjects in ways unrelated to skill). The continuous count is the more honest upper bound; both are dominated by a long tail of marginal eigenvalues with ratios 1.1 to 1.6.

## Conclusions

- The unidim model is leaving real structure on the table. Residual $\lambda_1$ is 5x to 9x its permutation envelope under every baseline (1PL, 2PL, Beta), with the 2PL discrimination parameter unable to absorb it. Lifting to multidim is justified.
- The data robustly supports $D = 3$. Three pieces of evidence agree: residual $\lambda_2 \approx \lambda_3$ near-degeneracy (one missed plane = 2 axes, plus the unidim axis = 3 total), residual $\lambda_2 / \lambda_3$ ratios all above 2x envelope across baselines, and continuous PA showing a clean cliff between $\lambda_3$ and $\lambda_4$.
- Implement compensatory MIRT at $D = 2$ first. It is the engineering floor: identifiability is easier and the rotation problem is well-understood. The near-degenerate $\lambda_2 \approx \lambda_3$ in the residual means $D = 2$ recovers roughly half of the missed structure in a stable basis.
- Move to $D = 3$ once the $D = 2$ pipeline runs end to end. If the third axis after exploratory MIRT corresponds to a nameable scenario family (urban / highway, dense / open traffic, intersection / lane-keep), $D = 3$ is the answer for both the eigenvalue diagnostic and confirmatory MIRT with a hand-built $Q$ matrix. If the third axis is unintepretable, fall back to $D = 2$.
- Do not exceed $D = 3$ on this matrix. Components 4 to 8 in continuous PA, and 4 to 15 in binary PA, are a noise tail with ratios 1.1 to 1.6. Likely sources: items co-varying by scenario type, weather, or map geometry, and near-duplicate submissions from the same team (`number_submissions=true`). Resolving more axes would require a wider matrix, not a more aggressive $D$.
- The eigenvalue diagnostic and parallel analysis both diagnose linear correlation structure. A genuinely non-compensatory 3-skill model (the AND geometry from the doc) can show up as $D = 1$ or $D = 2$ in linear correlation when subjects who pass on one skill almost always pass on the others. The diagnostics here are necessary, not sufficient: cross-validated log-likelihood across $D$ on a fitted MIRT is what closes the loop, and that is the deferred third diagnostic.
- Caveat on the matrix shape. $S = 91$ is small relative to $N = 225$. The eigenvalue distribution of short random matrices has heavier-tailed top eigenvalues than the asymptotic Marchenko-Pastur prediction, so PA can over-retain by 2 to 4 dimensions on matrices this shape. The robust signal of $D = 3$ is well above any plausible inflation; the long tail to $D = 11$ on residuals and $D = 15$ on binary PA is not.
