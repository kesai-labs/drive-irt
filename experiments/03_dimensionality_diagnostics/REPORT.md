# Dimensionality Diagnostics: How Many Skills?

**Question.** Does the NavHard response matrix carry signal that a single ability axis cannot capture? If so, how many axes does the data support before the eigenvalue spectrum decays into noise?

This experiment runs two of the three diagnostics from [docs/preliminary/11_multidimensional_skills.md](../../docs/preliminary/11_multidimensional_skills.md). The third, cross-validated log-likelihood across $D = 1, 2, \ldots$, is deferred until an MIRT implementation lands in `alpasim_metric/ranking_algorithms/`.

## Protocol

Three single-seed unidim fits on the live NavHard leaderboard (no team exclusion, no temporal restriction):

- **1PL** at YAML defaults (`ranking_algorithms=1pl_irt`, seed 0).
- **2PL** at YAML defaults.
- **Beta** at YAML defaults.

Run: [script.sh](script.sh). Outputs land at `outputs/experiments/03_dimensionality_diagnostics/{method}/`.

### Diagnostic 1: Residual Correlation Eigenvalues

For each unidim baseline:

1. Reconstruct the predicted matrix $\hat{p}_{s,n}$ from the fitted parameters. 1PL: $\sigma(\theta_s - b_n)$. 2PL: $\sigma(a_n(\theta_s - b_n))$. Beta: $\sigma(\theta_s - b_n)$ (Beta-likelihood mean).
2. Compute residuals $r_{s,n} = X_{s,n} - \hat{p}_{s,n}$, with $X$ binarized for 1PL/2PL and continuous for Beta.
3. Eigendecompose the $N \times N$ Pearson correlation of the residual columns. Report the top eigenvalues and the $\lambda_1 / \lambda_2$ ratio.

A second eigenvalue clearly above the noise floor (or noticeably above 1, the per-column variance under independence) signals a missed second skill.

### Diagnostic 2: Parallel Analysis (Horn 1965)

For each empirical $X$:

1. Compute the eigenvalue spectrum of $\operatorname{corr}(X)$.
2. Permute each column of $X$ independently, recompute the spectrum. Repeat $K = 100$ times.
3. Retain dimension $d$ while the empirical $d$-th eigenvalue exceeds the 95th percentile of the permuted distribution.

Run twice: on binary $X$ (the input to 1PL/2PL after thresholding) and on continuous $X$ (the input to Beta). Comparing the two retained counts isolates whether thresholding itself is swallowing a skill axis.

Per-method drill-down: [notebook.py](notebook.py).

## Headline

(Run [script.sh](script.sh) and [notebook.py](notebook.py); paste the table here.)

| Diagnostic | Input | Retained $D$ | Top Eigenvalue | $\lambda_1 / \lambda_2$ |
|---|---|---:|---:|---:|
| Residual correlation, 1PL fit | binary $X$ | TBD | TBD | TBD |
| Residual correlation, 2PL fit | binary $X$ | TBD | TBD | TBD |
| Residual correlation, Beta fit | continuous $X$ | TBD | TBD | TBD |
| Parallel analysis | binary $X$ | TBD | TBD | TBD |
| Parallel analysis | continuous $X$ | TBD | TBD | TBD |

## Conclusions

(Fill in after the run.)

- ...
- ...
- ...
