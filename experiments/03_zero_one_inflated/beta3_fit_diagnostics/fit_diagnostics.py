import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Beta3 Fit Diagnostics on NavHard-Like Synthetic Data

    **Question:** at the best HP from
    [beta3_hp_search](../beta3_hp_search/hp_search.py), how well does
    the Beta3-IRT likelihood fit the per-cell continuous response and
    recover the synthetic ground-truth ability?

    Per-cell predicted distribution is `Beta(alpha_{s,n}, beta_{s,n})`
    where `alpha = (theta_s / delta_n) ** gamma_n`,
    `beta = ((1 - theta_s) / (1 - delta_n)) ** gamma_n`. With the
    global gamma override (`gamma_per_item: false`), `gamma_n`
    collapses to a single shared scalar.

    Diagnostics: headline error metrics, residual versus predicted
    (heteroscedasticity), probability integral transform, predicted-
    versus-real, and Spearman vs ground-truth ability.

    ## Step 1. Run the sweep

    Run [fit_diagnostics_sweep.sh](fit_diagnostics_sweep.sh) (after
    filling in the best HP overrides from `beta3_hp_search`).

    ## Step 2. Inspect
    """)
    return


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from scipy.stats import beta as scipy_beta
    from scipy.stats import spearmanr

    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return (
        OmegaConf,
        PROJECT_ROOT,
        RankingResult,
        instantiate,
        np,
        pd,
        plt,
        scipy_beta,
        spearmanr,
    )


@app.cell
def _(OmegaConf, PROJECT_ROOT, RankingResult, instantiate, np, pd):
    MULTIRUN_DIR = (
        PROJECT_ROOT / "outputs/experiments/03_zero_one_inflated/beta3_fit_diagnostics/sweep"
    )

    _job_dirs = sorted(
        d
        for d in MULTIRUN_DIR.iterdir()
        if d.is_dir() and (d / "ranking.csv").exists()
    )
    assert _job_dirs, f"no ranking jobs found in {MULTIRUN_DIR}"
    _job_dir = _job_dirs[0]
    _full_cfg = OmegaConf.load(_job_dir / ".hydra" / "config.yaml")
    dataset = instantiate(_full_cfg.datasets)
    dataset.load()
    subject_ids = list(dataset.subject_ids)
    item_ids = list(dataset.item_ids)
    gt_theta = dataset.metas_dict["ground_truth"]["theta"]
    gt_beta = dataset.metas_dict["ground_truth"]["beta"]

    result = RankingResult.load(_job_dir)
    theta = (
        pd.Series(result.scores, index=result.subject_ids)
        .reindex(subject_ids)
        .to_numpy(dtype=np.float64)
    )
    delta = (
        pd.Series(result.difficulties, index=result.item_ids)
        .reindex(item_ids)
        .to_numpy(dtype=np.float64)
    )
    if result.discriminations is not None:
        gamma = (
            pd.Series(result.discriminations, index=result.item_ids)
            .reindex(item_ids)
            .to_numpy(dtype=np.float64)
        )
        _gamma_summary = (
            f"gamma_n: mean={gamma.mean():.3f}, std={gamma.std():.3f}"
        )
    else:
        _gamma_path = _job_dir / "gamma.txt"
        if _gamma_path.exists():
            _kv = dict(
                line.strip().split("=")
                for line in _gamma_path.read_text().splitlines()
                if "=" in line
            )
            gamma = float(_kv["loc"])
        else:
            gamma = 1.0
        _gamma_summary = f"gamma={gamma:.4f}"

    X_obs = dataset.response_matrix.astype(np.float64)
    print(
        f"S={X_obs.shape[0]}, N={X_obs.shape[1]}, "
        f"X range [{X_obs.min():.3f}, {X_obs.max():.3f}], "
        f"empirical zero rate={(X_obs == 0).mean():.3f}, "
        f"{_gamma_summary}"
    )
    return X_obs, delta, gamma, gt_beta, gt_theta, item_ids, subject_ids, theta


@app.cell
def _(X_obs, delta, gamma, np, scipy_beta, theta):
    EPS = 1e-6
    t = np.clip(theta, EPS, 1 - EPS)[:, None]
    d = np.clip(delta, EPS, 1 - EPS)[None, :]
    g = np.asarray(gamma)[None, :] if np.ndim(gamma) == 1 else gamma
    alpha = np.maximum((t / d) ** g, EPS)
    beta = np.maximum(((1 - t) / (1 - d)) ** g, EPS)
    X_pred = alpha / (alpha + beta)
    residuals = X_obs - X_pred
    X_obs_clipped = np.clip(X_obs, EPS, 1 - EPS)
    pit = scipy_beta.cdf(X_obs_clipped, alpha, beta)
    log_lik = scipy_beta.logpdf(X_obs_clipped, alpha, beta)
    return X_pred, log_lik, pit, residuals


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Headline Metrics

    `MAE` and `RMSE` against the Beta3 mean. `mean_log_lik` is the
    per-cell mean of `log Beta(X_obs; alpha, beta)`; the boundary
    cells (clipped to EPS) can blow up the log-pdf, so a high
    mean_log_lik on zero-inflated data is more "the Beta is
    degenerating to a U-shape" than "the model is calibrated".
    """)
    return


@app.cell
def _(log_lik, np, pd, residuals):
    metrics = pd.DataFrame(
        {
            "metric": ["MAE", "RMSE", "mean_log_lik"],
            "value": [
                float(np.mean(np.abs(residuals))),
                float(np.sqrt(np.mean(residuals ** 2))),
                float(np.mean(log_lik)),
            ],
        }
    ).set_index("metric")
    metrics  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Residual Distribution
    """)
    return


@app.cell
def _(plt, residuals):
    _r = residuals.flatten()
    _mean = float(_r.mean())
    _std = float(_r.std())

    _fig, _ax = plt.subplots(1, 1, figsize=(7, 4))
    _ax.hist(_r, bins=60, color="C0", edgecolor="white")
    _ax.axvline(0, color="black", linewidth=0.8)
    _ax.axvline(_mean, color="C3", linewidth=1.2, label=f"Mean {_mean:+.3f}")
    _ax.axvline(_mean - _std, color="gray", linewidth=0.8, linestyle="--",
                label=f"+/- 1 Std {_std:.3f}")
    _ax.axvline(_mean + _std, color="gray", linewidth=0.8, linestyle="--")
    _ax.set_xlabel("Residual (X Observed - X Predicted)")
    _ax.set_ylabel("Count")
    _ax.set_title("Residual Distribution")
    _ax.legend()
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Residual Versus Predicted
    """)
    return


@app.cell
def _(X_pred, plt, residuals):
    _x = X_pred.flatten()
    _y = residuals.flatten()
    _fig, _ax = plt.subplots(1, 1, figsize=(7, 4.5))
    _hb = _ax.hexbin(_x, _y, gridsize=40, cmap="viridis", mincnt=1)
    _ax.axhline(0, color="white", linewidth=0.8, linestyle="--")
    _ax.set_xlabel("Predicted Mean")
    _ax.set_ylabel("Residual (X Observed - X Predicted)")
    _ax.set_title("Residual Versus Predicted")
    _fig.colorbar(_hb, ax=_ax, label="Cell Count")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Probability Integral Transform

    Under a correct Beta likelihood the histogram is uniform. With 15%
    of cells stamped to exactly 0 (clipped to `EPS=1e-6` before the
    Beta CDF), expect a giant left-edge spike: those cells map to
    `F_Beta(EPS; alpha, beta) ~ 0`. The continuous interior should
    still look uniform if the rest of the fit is well-calibrated.
    """)
    return


@app.cell
def _(pit, plt):
    _u = pit.flatten()
    _bins = 20
    _expected = _u.size / _bins
    _fig, _ax = plt.subplots(1, 1, figsize=(7, 4))
    _ax.hist(_u, bins=_bins, color="C0", edgecolor="white")
    _ax.axhline(_expected, color="C3", linewidth=1.0, linestyle="--",
                label="Uniform Target")
    _ax.set_xlim(0, 1)
    _ax.set_xlabel("PIT Value")
    _ax.set_ylabel("Count")
    _ax.set_title("PIT Histogram")
    _ax.legend()
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Predicted Versus Real
    """)
    return


@app.cell
def _(X_obs, X_pred, np, plt, spearmanr):
    _x = X_obs.flatten()
    _y = X_pred.flatten()
    _r = float(np.corrcoef(_x, _y)[0, 1])
    _rho = float(spearmanr(_x, _y).correlation)
    _fig, _ax = plt.subplots(1, 1, figsize=(5.5, 5))
    _ax.scatter(_x, _y, s=4, alpha=0.2, color="C0")
    _ax.plot([0, 1], [0, 1], color="gray", linewidth=0.8, linestyle="--",
             label="y = x")
    _ax.set_xlim(0, 1)
    _ax.set_ylim(0, 1)
    _ax.set_xlabel("Real Score")
    _ax.set_ylabel("Predicted Score")
    _ax.set_title("Predicted Versus Real")
    _ax.text(
        0.03, 0.97,
        f"Pearson r  = {_r:.3f}\nSpearman rho = {_rho:.3f}",
        transform=_ax.transAxes, ha="left", va="top", fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white",
              "edgecolor": "gray", "alpha": 0.9},
    )
    _ax.legend(loc="lower right")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Ability Recovery vs Ground Truth
    """)
    return


@app.cell
def _(gt_theta, np, plt, spearmanr, subject_ids, theta):
    _gt = np.asarray([gt_theta[int(sid.split("_")[1])] for sid in subject_ids])
    _r = float(np.corrcoef(_gt, theta)[0, 1])
    _rho = float(spearmanr(_gt, theta).correlation)
    _fig, _ax = plt.subplots(1, 1, figsize=(5.5, 5))
    _ax.scatter(_gt, theta, s=20, color="C0")
    _ax.set_xlabel("Ground-Truth Theta")
    _ax.set_ylabel("Fitted Theta (in (0, 1))")
    _ax.set_title("Ability Recovery")
    _ax.text(
        0.03, 0.97,
        f"Pearson r  = {_r:.3f}\nSpearman rho = {_rho:.3f}",
        transform=_ax.transAxes, ha="left", va="top", fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white",
              "edgecolor": "gray", "alpha": 0.9},
    )
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Difficulty Recovery vs Ground Truth

    Ground-truth `beta_n` is drawn from `Uniform(0, 1)`; higher beta =
    harder route under the synthetic generator. Beta3's fitted `delta`
    also lives in (0, 1) (sigmoid of the guide's loc), with higher
    delta = harder under `(theta/delta)**gamma`. Both are
    monotone-increasing in "harder", so Spearman should be near +1
    when difficulty is recovered cleanly.
    """)
    return


@app.cell
def _(delta, gt_beta, item_ids, np, plt, spearmanr):
    _gt = np.asarray([gt_beta[int(iid.split("_")[1])] for iid in item_ids])
    _r = float(np.corrcoef(_gt, delta)[0, 1])
    _rho = float(spearmanr(_gt, delta).correlation)
    _fig, _ax = plt.subplots(1, 1, figsize=(5.5, 5))
    _ax.scatter(_gt, delta, s=20, color="C2")
    _ax.set_xlabel("Ground-Truth Beta (Difficulty)")
    _ax.set_ylabel("Fitted Delta (in (0, 1))")
    _ax.set_title("Difficulty Recovery")
    _ax.text(
        0.03, 0.97,
        f"Pearson r  = {_r:.3f}\nSpearman rho = {_rho:.3f}",
        transform=_ax.transAxes, ha="left", va="top", fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white",
              "edgecolor": "gray", "alpha": 0.9},
    )
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
