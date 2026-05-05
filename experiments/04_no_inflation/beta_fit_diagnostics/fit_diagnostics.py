import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Beta-1PL Fit Diagnostics on Clean 1PL Beta Synthetic Data

    **Question:** at the default `beta_irt.yaml` config, how well does
    the Beta-1PL likelihood fit a clean 1PL Beta response matrix (no
    zero spike, no one spike, every cell strictly in (0, 1)) and
    recover the synthetic ground-truth ability and difficulty? This is
    the well-specified setting: same mean form `sigmoid(theta - b)`
    and same Beta likelihood as the generator. We expect near-uniform
    PIT, Spearman near +1, and fitted `phi_n` clustered around the
    data-generating `phi = 30`.

    Per-cell:
    - `mu_{s, n} = sigmoid(theta_s - b_n)`
    - `obs_{s, n} ~ Beta(mu * phi_n, (1 - mu) * phi_n)`

    With `phi_per_item: true` (the default) each route gets its own
    `phi_n`. The Beta mean `mu` is what we compare against `X_obs` in
    the diagnostic plots.

    ## Step 1. Run the sweep

    Run [fit_diagnostics_sweep.sh](fit_diagnostics_sweep.sh).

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
    from scipy.special import expit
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
        expit,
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
        PROJECT_ROOT / "outputs/experiments/04_no_inflation/beta_fit_diagnostics/sweep"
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
    b = (
        pd.Series(result.difficulties, index=result.item_ids)
        .reindex(item_ids)
        .to_numpy(dtype=np.float64)
    )

    # Per-item phi rides on RankingResult.discriminations under
    # phi_per_item=True; under global phi it lands in phi.txt.
    if result.discriminations is not None:
        phi = (
            pd.Series(result.discriminations, index=result.item_ids)
            .reindex(item_ids)
            .to_numpy(dtype=np.float64)
        )
        phi_summary = (
            f"phi_n: mean={phi.mean():.3f}, range=[{phi.min():.3f}, "
            f"{phi.max():.3f}]"
        )
    else:
        _phi_path = _job_dir / "phi.txt"
        _kv = dict(
            line.strip().split("=")
            for line in _phi_path.read_text().splitlines()
            if "=" in line
        )
        phi = float(_kv["loc"])
        phi_summary = f"phi={phi:.4f}"

    X_obs = dataset.response_matrix.astype(np.float64)
    print(
        f"S={X_obs.shape[0]}, N={X_obs.shape[1]}, "
        f"X range [{X_obs.min():.3f}, {X_obs.max():.3f}], "
        f"empirical zero rate={(X_obs == 0).mean():.3f}, "
        f"empirical one rate={(X_obs == 1).mean():.3f}, "
        f"{phi_summary}"
    )
    return X_obs, b, gt_beta, gt_theta, item_ids, phi, subject_ids, theta


@app.cell
def _(X_obs, b, expit, np, phi, scipy_beta, theta):
    EPS = 1e-6
    mu = expit(theta[:, None] - b[None, :])
    _phi_b = np.asarray(phi)[None, :] if np.ndim(phi) == 1 else phi
    alpha = np.maximum(mu * _phi_b, EPS)
    beta_param = np.maximum((1.0 - mu) * _phi_b, EPS)

    X_pred = mu
    residuals = X_obs - X_pred
    X_clipped = np.clip(X_obs, EPS, 1.0 - EPS)
    pit = scipy_beta.cdf(X_clipped, alpha, beta_param)
    log_lik = scipy_beta.logpdf(X_clipped, alpha, beta_param)
    return X_pred, log_lik, pit, residuals


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Response Distribution

    Histogram of every cell in `X_obs`. With no zero spike and no one
    spike, the distribution is the 1PL Beta generator's bounded shape:
    every cell sits strictly in (0, 1), no exact 0 / 1 mass.
    """)
    return


@app.cell
def _(X_obs, plt):
    _x = X_obs.flatten()
    _fig, _ax = plt.subplots(1, 1, figsize=(7, 4))
    _ax.hist(_x, bins=40, color="C0", edgecolor="white")
    _ax.set_xlim(0, 1)
    _ax.set_xlabel("Response")
    _ax.set_ylabel("Cell Count")
    _ax.set_title(
        f"Response Distribution (Mean {float(_x.mean()):.3f}, "
        f"Std {float(_x.std()):.3f})"
    )
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Headline Metrics

    `MAE` and `RMSE` against the Beta-1PL mean. `mean_log_lik` is the
    per-cell mean of `log Beta(X_obs; mu * phi, (1 - mu) * phi)`. With
    no boundary spikes this is a clean fit-quality signal.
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

    Under a correctly specified Beta likelihood the histogram is
    uniform. Beta-1PL matches the generator here (same `sigmoid(theta
    - b)` mean, same Beta likelihood), so the PIT should be near
    uniform and any systematic deviation is just SVI / sample-size
    noise.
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
    _ax.set_ylabel("Predicted Mean")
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
    ### Per-Route Phi
    """)
    return


@app.cell
def _(np, phi, plt):
    if np.ndim(phi) == 1:
        _p = np.asarray(phi)
        _fig, _ax = plt.subplots(1, 1, figsize=(7, 4))
        _ax.hist(_p, bins=20, color="C0", edgecolor="white")
        _ax.axvline(float(_p.mean()), color="C3", linewidth=1.2,
                    label=f"Mean {_p.mean():.3f}")
        _ax.set_xlabel("Phi_n")
        _ax.set_ylabel("Count")
        _ax.set_title(
            f"Per-Route Phi (Min {_p.min():.3f}, Max {_p.max():.3f})"
        )
        _ax.legend()
        _fig.tight_layout()
        _out = _fig
    else:
        _out = f"Global phi = {float(phi):.4f}"
    _out  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Ability Recovery vs Ground Truth

    Synthetic ground-truth `theta_s ~ Uniform(0, 1)`; fitted theta
    lives on the real line via `mu = sigmoid(theta - b)`. Spearman rho
    is the rank-only comparison.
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
    _ax.set_ylabel("Fitted Theta")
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

    Ground-truth `beta_n ~ Uniform(0, 1)`; higher beta = harder route.
    Beta-1PL's fitted `b_n` lives on the real line via
    `mu = sigmoid(theta - b)`, with higher b = harder. Both are
    monotone-increasing in difficulty so Spearman should be near +1
    when difficulty is recovered.
    """)
    return


@app.cell
def _(b, gt_beta, item_ids, np, plt, spearmanr):
    _gt = np.asarray([gt_beta[int(iid.split("_")[1])] for iid in item_ids])
    _r = float(np.corrcoef(_gt, b)[0, 1])
    _rho = float(spearmanr(_gt, b).correlation)
    _fig, _ax = plt.subplots(1, 1, figsize=(5.5, 5))
    _ax.scatter(_gt, b, s=20, color="C2")
    _ax.set_xlabel("Ground-Truth Beta (Difficulty)")
    _ax.set_ylabel("Fitted b")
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
