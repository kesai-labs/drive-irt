import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # BetaBernoulli (ZIB) Fit Diagnostics on NavHard-Like Synthetic Data

    **Question:** at the default `zoi_beta_irt.yaml` config, how well
    does the zero-inflated Beta-1PL likelihood fit the synthetic
    response matrix and recover the ground-truth ability?

    Per-cell:
    - `P(X = 0)        = pi0_n`
    - `P(X = x | x>0)  = (1 - pi0_n) * Beta(x; mu * phi_n, (1 - mu) *
      phi_n)` where `mu = sigmoid(theta_s - b_n)`.

    The ZIB mean is `E[X_{s,n}] = (1 - pi0_n) * mu_{s,n}`, which is what
    we compare against `X_obs` in the diagnostics below. The Spearman
    recovery cell at the bottom answers the question that matters for
    leaderboard use: does ZIB still recover ability ranking when the
    response matrix is dirty?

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
        PROJECT_ROOT
        / "outputs/experiments/03_zero_one_inflated/betabernoulli_fit_diagnostics/sweep"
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

    # Per-item phi rides on RankingResult.discriminations; per-item pi0
    # is persisted to pi0.csv by __main__.py with the dataset's item ids.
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

    pi0_df = pd.read_csv(_job_dir / "pi0.csv")
    if list(pi0_df["item_id"]) == ["__global__"]:
        pi0 = float(pi0_df["pi0_loc"].iloc[0])
        pi0_scale = float(pi0_df["pi0_scale"].iloc[0])
        pi0_summary = f"pi0={pi0:.4f}"
    else:
        pi0_df = pi0_df.set_index("item_id").reindex(item_ids)
        pi0 = pi0_df["pi0_loc"].to_numpy(dtype=np.float64)
        pi0_scale = pi0_df["pi0_scale"].to_numpy(dtype=np.float64)
        pi0_summary = (
            f"pi0_n: mean={pi0.mean():.3f}, range=[{pi0.min():.3f}, "
            f"{pi0.max():.3f}]"
        )

    X_obs = dataset.response_matrix.astype(np.float64)
    print(
        f"S={X_obs.shape[0]}, N={X_obs.shape[1]}, "
        f"empirical zero rate={(X_obs == 0).mean():.3f}, "
        f"{phi_summary}, {pi0_summary}"
    )
    return (
        X_obs,
        b,
        gt_beta,
        gt_theta,
        item_ids,
        phi,
        pi0,
        pi0_scale,
        subject_ids,
        theta,
    )


@app.cell
def _(X_obs, b, expit, np, phi, pi0, scipy_beta, theta):
    # Mirror beta_bernoulli.py: cells with X near 0 route through the
    # Bernoulli at pi0_n; the rest go through Beta(mu * phi_n, (1 - mu)
    # * phi_n). The ZIB mean is (1 - pi0) * mu, which is what we score
    # X_obs against in the diagnostic plots.
    EPS = 1e-6
    ZERO_CUTOFF = 1e-4
    is_zero = (X_obs <= ZERO_CUTOFF).astype(np.float64)

    mu = expit(theta[:, None] - b[None, :])
    _phi_b = np.asarray(phi)[None, :] if np.ndim(phi) == 1 else phi
    _pi0_b = np.asarray(pi0)[None, :] if np.ndim(pi0) == 1 else pi0
    alpha = np.maximum(mu * _phi_b, EPS)
    beta_param = np.maximum((1.0 - mu) * _phi_b, EPS)

    X_pred = (1.0 - _pi0_b) * mu
    residuals = X_obs - X_pred

    pi0_clipped = np.clip(_pi0_b, 1e-12, 1.0 - 1e-12)
    log_pi0 = np.log(pi0_clipped)
    log_1m_pi0 = np.log1p(-pi0_clipped)
    X_clipped = np.clip(X_obs, EPS, 1.0 - EPS)
    beta_log_pdf = scipy_beta.logpdf(X_clipped, alpha, beta_param)
    log_lik = is_zero * log_pi0 + (1.0 - is_zero) * (log_1m_pi0 + beta_log_pdf)

    _rng = np.random.default_rng(0)
    pit_zero = _rng.uniform(0.0, pi0_clipped, size=X_obs.shape)
    pit_nonzero = pi0_clipped + (1.0 - pi0_clipped) * scipy_beta.cdf(
        X_clipped, alpha, beta_param
    )
    pit = np.where(is_zero == 1, pit_zero, pit_nonzero)
    return X_pred, is_zero, log_lik, pit, residuals


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Headline Metrics

    `MAE` and `RMSE` against the ZIB mean. `mean_log_lik` is the
    per-cell average ZIB log-likelihood; higher is better.
    `zero_rate_pred` is the per-cell average of `pi0_n` and should be
    close to the empirical zero rate if the spike model is fitting.
    """)
    return


@app.cell
def _(is_zero, log_lik, np, pd, pi0, residuals):
    _pi0_b = np.asarray(pi0)[None, :] if np.ndim(pi0) == 1 else pi0
    metrics = pd.DataFrame(
        {
            "metric": [
                "MAE",
                "RMSE",
                "mean_log_lik",
                "zero_rate_obs",
                "zero_rate_pred",
            ],
            "value": [
                float(np.mean(np.abs(residuals))),
                float(np.sqrt(np.mean(residuals ** 2))),
                float(np.mean(log_lik)),
                float(is_zero.mean()),
                float(np.broadcast_to(_pi0_b, is_zero.shape).mean()),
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
    _ax.set_xlabel("Predicted ZIB Mean")
    _ax.set_ylabel("Residual (X Observed - X Predicted)")
    _ax.set_title("Residual Versus Predicted")
    _fig.colorbar(_hb, ax=_ax, label="Cell Count")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Probability Integral Transform (Randomized)

    Mixture PIT: zero cells map uniformly into `[0, pi0_n]`; non-zero
    cells map into `[pi0_n, 1]` via `pi0_n + (1 - pi0_n) * F_Beta(x;
    alpha, beta)`. Under a correctly specified ZIB the histogram is
    uniform.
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
    _ax.set_title("Randomized PIT Histogram")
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
    _ax.set_ylabel("Predicted ZIB Mean")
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
    ### Per-Route Pi0
    """)
    return


@app.cell
def _(np, pi0, pi0_scale, plt):
    if np.ndim(pi0) == 1:
        _p = np.asarray(pi0)
        _std = np.asarray(pi0_scale)
        _fig, _ax = plt.subplots(1, 1, figsize=(7, 4))
        _ax.hist(_p, bins=20, color="C0", edgecolor="white")
        _ax.axvline(float(_p.mean()), color="C3", linewidth=1.2,
                    label=f"Mean {_p.mean():.3f}")
        _ax.set_xlabel("Pi0_n")
        _ax.set_ylabel("Count")
        _ax.set_title(
            f"Per-Route Pi0 (Min {_p.min():.3f}, Max {_p.max():.3f}, "
            f"Mean Posterior Std {_std.mean():.3f})"
        )
        _ax.legend()
        _fig.tight_layout()
        _out = _fig
    else:
        _out = f"Global pi0 = {float(pi0):.4f} (posterior std {float(pi0_scale):.4f})"
    _out  # noqa: B018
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

    Synthetic ground-truth `theta_s ~ Uniform(0, 1)`; fitted theta lives
    on the real line. Spearman rho is the rank-only comparison and is
    the apples-to-apples summary across 1PL, Beta3, and BetaBernoulli
    on this same dataset.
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
    BetaBernoulli's fitted `b_n` lives on the real line via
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
