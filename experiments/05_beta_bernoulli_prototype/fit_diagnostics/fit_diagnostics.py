import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Beta-Bernoulli (ZIB) Fit Diagnostics

    **Question:** how well does the zero-inflated Beta-1PL likelihood
    fit each `(subject, route)` cell?

    Beta-Bernoulli is a mixture of a Bernoulli at 0 and a Beta on
    (0, 1):

    - `P(X = 0)        = pi0_n`
    - `P(X = x | x>0)  = (1 - pi0_n) * Beta(x; mu * phi_n, (1 - mu) *
      phi_n)` where `mu = sigmoid(theta_s - b_n)`.

    Per-route `pi0_n` carries the catastrophic-failure rate; per-route
    `phi_n` carries the dispersion of the surviving Beta. The ZIB mean
    is `E[X_{s,n}] = (1 - pi0_n) * mu_{s,n}`, which is what we score
    `X_obs` against in the diagnostics below.

    Anchor: default `beta_bernoulli.yaml` (`epochs=1000, lr=0.1,
    lr_decay=0.975, priors=hierarchical`,
    `phi_per_item=true, pi0_per_item=true`), single seed.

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
        / "outputs/experiments/05_beta_bernoulli_prototype/fit_diagnostics/sweep"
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
    subject_id_to_name = {
        s.eval_dir: s.team_name for s in dataset.metas_dict["submissions"]
    }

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

    # Per-item phi rides on RankingResult.discriminations (matches BetaIrt
    # convention); per-item pi0 is persisted by __main__.py to pi0.csv
    # with the dataset's item ids in the file. Both fall back to global
    # scalars on the legacy code path.
    if result.discriminations is not None:
        phi = (
            pd.Series(result.discriminations, index=result.item_ids)
            .reindex(item_ids)
            .to_numpy(dtype=np.float64)
        )
        phi_summary = (
            f"phi_n: mean={phi.mean():.3f}, std={phi.std():.3f}, "
            f"range=[{phi.min():.3f}, {phi.max():.3f}]"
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
        pi0_summary = f"pi0={pi0:.4f} (+/- {pi0_scale:.4f})"
    else:
        pi0_df = pi0_df.set_index("item_id").reindex(item_ids)
        pi0 = pi0_df["pi0_loc"].to_numpy(dtype=np.float64)
        pi0_scale = pi0_df["pi0_scale"].to_numpy(dtype=np.float64)
        pi0_summary = (
            f"pi0_n: mean={pi0.mean():.3f}, std={pi0.std():.3f}, "
            f"range=[{pi0.min():.3f}, {pi0.max():.3f}]"
        )

    X_obs = dataset.response_matrix.astype(np.float64)
    print(
        f"S={X_obs.shape[0]}, N={X_obs.shape[1]}, "
        f"X range [{X_obs.min():.3f}, {X_obs.max():.3f}], "
        f"theta range [{theta.min():.3f}, {theta.max():.3f}], "
        f"b range [{b.min():.3f}, {b.max():.3f}], "
        f"{phi_summary}, {pi0_summary}"
    )
    return (
        X_obs,
        b,
        item_ids,
        phi,
        pi0,
        pi0_scale,
        subject_id_to_name,
        subject_ids,
        theta,
    )


@app.cell
def _(X_obs, b, expit, np, phi, pi0, scipy_beta, theta):
    # Mirror beta_bernoulli.py: cells with X near 0 route through the
    # Bernoulli at pi0_n; the rest go through Beta(mu * phi_n, (1 - mu)
    # * phi_n). The ZIB *mean* is (1 - pi0) * mu, which is what we
    # compare against X_obs in the diagnostic plots below; per-cell
    # log-lik mixes the two branches.
    EPS = 1e-6
    ZERO_CUTOFF = 1e-4
    is_zero = (X_obs <= ZERO_CUTOFF).astype(np.float64)

    mu = expit(theta[:, None] - b[None, :])
    _phi_b = np.asarray(phi)[None, :] if np.ndim(phi) == 1 else phi
    _pi0_b = np.asarray(pi0)[None, :] if np.ndim(pi0) == 1 else pi0
    alpha = np.maximum(mu * _phi_b, EPS)
    beta_param = np.maximum((1.0 - mu) * _phi_b, EPS)

    # ZIB mean = E[X] = (1 - pi0) * mu (the zero-spike contributes 0).
    X_pred = (1.0 - _pi0_b) * mu
    residuals = X_obs - X_pred

    # Log-likelihood: zero cells get log(pi0); non-zero get
    # log(1 - pi0) + log Beta(x; alpha, beta).
    pi0_clipped = np.clip(_pi0_b, 1e-12, 1.0 - 1e-12)
    log_pi0 = np.log(pi0_clipped)
    log_1m_pi0 = np.log1p(-pi0_clipped)
    X_clipped = np.clip(X_obs, EPS, 1.0 - EPS)
    beta_log_pdf = scipy_beta.logpdf(X_clipped, alpha, beta_param)
    log_lik = is_zero * log_pi0 + (1.0 - is_zero) * (log_1m_pi0 + beta_log_pdf)

    # Randomized PIT: zero cells map uniformly into [0, pi0]; non-zero
    # cells into [pi0, 1] via the Beta CDF rescaled to (1 - pi0). This
    # gives a proper PIT for a mixture of a discrete spike and a
    # continuous part. Random draw is fixed-seed for reproducibility.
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

    `MAE` and `RMSE` against the ZIB mean `E[X] = (1 - pi0) * mu`.
    `mean_log_lik` is the per-cell mean of the ZIB log-likelihood
    (mixture of Bernoulli at 0 and Beta on (0, 1)); higher is better.
    `zero_rate_obs` and `zero_rate_pred` show whether the model's
    fitted pi0 reproduces the empirical fraction of zero cells.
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
    metrics
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Residual Distribution

    Histogram of `X_obs - X_pred` (against the ZIB mean) flattened over
    all `(s, n)` cells.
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
    _ax.axvline(
        _mean - _std,
        color="gray",
        linewidth=0.8,
        linestyle="--",
        label=f"+/- 1 Std {_std:.3f}",
    )
    _ax.axvline(_mean + _std, color="gray", linewidth=0.8, linestyle="--")
    _ax.set_xlabel("Residual (X Observed - X Predicted)")
    _ax.set_ylabel("Count")
    _ax.set_title("Residual Distribution")
    _ax.legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Residual Versus Predicted

    Hexbin of residual against the ZIB predicted mean. The cloud should
    narrow toward the corners under a well-calibrated mixture; a band
    that bends toward `-1` near `X_pred = 0` flags items where pi0_n
    over-explains the zero spike.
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
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Probability Integral Transform (Randomized)

    Mixture PIT: zero cells are mapped to `Uniform(0, pi0_n)` and
    non-zero cells to `pi0_n + (1 - pi0_n) * F_Beta(x; alpha, beta)`.
    Under a correctly specified ZIB the histogram of `u` is uniform.
    A single seed feeds the zero-side randomization, so the PIT here
    is reproducible across notebook runs.
    """)
    return


@app.cell
def _(pit, plt):
    _u = pit.flatten()
    _bins = 20
    _expected = _u.size / _bins

    _fig, _ax = plt.subplots(1, 1, figsize=(7, 4))
    _ax.hist(_u, bins=_bins, color="C0", edgecolor="white")
    _ax.axhline(
        _expected,
        color="C3",
        linewidth=1.0,
        linestyle="--",
        label="Uniform Target",
    )
    _ax.set_xlim(0, 1)
    _ax.set_xlabel("PIT Value")
    _ax.set_ylabel("Count")
    _ax.set_title("Randomized PIT Histogram")
    _ax.legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Predicted Versus Real

    Per-cell scatter: `x` is the observed `X_{s,n}`, `y` is the ZIB
    predicted mean `(1 - pi0_n) * sigmoid(theta_s - b_n)`. A perfect
    fit sits on the diagonal.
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
    _ax.plot(
        [0, 1], [0, 1], color="gray", linewidth=0.8, linestyle="--", label="y = x"
    )
    _ax.set_xlim(0, 1)
    _ax.set_ylim(0, 1)
    _ax.set_xlabel("Real Score")
    _ax.set_ylabel("Predicted ZIB Mean")
    _ax.set_title("Predicted Versus Real")
    _ax.text(
        0.03,
        0.97,
        f"Pearson r  = {_r:.3f}\nSpearman rho = {_rho:.3f}",
        transform=_ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "edgecolor": "gray",
            "alpha": 0.9,
        },
    )
    _ax.legend(loc="lower right")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-Subject Mean

    One point per subject: `x = mean_n X_{s,n}` (the avg_epdms baseline
    score), `y = mean_n E[X_{s,n}]`. Cell-level Beta variance averages
    out, so this scatter shows whether the leaderboard signal ZIB puts
    on each subject matches what the simple per-team average says, and
    whether the systematic underprediction seen in Beta-1PL has been
    corrected.
    """)
    return


@app.cell
def _(X_obs, X_pred, np, plt, spearmanr):
    _mean_obs = X_obs.mean(axis=1)
    _mean_pred = X_pred.mean(axis=1)
    _r = float(np.corrcoef(_mean_obs, _mean_pred)[0, 1])
    _rho = float(spearmanr(_mean_obs, _mean_pred).correlation)

    _lo = float(min(_mean_obs.min(), _mean_pred.min()))
    _hi = float(max(_mean_obs.max(), _mean_pred.max()))
    _pad = 0.02 * (_hi - _lo)

    _fig, _ax = plt.subplots(1, 1, figsize=(5.5, 5))
    _ax.scatter(_mean_obs, _mean_pred, s=20, color="C0")
    _ax.plot(
        [_lo - _pad, _hi + _pad],
        [_lo - _pad, _hi + _pad],
        color="gray",
        linewidth=0.8,
        linestyle="--",
        label="y = x",
    )
    _ax.set_xlim(_lo - _pad, _hi + _pad)
    _ax.set_ylim(_lo - _pad, _hi + _pad)
    _ax.set_xlabel("Mean Real Score per Subject")
    _ax.set_ylabel("Mean Predicted Score per Subject")
    _ax.set_title("Per-Subject Mean")
    _ax.text(
        0.03,
        0.97,
        f"Pearson r  = {_r:.3f}\nSpearman rho = {_rho:.3f}",
        transform=_ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "edgecolor": "gray",
            "alpha": 0.9,
        },
    )
    _ax.legend(loc="lower right")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-Subject Residuals

    Mean and std of residuals across routes for each subject, sorted by
    absolute mean residual descending. Subjects at the top are where
    ZIB systematically over- or under-shoots their performance.
    """)
    return


@app.cell
def _(np, pd, residuals, subject_id_to_name, subject_ids):
    _per_subject = pd.DataFrame(
        {
            "team": [subject_id_to_name.get(sid, sid) for sid in subject_ids],
            "mean_residual": residuals.mean(axis=1),
            "std_residual": residuals.std(axis=1),
            "mean_abs_residual": np.abs(residuals).mean(axis=1),
        },
        index=subject_ids,
    )
    _per_subject = _per_subject.sort_values(
        "mean_residual", key=lambda s: s.abs(), ascending=False
    ).reset_index(drop=True)
    _per_subject.index = _per_subject.index + 1
    _per_subject.index.name = "#"
    _per_subject
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-Route Residuals

    Per-route mean / std of residuals plus the fitted phi_n and pi0_n.
    Routes with very small phi_n still have wide Betas (lots of
    interior dispersion); routes with high pi0_n are the ones the model
    flags as failure-prone independent of subject.
    """)
    return


@app.cell
def _(item_ids, np, pd, phi, pi0, residuals):
    _cols = {
        "route": item_ids,
        "mean_residual": residuals.mean(axis=0),
        "std_residual": residuals.std(axis=0),
        "mean_abs_residual": np.abs(residuals).mean(axis=0),
    }
    if np.ndim(phi) == 1:
        _cols["phi_n"] = np.asarray(phi)
    if np.ndim(pi0) == 1:
        _cols["pi0_n"] = np.asarray(pi0)
    _per_item = pd.DataFrame(_cols, index=item_ids)
    _per_item = _per_item.sort_values(
        "mean_residual", key=lambda s: s.abs(), ascending=False
    ).reset_index(drop=True)
    _per_item.index = _per_item.index + 1
    _per_item.index.name = "#"
    _per_item
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-Route Zero-Inflation Pi0

    Histogram of fitted `pi0_n` across routes (per-item mode only).
    Each bar = a route's catastrophic-failure rate. NavHard's
    empirical zero rate is ~14.6%; per-route values typically span a
    much wider range, with a few routes consistently failing >40% of
    the time.
    """)
    return


@app.cell
def _(np, pi0, pi0_scale, plt):
    if np.ndim(pi0) == 1:
        _p = np.asarray(pi0)
        _std = np.asarray(pi0_scale)
        _fig, _ax = plt.subplots(1, 1, figsize=(7, 4))
        _ax.hist(_p, bins=20, color="C0", edgecolor="white")
        _ax.axvline(
            float(_p.mean()),
            color="C3",
            linewidth=1.2,
            label=f"Mean {_p.mean():.3f}",
        )
        _label = (
            f"Per-Route Pi0 (Min {_p.min():.3f}, Max {_p.max():.3f}, "
            f"Mean Posterior Std {_std.mean():.3f})"
        )
        _ax.set_xlabel("Pi0_n")
        _ax.set_ylabel("Count")
        _ax.set_title(_label)
        _ax.legend()
        _fig.tight_layout()
        _out = _fig
    else:
        _out = f"Global pi0 = {float(pi0):.4f} (posterior std {float(pi0_scale):.4f})"
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-Route Precision Phi

    Histogram of fitted `phi_n` across routes (per-item mode only).
    With the zero-spike absorbed by pi0, phi_n typically settles much
    higher than under plain Beta-1PL, meaning the surviving Beta
    concentrates more sharply around its mean.
    """)
    return


@app.cell
def _(np, phi, plt):
    if np.ndim(phi) == 1:
        _p = np.asarray(phi)
        _fig, _ax = plt.subplots(1, 1, figsize=(7, 4))
        _ax.hist(_p, bins=20, color="C0", edgecolor="white")
        _ax.axvline(
            float(_p.mean()),
            color="C3",
            linewidth=1.2,
            label=f"Mean {_p.mean():.3f}",
        )
        _label = f"Per-Route Phi (Min {_p.min():.3f}, Max {_p.max():.3f})"
        _ax.set_xlabel("Phi_n")
        _ax.set_ylabel("Count")
        _ax.set_title(_label)
        _ax.legend()
        _fig.tight_layout()
        _out = _fig
    else:
        _out = f"Global phi = {float(phi):.4f}"
    _out
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
