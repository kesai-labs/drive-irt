import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Beta3 Fit Diagnostics

    **Question:** how well does the Beta3-IRT likelihood fit each
    `(subject, route)` cell?

    Under the AISTATS-paper recipe (per-item discrimination), the
    per-cell predicted distribution is `Beta(alpha_{s,n}, beta_{s,n})`
    where `alpha = (theta_s / delta_n) ** gamma_n`, `beta =
    ((1 - theta_s) / (1 - delta_n)) ** gamma_n`, and the predicted
    mean is `E[X_{s,n}] = alpha / (alpha + beta)`. With the global
    gamma override (`gamma_per_item: false`), `gamma_n` collapses to a
    single shared scalar.

    Diagnostics below: headline error metrics, residual distribution,
    residual versus predicted (heteroscedasticity), probability
    integral transform (the parametric likelihood calibration check),
    reliability diagram, and per-subject / per-item residual aggregates.

    Anchor: default `beta3_irt.yaml` (`epochs=1000, lr=0.01,
    num_particles=8, average_iterate_tail_percentage=0.025`), single
    seed.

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
        PROJECT_ROOT
        / "outputs/experiments/03_beta3_prototype/fit_diagnostics/sweep"
    )

    # Load the single fit and the dataset spec from its hydra config so
    # the response matrix and id ordering match exactly what the model
    # was fitted on.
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

    # Reorder fitted params back to the dataset's natural row / column
    # order; RankingResult.scores arrives sorted best-first.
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
    # Pull per-item gamma_n from RankingResult.discriminations (the
    # AISTATS-paper default), falling back to gamma.txt for the
    # global-gamma override and finally to 1.0 for legacy fixed-gamma
    # runs. Per-item gamma is reordered into dataset.item_ids order so
    # downstream broadcasting lines up with delta.
    if result.discriminations is not None:
        gamma = (
            pd.Series(result.discriminations, index=result.item_ids)
            .reindex(item_ids)
            .to_numpy(dtype=np.float64)
        )
        _gamma_summary = (
            f"gamma_n: mean={gamma.mean():.3f}, std={gamma.std():.3f}, "
            f"range=[{gamma.min():.3f}, {gamma.max():.3f}]"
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
        f"{_gamma_summary}"
    )
    return (
        X_obs,
        delta,
        gamma,
        item_ids,
        result,
        subject_id_to_name,
        subject_ids,
        theta,
    )


@app.cell
def _(X_obs, delta, gamma, np, scipy_beta, theta):
    # Mirror beta3_irt.py's _EPS clipping and gamma broadcast so
    # diagnostics see the exact alpha / beta the likelihood saw at
    # training time. gamma is either a length-N per-item vector (paper
    # default) or a scalar (global override / legacy); both broadcast
    # cleanly against the (S, N) ratio grid.
    EPS = 1e-6
    t = np.clip(theta, EPS, 1 - EPS)[:, None]
    d = np.clip(delta, EPS, 1 - EPS)[None, :]
    g = np.asarray(gamma)[None, :] if np.ndim(gamma) == 1 else gamma
    alpha = np.maximum((t / d) ** g, EPS)
    beta = np.maximum(((1 - t) / (1 - d)) ** g, EPS)
    X_pred = alpha / (alpha + beta)
    residuals = X_obs - X_pred
    # PIT under the model's Beta likelihood. Clip X to keep CDF finite
    # at the corners.
    X_obs_clipped = np.clip(X_obs, EPS, 1 - EPS)
    pit = scipy_beta.cdf(X_obs_clipped, alpha, beta)
    log_lik = scipy_beta.logpdf(X_obs_clipped, alpha, beta)
    return X_pred, log_lik, pit, residuals


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Headline Metrics

    `MAE` and `RMSE` on the original response scale. `mean_log_lik` is
    the per-cell mean of `log Beta(X_obs; alpha, beta)`; higher is
    better.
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
    metrics
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Residual Distribution

    Histogram of `X_obs - X_pred` flattened over all `(s, n)` cells.
    Vertical lines mark the mean (red) and `+/-` 1 std (gray).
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

    Hexbin of residual against predicted mean. Beta variance is largest
    near `E[X] = 0.5` and shrinks at the corners; the cloud should
    therefore narrow toward `0` and `1` if the model's variance shape is
    consistent with the data.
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
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Probability Integral Transform

    For each cell, `u_{s,n} = F_Beta(X_obs; alpha_pred, beta_pred)`.
    Under a correctly specified Beta likelihood the histogram of `u` is
    uniform. Common deviations: U-shape = under-dispersed (predicted
    variance too small), inverted U = over-dispersed, monotone slant =
    systematic bias.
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
    _ax.set_title("PIT Histogram")
    _ax.legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Predicted Versus Real

    Per-cell scatter: `x` is the observed `X_{s,n}`, `y` is the model's
    predicted mean `E[X_{s,n}]`. A perfect fit sits on the diagonal.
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
    _ax.set_ylabel("Predicted Score")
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
    score), `y = mean_n E[X_{s,n}]` (model's mean prediction averaged
    over routes). Cell-level Beta variance averages out, so this scatter
    shows whether the leaderboard signal Beta3 puts on each subject
    matches what the simple per-team average says.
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
    Beta3 systematically over- or under-shoots their performance. Sign
    of `mean_residual` is `X_obs - X_pred`: positive means the model
    under-predicts the team's actual performance.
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

    Same per route, sorted by absolute mean residual descending. Routes
    at the top are the ones whose observed performance distribution
    Beta3 reproduces worst on average.
    """)
    return


@app.cell
def _(gamma, item_ids, np, pd, residuals):
    _cols = {
        "route": item_ids,
        "mean_residual": residuals.mean(axis=0),
        "std_residual": residuals.std(axis=0),
        "mean_abs_residual": np.abs(residuals).mean(axis=0),
    }
    # Surface gamma_n alongside the per-route residuals so it is easy to
    # see whether high-residual routes also have unusual discrimination
    # (negative gamma flags backwards-behaving items per the paper).
    if np.ndim(gamma) == 1:
        _cols["gamma_n"] = np.asarray(gamma)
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
    ### Per-Route Discrimination

    Histogram of fitted `gamma_n` across routes (per-item mode only).
    `gamma_n > 0` is the canonical sigmoid ICC, larger values give
    sharper item characteristic curves; `gamma_n < 0` flips the slope
    and flags routes where stronger subjects do worse than weaker
    subjects, typically a mis-labelled or broken item per the paper.
    """)
    return


@app.cell
def _(gamma, np, plt, result):
    if result.discriminations is not None:
        _g = np.asarray(gamma)
        _std = result.discrimination_uncertainty
        _fig, _ax = plt.subplots(1, 1, figsize=(7, 4))
        _ax.hist(_g, bins=20, color="C0", edgecolor="white")
        _ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        _ax.axvline(
            float(_g.mean()),
            color="C3",
            linewidth=1.2,
            label=f"Mean {_g.mean():+.3f}",
        )
        _label = f"Per-Route Discrimination (Min {_g.min():+.3f}, Max {_g.max():+.3f})"
        if _std is not None:
            _label += f", Mean Posterior Std {_std.mean():.3f}"
        _ax.set_xlabel("Gamma_n")
        _ax.set_ylabel("Count")
        _ax.set_title(_label)
        _ax.legend()
        _fig.tight_layout()
        _out = _fig
    else:
        _out = "Per-Route Discrimination Histogram Skipped (Global Gamma Override)"
    _out
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
