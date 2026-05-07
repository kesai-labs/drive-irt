import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Beta-Family Fit Accuracy on NavHard

    **Question:** how well does each Beta-family fit (Beta-1PL, Beta3,
    ZIB, ZOIB) reproduce the per-cell NavHard response when scored
    against the model's mean? Per-cell predicted score `X_pred` is the
    posterior mean of the per-cell distribution under the fitted
    parameters:

    - **Beta-1PL**: `X_pred = sigmoid(theta_s - b_n)`
    - **Beta3**: `X_pred = alpha / (alpha + beta_param)` with
      `alpha = (theta/delta)^gamma`,
      `beta_param = ((1-theta)/(1-delta))^gamma`
    - **ZIB**: `X_pred = (1 - pi0_n) * sigmoid(theta_s - b_n)`
    - **ZOIB**: `X_pred = (1 - pi0_n) * (pi1_n + (1 - pi1_n) *
      alpha/(alpha + beta_param))`

    Predictions are averaged across the 5 seeds per algorithm before
    correlating against the observed response matrix `X_obs`. The
    headline number is the per-cell Pearson and Spearman of `X_pred`
    against `X_obs`.

    ## Step 1. Run the sweep

    Run [fits_sweep.sh](../fits_sweep.sh).

    ## Step 2. Inspect
    """)
    return


@app.cell
def _():
    from collections import defaultdict
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from scipy.special import expit
    from scipy.stats import spearmanr

    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import (
        Beta3Irt,
        BetaIrt,
        ZoiBeta3Irt,
        ZoiBetaIrt,
    )

    setup_plot_style()
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return (
        Beta3Irt,
        BetaIrt,
        OmegaConf,
        PROJECT_ROOT,
        ZoiBeta3Irt,
        ZoiBetaIrt,
        defaultdict,
        expit,
        instantiate,
        np,
        pd,
        plt,
        spearmanr,
    )


@app.cell
def _(Beta3Irt, BetaIrt, ZoiBeta3Irt, ZoiBetaIrt):
    # The four stochastic Beta-family fits this notebook scores. Order
    # determines panel order in the predicted-vs-real grid below. Each
    # entry maps to the algo class so the loader below can dispatch via
    # ``algo_cls.RESULT_CLS.load(job_dir)`` and read typed extras
    # (gamma_loc, pi0_loc, ...) directly off the result.
    ALGOS = ["Beta", "Beta3", "ZIB", "ZOIB"]
    ALGO_TO_CLS = {
        "Beta": BetaIrt,
        "Beta3": Beta3Irt,
        "ZIB": ZoiBetaIrt,
        "ZOIB": ZoiBeta3Irt,
    }
    return ALGOS, ALGO_TO_CLS


@app.cell
def _(np):
    EPS = 1e-6

    def _beta3_mean(theta, delta, gamma):
        # Beta3 cell mean is alpha / (alpha + beta_param) under
        # alpha = (theta/delta)^gamma, beta_param = ((1-theta)/(1-delta))^gamma.
        # Lower-clamp the latents to keep the exponentiation finite at the
        # corners; gamma can be a scalar or a length-N vector.
        t = np.clip(theta, EPS, 1 - EPS)[:, None]
        d = np.clip(delta, EPS, 1 - EPS)[None, :]
        g = np.asarray(gamma)[None, :] if np.ndim(gamma) == 1 else gamma
        alpha = np.maximum((t / d) ** g, EPS)
        beta_p = np.maximum(((1 - t) / (1 - d)) ** g, EPS)
        return alpha / (alpha + beta_p)

    return


@app.cell
def _(np, pd):
    def _load_pi(result, name, item_ids):
        # ZIB / ZOIB carry per-item inflation posteriors as pi{0,1}_loc /
        # pi{0,1}_scale arrays on the typed result, aligned with
        # result.item_ids. Reindexed onto the dataset's item order.
        arr = getattr(result, f"{name}_loc")
        return (
            pd.Series(arr, index=result.item_ids)
            .reindex(item_ids)
            .to_numpy(dtype=np.float64)
        )

    def _load_disc(result, item_ids, scalar_field):
        # Per-item gamma_n / phi_n rides on result.discriminations under
        # per-item config; under the global override it lands on the
        # named scalar field (``gamma_loc`` for Beta3 / ZOIB,
        # ``phi_loc`` for Beta / ZIB). Defaults to 1.0 if both are None
        # (legacy runs without the scalar).
        if result.discriminations is not None:
            return (
                pd.Series(result.discriminations, index=result.item_ids)
                .reindex(item_ids)
                .to_numpy(dtype=np.float64)
            )
        val = getattr(result, scalar_field)
        return 1.0 if val is None else float(val)

    def _result_arrays(result, subject_ids, item_ids):
        theta = (
            pd.Series(result.scores, index=result.subject_ids)
            .reindex(subject_ids)
            .to_numpy(dtype=np.float64)
        )
        diff = (
            pd.Series(result.difficulties, index=result.item_ids)
            .reindex(item_ids)
            .to_numpy(dtype=np.float64)
        )
        return theta, diff

    return


@app.cell
def _(
    ALGOS,
    ALGO_TO_CLS,
    OmegaConf,
    PROJECT_ROOT,
    defaultdict,
    expit,
    instantiate,
    np,
):
    MULTIRUN_DIR = PROJECT_ROOT / "outputs/experiments/05_navhard_beta/fits_sweep"

    _job_dirs = sorted(
        d
        for d in MULTIRUN_DIR.iterdir()
        if d.is_dir() and (d / "ranking.csv").exists()
    )
    assert _job_dirs, f"no ranking jobs found in {MULTIRUN_DIR}"

    _full_cfg = OmegaConf.load(_job_dirs[0] / ".hydra" / "config.yaml")
    dataset = instantiate(_full_cfg.datasets)
    dataset.load()
    subject_ids = list(dataset.subject_ids)
    item_ids = list(dataset.item_ids)
    X_obs = dataset.response_matrix.astype(np.float64)

    # Bucket jobs by algorithm class, build per-cell predictions per
    # seed, then average across seeds within each algorithm.
    _preds_by_algo: dict[str, list[np.ndarray]] = defaultdict(list)
    _cls_to_algo = {cls.__name__: name for name, cls in ALGO_TO_CLS.items()}
    for _d in _job_dirs:
        _cfg = OmegaConf.load(_d / ".hydra" / "config.yaml")
        _cls_name = _cfg.ranking_algorithms._target_.split(".")[-1]
        if _cls_name not in _cls_to_algo:
            continue  # skip avg_epdms baseline; it has no per-cell prediction
        _algo = _cls_to_algo[_cls_name]
        _result = ALGO_TO_CLS[_algo].RESULT_CLS.load(_d)
        _theta, _b = _result_arrays(_result, subject_ids, item_ids)
        if _algo == "Beta":
            _x_pred = expit(_theta[:, None] - _b[None, :])
        elif _algo == "Beta3":
            _gamma = _load_disc(_result, item_ids, "gamma_loc")
            _x_pred = _beta3_mean(_theta, _b, _gamma)
        elif _algo == "ZIB":
            _pi0 = _load_pi(_result, "pi0", item_ids)
            _mu = expit(_theta[:, None] - _b[None, :])
            _pi0_b = np.asarray(_pi0)[None, :] if np.ndim(_pi0) == 1 else _pi0
            _x_pred = (1.0 - _pi0_b) * _mu
        elif _algo == "ZOIB":
            _gamma = _load_disc(_result, item_ids, "gamma_loc")
            _pi0 = _load_pi(_result, "pi0", item_ids)
            _pi1 = _load_pi(_result, "pi1", item_ids)
            _mean_beta = _beta3_mean(_theta, _b, _gamma)
            _pi0_b = np.asarray(_pi0)[None, :] if np.ndim(_pi0) == 1 else _pi0
            _pi1_b = np.asarray(_pi1)[None, :] if np.ndim(_pi1) == 1 else _pi1
            _x_pred = (1.0 - _pi0_b) * (_pi1_b + (1.0 - _pi1_b) * _mean_beta)
        else:
            continue
        _preds_by_algo[_algo].append(_x_pred)

    X_pred_by_algo = {
        algo: np.mean(np.stack(_preds_by_algo[algo], axis=0), axis=0)
        for algo in ALGOS
        if _preds_by_algo[algo]
    }
    print(
        f"loaded {sum(len(v) for v in _preds_by_algo.values())} per-cell predictions "
        f"across {len(X_pred_by_algo)} algos. Cell grid: {X_obs.shape}"
    )
    return X_obs, X_pred_by_algo


@app.cell
def _(ALGOS, X_obs, X_pred_by_algo, np, pd, spearmanr):
    _rows = {}
    for _algo in ALGOS:
        _x = X_obs.flatten()
        _y = X_pred_by_algo[_algo].flatten()
        _rows[_algo] = {
            "pearson_r": float(np.corrcoef(_x, _y)[0, 1]),
            "spearman_rho": float(spearmanr(_x, _y).correlation),
            "MAE": float(np.mean(np.abs(_x - _y))),
            "RMSE": float(np.sqrt(np.mean((_x - _y) ** 2))),
        }
    summary = pd.DataFrame(_rows).T
    return (summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-Cell Predicted vs Observed

    Pearson and Spearman of the seed-averaged `X_pred` against `X_obs`
    over the full 91 x 225 cell grid. MAE / RMSE add an absolute-error
    view since correlation alone says nothing about scale calibration.
    """)
    return


@app.cell
def _(summary):
    summary  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Predicted vs Real Scatter

    One panel per algorithm. Hexbin density of `(X_obs, X_pred)`. The
    dashed `y = x` is perfect calibration. A tilt off the diagonal =
    bias; a wide cloud = poor cell-level fit even when the leaderboard
    ranking happens to come out OK.
    """)
    return


@app.cell
def _(ALGOS, X_obs, X_pred_by_algo, np, plt, spearmanr):
    _fig, _axes = plt.subplots(
        1, len(ALGOS), figsize=(4 * len(ALGOS), 4.5), sharey=True
    )
    for _ax, _algo in zip(_axes, ALGOS):
        _x = X_obs.flatten()
        _y = X_pred_by_algo[_algo].flatten()
        _r = float(np.corrcoef(_x, _y)[0, 1])
        _rho = float(spearmanr(_x, _y).correlation)
        _hb = _ax.hexbin(_x, _y, gridsize=40, cmap="viridis", mincnt=1)
        _ax.plot(
            [0, 1], [0, 1],
            color="white", linewidth=0.8, linestyle="--", label="y = x",
        )
        _ax.set_xlim(0, 1)
        _ax.set_ylim(0, 1)
        _ax.set_xlabel("X Observed")
        _ax.set_title(_algo)
        _ax.text(
            0.04,
            0.96,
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
    _axes[0].set_ylabel("X Predicted (Seed Mean)")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
