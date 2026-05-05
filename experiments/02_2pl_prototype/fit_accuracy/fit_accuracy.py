import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2PL Fit Accuracy

    **Question:** how well does the 2PL Bernoulli likelihood reproduce
    the binarized leaderboard, and what does the per-route
    discrimination axis buy us over 1PL?

    The 2PL fit binarizes each cell at `threshold` (default 0.7) and
    models `Y_{s,n} ~ Bernoulli(sigma(a_n * (theta_s - delta_n)))`.
    Headline metrics: accuracy, log-loss, Brier, plus the
    classification-imbalance metrics (precision, recall, F1) and the
    threshold-free AUROC. Reliability diagram and ROC curve check
    calibration and discrimination. Per-subject and per-route tables
    flag rows and columns where the binarized fit is worst; the
    per-route table also surfaces the fitted `a_n` so you can see how
    the slope tracks fit quality.

    Anchor: default `2pl_irt.yaml` (`epochs=1000, num_particles=8,
    lr_decay=0.995, priors=hierarchical, threshold=0.7,
    average_iterate_tail_percentage=0.025`), single seed.

    ## Step 1. Run the sweep

    Run [fit_accuracy_sweep.sh](fit_accuracy_sweep.sh).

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
    from sklearn.metrics import f1_score, roc_auc_score, roc_curve

    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return (
        OmegaConf,
        PROJECT_ROOT,
        RankingResult,
        f1_score,
        instantiate,
        np,
        pd,
        plt,
        roc_auc_score,
        roc_curve,
    )


@app.cell
def _(OmegaConf, PROJECT_ROOT, RankingResult, instantiate, np, pd):
    MULTIRUN_DIR = (
        PROJECT_ROOT
        / "outputs/experiments/02_2pl_prototype/fit_accuracy/sweep"
    )

    # Load the single fit, dataset spec, and threshold from the saved
    # hydra config so the binarization here matches what the algorithm
    # saw at training time.
    _job_dirs = sorted(
        d
        for d in MULTIRUN_DIR.iterdir()
        if d.is_dir() and (d / "ranking.csv").exists()
    )
    assert _job_dirs, f"no ranking jobs found in {MULTIRUN_DIR}"
    _job_dir = _job_dirs[0]
    _full_cfg = OmegaConf.load(_job_dir / ".hydra" / "config.yaml")
    threshold = float(_full_cfg.ranking_algorithms.threshold)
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
    delta = (
        pd.Series(result.difficulties, index=result.item_ids)
        .reindex(item_ids)
        .to_numpy(dtype=np.float64)
    )
    # The whole point of 2PL: route-specific slope a_n. Reload the same
    # way as theta / delta and align to the canonical item order.
    assert result.discriminations is not None, (
        f"job {_job_dir} has no discrimination column; expected a 2PL run"
    )
    disc = (
        pd.Series(result.discriminations, index=result.item_ids)
        .reindex(item_ids)
        .to_numpy(dtype=np.float64)
    )
    X_raw = dataset.response_matrix.astype(np.float64)
    Y_obs = (X_raw >= threshold).astype(np.float64)
    print(
        f"S={Y_obs.shape[0]}, N={Y_obs.shape[1]}, "
        f"threshold={threshold}, pass rate={Y_obs.mean():.3f}"
    )
    print(
        f"discrimination: min={disc.min():.3f}, "
        f"median={np.median(disc):.3f}, max={disc.max():.3f}"
    )
    return Y_obs, delta, disc, item_ids, subject_id_to_name, subject_ids, theta


@app.cell
def _(Y_obs, delta, disc, np, theta):
    # 2PL logits: a_n * (theta_s - delta_n). Broadcast disc over subjects
    # so each route gets its own slope.
    _logits = disc[None, :] * (theta[:, None] - delta[None, :])
    p_pred = 1.0 / (1.0 + np.exp(-_logits))
    Y_hat = (p_pred >= 0.5).astype(np.float64)
    EPS = 1e-12
    _p = np.clip(p_pred, EPS, 1 - EPS)
    log_lik = Y_obs * np.log(_p) + (1 - Y_obs) * np.log(1 - _p)
    return Y_hat, log_lik, p_pred


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Headline Metrics

    `accuracy` is over the binarized matrix at `p_pred >= 0.5`.
    `log_loss` is the per-cell mean negative log Bernoulli likelihood.
    `brier` is the mean squared error between predicted probability and
    binary outcome. `precision`, `recall`, and `f1` are computed on the
    flattened cell-level predictions (positive class = pass). `auroc`
    is threshold-free, ranking pass cells against fail cells by
    predicted probability.
    """)
    return


@app.cell
def _(Y_hat, Y_obs, f1_score, log_lik, np, p_pred, pd, roc_auc_score):
    _y_true = Y_obs.flatten().astype(int)
    _y_hat = Y_hat.flatten().astype(int)
    _p = p_pred.flatten()
    _tp = int(((_y_true == 1) & (_y_hat == 1)).sum())
    _fp = int(((_y_true == 0) & (_y_hat == 1)).sum())
    _fn = int(((_y_true == 1) & (_y_hat == 0)).sum())
    _precision = _tp / (_tp + _fp) if (_tp + _fp) else float("nan")
    _recall = _tp / (_tp + _fn) if (_tp + _fn) else float("nan")
    _f1 = float(f1_score(_y_true, _y_hat, zero_division=0))
    # AUROC is undefined when one class is missing on the flattened cell
    # vector; guard so the cell stays runnable on degenerate matrices.
    if len(np.unique(_y_true)) < 2:
        _auroc = float("nan")
    else:
        _auroc = float(roc_auc_score(_y_true, _p))
    metrics = pd.DataFrame(
        {
            "metric": [
                "accuracy",
                "log_loss",
                "brier",
                "precision",
                "recall",
                "f1",
                "auroc",
            ],
            "value": [
                float((Y_hat == Y_obs).mean()),
                float(-log_lik.mean()),
                float(((Y_obs - p_pred) ** 2).mean()),
                _precision,
                _recall,
                _f1,
                _auroc,
            ],
        }
    ).set_index("metric")
    metrics  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Predicted Probability Distribution

    Histogram of predicted `p = sigma(a_n * (theta_s - delta_n))` over
    all cells. Concentration at the corners means the model is
    confident; mass near 0.5 means it views many cells as a coin flip
    at this latent spread. With 2PL, large `a_n` pushes a route's
    cells toward 0/1, so the corners typically sharpen relative to the
    1PL fit on the same data.
    """)
    return


@app.cell
def _(p_pred, plt):
    _p = p_pred.flatten()
    _fig, _ax = plt.subplots(1, 1, figsize=(7, 4))
    _ax.hist(_p, bins=40, color="C0", edgecolor="white")
    _ax.axvline(
        0.5,
        color="C3",
        linewidth=0.8,
        linestyle="--",
        label="Decision Boundary",
    )
    _ax.set_xlabel("Predicted Probability")
    _ax.set_ylabel("Count")
    _ax.set_title("Predicted Probability Distribution")
    _ax.set_xlim(0, 1)
    _ax.legend()
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Discrimination Distribution

    Histogram of fitted `a_n` across routes. A spike near 1 means the
    route looks 1PL-like (no discrimination effect), large `a_n`
    routes act as sharp thresholds, and `a_n` near 0 means the route
    barely separates subjects. Heavy mass away from 1 is the signal
    that 2PL is doing real work; otherwise the slope is overhead.
    """)
    return


@app.cell
def _(disc, np, plt):
    _fig, _ax = plt.subplots(1, 1, figsize=(7, 4))
    _ax.hist(disc, bins=30, color="C2", edgecolor="white")
    _ax.axvline(
        1.0, color="C3", linewidth=0.8, linestyle="--", label="1PL Reference"
    )
    _ax.axvline(
        np.median(disc),
        color="C1",
        linewidth=0.8,
        linestyle=":",
        label=f"Median {np.median(disc):.2f}",
    )
    _ax.set_xlabel("Per-Route Discrimination $a_n$")
    _ax.set_ylabel("Route Count")
    _ax.set_title("Per-Route Discrimination Distribution")
    _ax.legend()
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Reliability Diagram

    Cells binned by predicted probability into 10 quantile bins. Bin
    point: `(mean p_pred, mean Y_obs)`. A well-calibrated model lies on
    `y = x`: the 30% bin should average a 30% pass rate.
    """)
    return


@app.cell
def _(Y_obs, np, p_pred, plt):
    _p = p_pred.flatten()
    _y = Y_obs.flatten()
    _bins = np.quantile(_p, np.linspace(0, 1, 11))
    _bins[-1] += 1e-9
    _idx = np.digitize(_p, _bins) - 1
    _idx = np.clip(_idx, 0, 9)
    _means_p = np.array([_p[_idx == i].mean() for i in range(10)])
    _means_y = np.array([_y[_idx == i].mean() for i in range(10)])

    _fig, _ax = plt.subplots(1, 1, figsize=(5.5, 5))
    _ax.plot(
        [0, 1], [0, 1], color="gray", linewidth=0.8, linestyle="--", label="y = x"
    )
    _ax.plot(_means_p, _means_y, "o-", color="C0", label="10 Quantile Bins")
    _ax.set_xlim(0, 1)
    _ax.set_ylim(0, 1)
    _ax.set_xlabel("Mean Predicted Probability")
    _ax.set_ylabel("Mean Observed Pass Rate")
    _ax.set_title("Reliability Diagram")
    _ax.legend()
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### ROC Curve

    True-positive rate against false-positive rate as the decision
    boundary on `p_pred` sweeps from 1 to 0. AUROC summarizes the curve
    and is independent of the 0.5 cutoff used for the accuracy /
    precision / recall row above.
    """)
    return


@app.cell
def _(Y_obs, np, p_pred, plt, roc_auc_score, roc_curve):
    _y_true = Y_obs.flatten().astype(int)
    _p = p_pred.flatten()
    if len(np.unique(_y_true)) < 2:
        _fig, _ax = plt.subplots(1, 1, figsize=(5.5, 5))
        _ax.text(0.5, 0.5, "ROC undefined: only one class present",
                 ha="center", va="center", transform=_ax.transAxes)
        _ax.set_axis_off()
    else:
        _fpr, _tpr, _ = roc_curve(_y_true, _p)
        _auc = roc_auc_score(_y_true, _p)
        _fig, _ax = plt.subplots(1, 1, figsize=(5.5, 5))
        _ax.plot(_fpr, _tpr, color="C0", label=f"AUROC {_auc:.3f}")
        _ax.plot(
            [0, 1],
            [0, 1],
            color="gray",
            linewidth=0.8,
            linestyle="--",
            label="Chance",
        )
        _ax.set_xlim(0, 1)
        _ax.set_ylim(0, 1)
        _ax.set_xlabel("False Positive Rate")
        _ax.set_ylabel("True Positive Rate")
        _ax.set_title("ROC Curve")
        _ax.legend(loc="lower right")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-Subject Classification

    Sorted by F1 ascending: subjects whose binarized responses 2PL
    reproduces worst sit at the top. `pass_rate` is the actual
    binarized pass rate per team. F1 is reported with `zero_division=0`,
    so a row with no positives or no predicted positives gets `f1 = 0`.
    """)
    return


@app.cell
def _(
    Y_hat,
    Y_obs,
    f1_score,
    log_lik,
    np,
    pd,
    subject_id_to_name,
    subject_ids,
):
    _y_true = Y_obs.astype(int)
    _y_hat = Y_hat.astype(int)
    _f1 = np.array(
        [
            f1_score(_y_true[s], _y_hat[s], zero_division=0)
            for s in range(_y_true.shape[0])
        ]
    )
    _per_subject = pd.DataFrame(
        {
            "team": [subject_id_to_name.get(sid, sid) for sid in subject_ids],
            "accuracy": (Y_hat == Y_obs).mean(axis=1),
            "f1": _f1,
            "log_loss": -log_lik.mean(axis=1),
            "pass_rate": Y_obs.mean(axis=1),
        },
        index=subject_ids,
    )
    _per_subject = (
        _per_subject.sort_values("f1", ascending=True)
        .reset_index(drop=True)
    )
    _per_subject.index = _per_subject.index + 1
    _per_subject.index.name = "#"
    _per_subject  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-Route Classification

    Same per route, sorted by F1 ascending: routes 2PL fits worst sit
    at the top. The `discrimination` column shows the fitted `a_n`,
    so it's easy to spot whether worst-fit routes are also low-slope
    routes (the model has effectively given up on them) or high-slope
    routes that are still mis-calibrated.
    """)
    return


@app.cell
def _(Y_hat, Y_obs, disc, f1_score, item_ids, log_lik, np, pd):
    _y_true = Y_obs.astype(int)
    _y_hat = Y_hat.astype(int)
    _f1 = np.array(
        [
            f1_score(_y_true[:, n], _y_hat[:, n], zero_division=0)
            for n in range(_y_true.shape[1])
        ]
    )
    _per_item = pd.DataFrame(
        {
            "route": item_ids,
            "accuracy": (Y_hat == Y_obs).mean(axis=0),
            "f1": _f1,
            "log_loss": -log_lik.mean(axis=0),
            "pass_rate": Y_obs.mean(axis=0),
            "discrimination": disc,
        },
        index=item_ids,
    )
    _per_item = (
        _per_item.sort_values("f1", ascending=True)
        .reset_index(drop=True)
    )
    _per_item.index = _per_item.index + 1
    _per_item.index.name = "#"
    _per_item  # noqa: B018
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
