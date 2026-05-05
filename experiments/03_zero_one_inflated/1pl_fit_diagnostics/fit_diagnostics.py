import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1PL Fit Diagnostics on NavHard-Like Synthetic Data

    **Question:** at the best HP from
    [1pl_hp_search](../1pl_hp_search/hp_search.py), how well does the
    1PL Bernoulli likelihood fit the binarized response matrix and
    recover the synthetic ground-truth ability?

    The fit binarizes each cell at `threshold` and models
    `Y_{s,n} ~ Bernoulli(sigmoid(theta_s - b_n))`. Diagnostics below:
    headline classification metrics, residual / calibration plots, and
    a Spearman comparison of fitted vs ground-truth theta.

    ## Step 1. Run the sweep

    Run [fit_diagnostics_sweep.sh](fit_diagnostics_sweep.sh) (after
    filling in the best HP overrides from `1pl_hp_search`).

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
    from scipy.stats import spearmanr
    from sklearn.metrics import (
        accuracy_score,
        brier_score_loss,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return (
        OmegaConf,
        PROJECT_ROOT,
        RankingResult,
        accuracy_score,
        brier_score_loss,
        expit,
        f1_score,
        instantiate,
        log_loss,
        np,
        pd,
        plt,
        precision_score,
        recall_score,
        roc_auc_score,
        spearmanr,
    )


@app.cell
def _(OmegaConf, PROJECT_ROOT, RankingResult, instantiate, np, pd):
    MULTIRUN_DIR = (
        PROJECT_ROOT / "outputs/experiments/03_zero_one_inflated/1pl_fit_diagnostics/sweep"
    )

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
    X_obs = dataset.response_matrix.astype(np.float64)
    Y_obs = (X_obs >= threshold).astype(np.int32)

    print(
        f"S={X_obs.shape[0]}, N={X_obs.shape[1]}, threshold={threshold}, "
        f"empirical zero rate={(X_obs == 0).mean():.3f}, "
        f"binarized positive rate={Y_obs.mean():.3f}, "
        f"theta range [{theta.min():.3f}, {theta.max():.3f}], "
        f"b range [{b.min():.3f}, {b.max():.3f}]"
    )
    return Y_obs, b, gt_beta, gt_theta, item_ids, subject_ids, theta


@app.cell
def _(b, expit, np, theta):
    # 1PL probability per cell.
    prob = expit(theta[:, None] - b[None, :])
    pred = (prob >= 0.5).astype(np.int32)
    return pred, prob


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Headline Classification Metrics

    On the binarized response matrix at the chosen threshold.
    """)
    return


@app.cell
def _(
    Y_obs,
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    pd,
    precision_score,
    pred,
    prob,
    recall_score,
    roc_auc_score,
):
    _y = Y_obs.flatten()
    _p = prob.flatten()
    _yh = pred.flatten()
    metrics = pd.DataFrame(
        {
            "metric": [
                "accuracy", "log_loss", "brier", "precision", "recall", "f1",
                "auroc",
            ],
            "value": [
                accuracy_score(_y, _yh),
                log_loss(_y, _p),
                brier_score_loss(_y, _p),
                precision_score(_y, _yh, zero_division=0),
                recall_score(_y, _yh, zero_division=0),
                f1_score(_y, _yh, zero_division=0),
                roc_auc_score(_y, _p),
            ],
        }
    ).set_index("metric")
    metrics  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Predicted Probability Distribution

    Histogram of `P(Y = 1)` per cell, separated by the binarized
    target. Well-separated histograms = the 1PL ranking is doing its
    job at this threshold.
    """)
    return


@app.cell
def _(Y_obs, plt, prob):
    _p = prob.flatten()
    _y = Y_obs.flatten()

    _fig, _ax = plt.subplots(1, 1, figsize=(7, 4))
    _ax.hist(_p[_y == 0], bins=40, alpha=0.6, label="Y = 0", color="C3")
    _ax.hist(_p[_y == 1], bins=40, alpha=0.6, label="Y = 1", color="C2")
    _ax.axvline(0.5, color="black", linewidth=0.8, linestyle="--")
    _ax.set_xlabel("Predicted P(Y = 1)")
    _ax.set_ylabel("Cell Count")
    _ax.set_title("Predicted Probability by Binarized Target")
    _ax.legend()
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Reliability Diagram

    Bin predicted probabilities into deciles; for each bin plot the
    mean predicted probability against the empirical positive rate. A
    well-calibrated model sits on the diagonal.
    """)
    return


@app.cell
def _(Y_obs, np, plt, prob):
    _p = prob.flatten()
    _y = Y_obs.flatten()

    _bins = np.linspace(0.0, 1.0, 11)
    _ids = np.digitize(_p, _bins) - 1
    _ids = np.clip(_ids, 0, len(_bins) - 2)
    _bin_pred, _bin_obs = [], []
    for _i in range(len(_bins) - 1):
        _mask = _ids == _i
        if _mask.sum() == 0:
            continue
        _bin_pred.append(_p[_mask].mean())
        _bin_obs.append(_y[_mask].mean())

    _fig, _ax = plt.subplots(1, 1, figsize=(5.5, 5))
    _ax.plot([0, 1], [0, 1], color="gray", linewidth=0.8, linestyle="--", label="y = x")
    _ax.plot(_bin_pred, _bin_obs, "o-", color="C0", markersize=6, label="1PL")
    _ax.set_xlim(0, 1)
    _ax.set_ylim(0, 1)
    _ax.set_xlabel("Mean Predicted Probability")
    _ax.set_ylabel("Empirical Positive Rate")
    _ax.set_title("Reliability Diagram")
    _ax.legend(loc="lower right")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Ability Recovery vs Ground Truth

    The synthetic ground-truth `theta_s` is drawn from `Uniform(0, 1)`;
    the fitted `theta_s` lives on the real line. We rank-correlate
    them: Spearman `rho` is invariant to the level shift / scale
    difference and only checks whether the ordering matches. A high
    Pearson `r` would also require the level / scale to align, which
    is meaningful only after a linear-rescale step.
    """)
    return


@app.cell
def _(gt_theta, np, plt, spearmanr, subject_ids, theta):
    # Reindex the ground-truth theta to the dataset's subject order
    # (which matches the fitted theta after the load).
    _gt = np.asarray([gt_theta[int(sid.split("_")[1])] for sid in subject_ids])
    _r = float(np.corrcoef(_gt, theta)[0, 1])
    _rho = float(spearmanr(_gt, theta).correlation)

    _fig, _ax = plt.subplots(1, 1, figsize=(5.5, 5))
    _ax.scatter(_gt, theta, s=20, color="C0")
    _ax.set_xlabel("Ground-Truth Theta")
    _ax.set_ylabel("Fitted Theta")
    _ax.set_title("Ability Recovery")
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
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Difficulty Recovery vs Ground Truth

    Ground-truth `beta_n` is drawn from `Uniform(0, 1)`; higher beta =
    harder route under the synthetic generator. The fitted 1PL `b_n`
    lives on the real line, with higher b = harder under
    `sigmoid(theta - b)`. Both encodings are monotone-increasing in
    "harder", so Spearman should be near +1 if the model is recovering
    item difficulty cleanly.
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
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
