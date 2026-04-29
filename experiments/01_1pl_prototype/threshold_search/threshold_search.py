import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1PL Threshold Search

    **Question:** which binarisation threshold $\tau$ produces the most stable and best-fitting 1PL leaderboard?

    Two objectives swept across $\tau \in \{0.400, 0.425, \dots, 0.900\}$ with 20 seeds per threshold:

    1. **Cross-seed rank stability:** mean pairwise Spearman of subject skill across the 20 seeds. Higher is more stable.
    2. **Person-fit goodness:** $\bar g(\tau) = \frac{1}{20 \cdot SN}\sum_{\text{seed}}\sum_{s,n} g_{s,n}^{(\text{seed})}$ where $g_{s,n}$ flags cells whose binarised outcome contradicts the IRT ordering, with 95% CIs from the variational posterior std. Lower is a better fit.

    The default 1PL config is used (500 epochs, lr=0.1, decay=0.999, hierarchical, CPU). The $g_{s,n}$ definition is from `docs/preliminary/08_unsupervised_verification.md`.

    ## Step 1. Run the sweep

    Run [threshold_sweep.sh](threshold_sweep.sh).

    ## Step 2. Inspect

    The cells below scan the multirun and produce the two-panel plot.
    """)
    return


@app.cell
def _():
    from collections import defaultdict
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import yaml
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from alpasim_metric.common import colors
    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return (
        OmegaConf,
        PROJECT_ROOT,
        RankingResult,
        colors,
        defaultdict,
        instantiate,
        np,
        pd,
        plt,
        yaml,
    )


@app.cell
def _(
    OmegaConf,
    PROJECT_ROOT,
    RankingResult,
    defaultdict,
    instantiate,
    pd,
    yaml,
):
    MULTIRUN_DIR = (
        PROJECT_ROOT
        / "outputs/experiments/01_1pl_prototype/threshold_search/threshold_sweep"
    )

    jobs_by_tau = defaultdict(list)
    for _d in MULTIRUN_DIR.iterdir():
        if not _d.is_dir() or not (_d / "ranking.csv").exists():
            continue
        _cfg = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())
        _tau = float(_cfg["ranking_algorithms"]["threshold"])
        _seed = int(_cfg["ranking_algorithms"]["seed"])
        jobs_by_tau[_tau].append((_seed, _d))
    thresholds = sorted(jobs_by_tau.keys())
    n_jobs = sum(len(v) for v in jobs_by_tau.values())
    print(f"loaded {n_jobs} jobs across {len(thresholds)} thresholds from {MULTIRUN_DIR}")
    print(f"seeds per threshold: {sorted({len(v) for v in jobs_by_tau.values()})}")

    dataset = instantiate(
        OmegaConf.load(
            PROJECT_ROOT / "alpasim_metric/configs/datasets/navhard_leaderboard.yaml"
        )
    )
    dataset.load()

    _canonical = RankingResult.load(jobs_by_tau[thresholds[0]][0][1])
    subject_ids = sorted(_canonical.subject_ids)
    item_ids = sorted(_canonical.item_ids)
    X_full = (
        pd.DataFrame(
            dataset.response_matrix,
            index=dataset.subject_ids,
            columns=dataset.item_ids,
        )
        .reindex(index=subject_ids, columns=item_ids)
        .to_numpy()
    )
    print(f"response matrix: {X_full.shape}  (S={len(subject_ids)}, N={len(item_ids)})")
    return X_full, item_ids, jobs_by_tau, subject_ids, thresholds


@app.cell
def _(
    RankingResult,
    X_full,
    item_ids,
    jobs_by_tau,
    np,
    pd,
    subject_ids,
    thresholds,
):
    Z = 1.96  # 95% CI from py-irt's Gaussian variational posterior
    rows = []
    for _tau in thresholds:
        _binary = (X_full >= _tau).astype(float)
        _skill_cols = []
        _g_per_seed = []
        for _seed, _d in sorted(jobs_by_tau[_tau]):
            _r = RankingResult.load(_d)
            _theta = (
                pd.Series(_r.scores, index=_r.subject_ids, name=_seed)
                .reindex(subject_ids)
            )
            _theta_std = (
                pd.Series(_r.score_uncertainty, index=_r.subject_ids)
                .reindex(subject_ids)
                .to_numpy()
            )
            _beta = (
                pd.Series(_r.difficulties, index=_r.item_ids)
                .reindex(item_ids)
                .to_numpy()
            )
            _beta_std = (
                pd.Series(_r.difficulty_uncertainty, index=_r.item_ids)
                .reindex(item_ids)
                .to_numpy()
            )
            _skill_cols.append(_theta)
            # 95% CIs per seed; theta and beta share the latent logit scale within a seed.
            _theta_lo = (_theta.to_numpy() - Z * _theta_std)[:, None]
            _theta_hi = (_theta.to_numpy() + Z * _theta_std)[:, None]
            _beta_lo = (_beta - Z * _beta_std)[None, :]
            _beta_hi = (_beta + Z * _beta_std)[None, :]
            # Easy: theta confidently above beta yet response is 0.
            # Hard: theta confidently below beta yet response is 1.
            _g_easy = (_theta_lo > _beta_hi) & (_binary == 0.0)
            _g_hard = (_theta_hi < _beta_lo) & (_binary == 1.0)
            _g_per_seed.append(float((_g_easy | _g_hard).mean()))
        _skill = pd.concat(_skill_cols, axis=1)
        _spearman = _skill.corr(method="spearman").values
        _k = _skill.shape[1]
        _mask = ~np.eye(_k, dtype=bool)
        _off_diag = _spearman[_mask]
        rows.append(
            {
                "threshold": _tau,
                "n_seeds": _k,
                "spearman_mean": float(_off_diag.mean()),
                "spearman_min": float(_off_diag.min()),
                "spearman_max": float(_off_diag.max()),
                "g_mean": float(np.mean(_g_per_seed)),
                "g_std": float(np.std(_g_per_seed)),
            }
        )
    results = pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)
    print(
        results.to_string(
            index=False,
            formatters={
                "threshold": "{:.3f}".format,
                "spearman_mean": "{:.4f}".format,
                "spearman_min": "{:.4f}".format,
                "spearman_max": "{:.4f}".format,
                "g_mean": "{:.4f}".format,
                "g_std": "{:.4f}".format,
            },
        )
    )
    return (results,)


@app.cell
def _(colors, plt, results):
    (_fig, _axes) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    _ax = _axes[0]
    _ax.fill_between(
        results["threshold"],
        results["spearman_min"],
        results["spearman_max"],
        color=colors.SUBJECT_COLOR,
        alpha=0.2,
        linewidth=0,
        label="Min to Max",
    )
    _ax.plot(
        results["threshold"],
        results["spearman_mean"],
        marker="o",
        color=colors.SUBJECT_COLOR,
        linewidth=1.5,
        label="Mean Pairwise",
    )
    _best_sp = results.iloc[results["spearman_mean"].idxmax()]
    _ax.axvline(
        _best_sp["threshold"], color=colors.SUBJECT_COLOR, linestyle="--", linewidth=0.8
    )
    _ax.set_ylabel("Pairwise Spearman of Skill")
    _ax.set_title("Cross-Seed Rank Stability vs Threshold", loc="center")
    _ax.legend(loc="lower right", frameon=True, fontsize=9)
    _ax.set_axisbelow(True)

    _ax = _axes[1]
    _ax.fill_between(
        results["threshold"],
        results["g_mean"] - results["g_std"],
        results["g_mean"] + results["g_std"],
        color=colors.TASK_COLOR,
        alpha=0.2,
        linewidth=0,
        label="Mean ± Seed Std",
    )
    _ax.plot(
        results["threshold"],
        results["g_mean"],
        marker="o",
        color=colors.TASK_COLOR,
        linewidth=1.5,
        label="Mean Across Seeds",
    )
    _best_g = results.iloc[results["g_mean"].idxmin()]
    _ax.axvline(
        _best_g["threshold"], color=colors.TASK_COLOR, linestyle="--", linewidth=0.8
    )
    _ax.set_ylabel("Global Violation Fraction")
    _ax.set_xlabel("Threshold τ")
    _ax.set_title("Person-Fit Goodness vs Threshold", loc="center")
    _ax.legend(loc="upper right", frameon=True, fontsize=9)
    _ax.set_axisbelow(True)

    _fig.tight_layout()
    plt.show()
    return


@app.cell
def _(results):
    best_spearman = results.iloc[results["spearman_mean"].idxmax()]
    best_g = results.iloc[results["g_mean"].idxmin()]
    print(
        f"max Spearman:  τ={best_spearman['threshold']:.3f}  "
        f"spearman={best_spearman['spearman_mean']:.4f}  g={best_spearman['g_mean']:.4f}"
    )
    print(
        f"min g:         τ={best_g['threshold']:.3f}  "
        f"spearman={best_g['spearman_mean']:.4f}  g={best_g['g_mean']:.4f}"
    )
    if best_spearman["threshold"] == best_g["threshold"]:
        print("both objectives agree.")
    else:
        print(
            f"objectives disagree: Δτ = "
            f"{abs(best_spearman['threshold'] - best_g['threshold']):.3f}"
        )
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
