import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Beta-Family Seed Stability on NavHard

    **Question:** how stable are the four Beta-family fits (Beta-1PL,
    Beta3, ZIB, ZOIB) across seeds on the live NavHard leaderboard?

    The shared sweep [fits_sweep.sh](../fits_sweep.sh) runs each
    stochastic algorithm at its default config across 5 seeds (0..4).
    This notebook computes per-algorithm pairwise cross-seed Pearson
    and Spearman of the fitted subject scores. Pearson is invariant to
    the IRT shift indeterminacy; Spearman picks up rank flips that
    matter for the leaderboard. `min_*` is the worst pair in the 5x5
    off-diagonal, `mean_*` the average. Higher is better, +1.0 means
    seed-to-seed agreement is exact.

    ## Step 1. Run the sweep

    Run [fits_sweep.sh](../fits_sweep.sh) (one shared sweep for all
    three sub-experiments under `05_navhard_beta`).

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

    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return (
        OmegaConf,
        PROJECT_ROOT,
        RankingResult,
        defaultdict,
        instantiate,
        np,
        pd,
        plt,
    )


@app.cell
def _():
    # Map the saved hydra _target_ class name to the friendly algorithm
    # label used throughout this notebook (and the sibling notebooks
    # vs_baseline / fit_accuracy under 05_navhard_beta).
    ALGO_LABELS = {
        "BetaIrt": "Beta",
        "Beta3Irt": "Beta3",
        "ZoiBetaIrt": "ZIB",
        "ZoiBeta3Irt": "ZOIB",
        "AvgEpdms": "AvgEpdms",
    }
    # The four stochastic Beta-family fits this notebook compares
    # (avg_epdms is deterministic so it is excluded from cross-seed
    # stability).
    STOCHASTIC = ["Beta", "Beta3", "ZIB", "ZOIB"]
    return ALGO_LABELS, STOCHASTIC


@app.cell
def _(
    ALGO_LABELS,
    OmegaConf,
    PROJECT_ROOT,
    RankingResult,
    defaultdict,
    instantiate,
    pd,
):
    MULTIRUN_DIR = PROJECT_ROOT / "outputs/experiments/05_navhard_beta/fits_sweep"

    _job_dirs = sorted(
        d
        for d in MULTIRUN_DIR.iterdir()
        if d.is_dir() and (d / "ranking.csv").exists()
    )
    assert _job_dirs, f"no ranking jobs found in {MULTIRUN_DIR}"

    # Canonical subject / item ordering pulled from the first job's
    # config so every algorithm reads the same axes.
    _full_cfg = OmegaConf.load(_job_dirs[0] / ".hydra" / "config.yaml")
    dataset = instantiate(_full_cfg.datasets)
    dataset.load()
    subject_ids = list(dataset.subject_ids)
    subject_id_to_name = {
        s.eval_dir: s.team_name for s in dataset.metas_dict["submissions"]
    }

    # Collect score series keyed by (algo, seed). One DataFrame per
    # algo, columns = seeds.
    _scores_by_algo: dict[str, list[pd.Series]] = defaultdict(list)
    for _d in _job_dirs:
        _cfg = OmegaConf.load(_d / ".hydra" / "config.yaml")
        _cls = _cfg.ranking_algorithms._target_.split(".")[-1]
        _algo = ALGO_LABELS[_cls]
        _seed = int(_cfg.ranking_algorithms.seed)
        _r = RankingResult.load(_d)
        _scores_by_algo[_algo].append(
            pd.Series(_r.scores, index=_r.subject_ids, name=_seed).reindex(subject_ids)
        )

    scores_by_algo = {
        algo: pd.concat(cols, axis=1).sort_index(axis=1)
        for algo, cols in _scores_by_algo.items()
    }
    print(f"loaded {len(_job_dirs)} jobs from {MULTIRUN_DIR}")
    for _algo, _df in scores_by_algo.items():
        print(f"  {_algo}: {_df.shape[1]} seeds")
    return scores_by_algo, subject_id_to_name


@app.cell
def _(STOCHASTIC, np, pd, scores_by_algo):
    def _summary(df: pd.DataFrame) -> dict[str, float]:
        # Off-diagonal mask over the seed-by-seed correlation matrix.
        _k = df.shape[1]
        _mask = ~np.eye(_k, dtype=bool)
        _p = df.corr(method="pearson").values[_mask]
        _s = df.corr(method="spearman").values[_mask]
        return {
            "n_seeds": _k,
            "min_pearson": float(_p.min()),
            "mean_pearson": float(_p.mean()),
            "min_spearman": float(_s.min()),
            "mean_spearman": float(_s.mean()),
        }

    summary = pd.DataFrame(
        {algo: _summary(scores_by_algo[algo]) for algo in STOCHASTIC}
    ).T
    return (summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Cross-Seed Score Correlations

    Per-algorithm pairwise correlation of subject scores across the 5
    seeds. Spearman near +1 means the leaderboard order is essentially
    fixed; below ~0.99 means SVI noise is moving teams between slots.
    """)
    return


@app.cell
def _(summary):
    summary  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-Team Rank Range Across Seeds

    Within each algorithm, subjects are ranked by their fitted score
    per seed (1 = best, `method='min'` so ties get the better rank).
    The bar spans `[min, max]` rank across seeds; the dot marks the
    mean. A long bar = SVI noise is shuffling that team across many
    leaderboard slots.
    """)
    return


@app.cell
def _(STOCHASTIC, np, pd, plt, scores_by_algo, subject_id_to_name):
    def _rank_summary(scores: pd.DataFrame) -> pd.DataFrame:
        _ranks = scores.rank(axis=0, method="min", ascending=False)
        return (
            pd.DataFrame(
                {
                    "min": _ranks.min(axis=1),
                    "mean": _ranks.mean(axis=1),
                    "max": _ranks.max(axis=1),
                }
            )
            .rename(index=lambda eid: subject_id_to_name.get(eid, eid))
            .sort_values("mean")
        )

    _fig, _axes = plt.subplots(
        1, len(STOCHASTIC), figsize=(4 * len(STOCHASTIC), 14), sharey=False
    )
    for _ax, _algo in zip(_axes, STOCHASTIC):
        _rs = _rank_summary(scores_by_algo[_algo])
        _names = list(_rs.index)
        _n = len(_names)
        _y = np.arange(_n)
        _ax.errorbar(
            _rs["mean"].values,
            _y,
            xerr=[
                (_rs["mean"] - _rs["min"]).values,
                (_rs["max"] - _rs["mean"]).values,
            ],
            fmt="o",
            markersize=2,
            capsize=2,
            elinewidth=0.8,
            color="C0",
        )
        _ax.set_yticks(_y)
        _ax.set_yticklabels(_names, fontsize=5)
        _ax.invert_yaxis()
        _ax.set_xlabel("Rank Across Seeds")
        _ax.set_title(_algo)
    _fig.suptitle("Per-Team Rank Range Across Seeds")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
