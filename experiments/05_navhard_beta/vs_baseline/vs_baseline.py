import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Beta-Family vs avg_epdms Baseline on NavHard

    One table per algorithm. Columns: team, `baseline_rank`,
    `algo_rank`, `delta_rank`. `delta_rank = baseline_rank -
    algo_rank`; positive means the algorithm ranks the team better
    than the baseline (smaller rank = higher leaderboard slot).

    Algorithm scores are averaged across the 5 seeds before ranking
    so seed noise does not contaminate the comparison.

    Run [fits_sweep.sh](../fits_sweep.sh) first to populate
    `outputs/experiments/05_navhard_beta/fits_sweep/`.
    """)
    return


@app.cell
def _():
    from collections import defaultdict
    from pathlib import Path

    import pandas as pd
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from alpasim_metric.ranking_algorithms import RankingResult

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return OmegaConf, PROJECT_ROOT, RankingResult, defaultdict, instantiate, pd


@app.cell
def _():
    ALGO_LABELS = {
        "BetaIrt": "beta",
        "Beta3Irt": "beta3",
        "ZoiBetaIrt": "zoib_beta",
        "ZoiBeta3Irt": "zoib_beta3",
        "AvgEpdms": "avg_epdms",
    }
    ALGOS = ["beta", "beta3", "zoib_beta", "zoib_beta3"]
    return ALGOS, ALGO_LABELS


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

    _full_cfg = OmegaConf.load(_job_dirs[0] / ".hydra" / "config.yaml")
    dataset = instantiate(_full_cfg.datasets)
    dataset.load()
    subject_ids = list(dataset.subject_ids)
    subject_id_to_name = {
        s.eval_dir: s.team_name for s in dataset.metas_dict["submissions"]
    }

    _scores_by_algo = defaultdict(list)
    for _d in _job_dirs:
        _cfg = OmegaConf.load(_d / ".hydra" / "config.yaml")
        _algo = ALGO_LABELS[_cfg.ranking_algorithms._target_.split(".")[-1]]
        _r = RankingResult.load(_d)
        _scores_by_algo[_algo].append(
            pd.Series(_r.scores, index=_r.subject_ids).reindex(subject_ids)
        )

    mean_scores = pd.DataFrame(
        {
            algo: pd.concat(cols, axis=1).mean(axis=1)
            for algo, cols in _scores_by_algo.items()
        }
    )
    return mean_scores, subject_id_to_name


@app.cell
def _(ALGOS, mean_scores, pd, subject_id_to_name):
    # method='min' = competition ranking; ties get the smaller (better)
    # rank.
    _ranks = mean_scores.rank(method="min", ascending=False).astype(int)
    _baseline = _ranks["avg_epdms"]
    rank_tables = {
        algo: pd.DataFrame(
            {
                "team": [subject_id_to_name.get(eid, eid) for eid in _ranks.index],
                "baseline_rank": _baseline.values,
                "algo_rank": _ranks[algo].values,
                "delta_rank": (_baseline - _ranks[algo]).values,
            }
        )
        .sort_values("baseline_rank")
        .reset_index(drop=True)
        for algo in ALGOS
    }
    return (rank_tables,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### beta
    """)
    return


@app.cell
def _(rank_tables):
    rank_tables["beta"]  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### beta3
    """)
    return


@app.cell
def _(rank_tables):
    rank_tables["beta3"]  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### zoib_beta
    """)
    return


@app.cell
def _(rank_tables):
    rank_tables["zoib_beta"]  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### zoib_beta3
    """)
    return


@app.cell
def _(rank_tables):
    rank_tables["zoib_beta3"]  # noqa: B018
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
