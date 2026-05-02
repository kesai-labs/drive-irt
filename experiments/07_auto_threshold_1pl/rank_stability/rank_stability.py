import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1PL Rank Stability (Auto-Threshold)

    **Question:** under the max-entropy auto-threshold binarization, how
    many positions can each subject (and each route) move across seed
    draws at the default 1PL config?

    For each of 30 seeds we rank subjects by score (1 = best) and routes
    by difficulty (1 = hardest), then track min, mean, and max rank per
    item across seeds. The `(max - min)` rank spread is the worst-case
    leaderboard wobble from SVI noise alone, now measured against the
    auto-thresholded response matrix instead of the fixed `threshold=0.7`
    default.

    Anchor: default `1pl_irt.yaml` (`epochs=1000, num_particles=8,
    lr_decay=0.995, priors=hierarchical, average_iterate_tail_percentage=0.025`)
    on the NavHard leaderboard with `datasets.automatic_threshold=true`
    and `datasets.exclude_no_timestamp=true`.

    ## Step 1. Run the sweep

    Run [rank_sweep.sh](rank_sweep.sh).

    ## Step 2. Inspect
    """)
    return


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import yaml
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
        instantiate,
        np,
        pd,
        plt,
        yaml,
    )


@app.cell
def _(OmegaConf, PROJECT_ROOT, RankingResult, instantiate, pd, yaml):
    MULTIRUN_DIR = (
        PROJECT_ROOT
        / "outputs/experiments/07_auto_threshold_1pl/rank_stability/rank_sweep"
    )

    # Pull canonical subject and item names from the dataset, not from the
    # per-job RankingResult, so the y-axis labels are the friendly team
    # names (post `team_names_conversion`) and route ids in the dataset's
    # natural order. Use the first job's hydra config so the dataset spec
    # exactly matches the one that produced these rankings.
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
    chosen_threshold = dataset.metas_dict.get("chosen_threshold")
    print(f"auto-chosen threshold (from dataset): {chosen_threshold}")
    # subject_ids are eval_dir hashes; the friendly team name (post
    # team_names_conversion + per-team submission numbering, e.g.
    # "HistVLA-4") lives on metas_dict["submissions"][i].team_name.
    subject_id_to_name = {
        s.eval_dir: s.team_name for s in dataset.metas_dict["submissions"]
    }

    _score_cols = []
    _diff_cols = []
    for _d in _job_dirs:
        _cfg = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())[
            "ranking_algorithms"
        ]
        _seed = int(_cfg["seed"])
        _r = RankingResult.load(_d)
        _score_cols.append(
            pd.Series(_r.scores, index=_r.subject_ids, name=_seed).reindex(
                subject_ids
            )
        )
        _diff_cols.append(
            pd.Series(_r.difficulties, index=_r.item_ids, name=_seed).reindex(
                item_ids
            )
        )

    scores = pd.concat(_score_cols, axis=1).sort_index(axis=1)
    diffs = pd.concat(_diff_cols, axis=1).sort_index(axis=1)
    print(
        f"loaded {scores.shape[1]} seeds, {scores.shape[0]} subjects, "
        f"{diffs.shape[0]} routes"
    )

    # Highest score = rank 1 (best subject). Highest difficulty = rank 1
    # (hardest route). method='min' is competition ranking; ties get the
    # smaller (better) rank.
    subject_ranks = scores.rank(axis=0, method="min", ascending=False)
    route_ranks = diffs.rank(axis=0, method="min", ascending=False)
    n_seeds = scores.shape[1]
    return n_seeds, route_ranks, subject_id_to_name, subject_ranks


@app.cell
def _(pd, route_ranks, subject_id_to_name, subject_ranks):
    def _summarize(r):
        return pd.DataFrame(
            {
                "min": r.min(axis=1),
                "mean": r.mean(axis=1),
                "max": r.max(axis=1),
                "spread": r.max(axis=1) - r.min(axis=1),
            }
        )

    # Rename subject index from eval_dir hashes to friendly team names
    # (e.g. "HistVLA-4") so the table and downstream plots are readable.
    subject_summary = (
        _summarize(subject_ranks)
        .rename(index=lambda eid: subject_id_to_name.get(eid, eid))
        .sort_values("mean")
    )
    route_summary = _summarize(route_ranks).sort_values("mean")
    return route_summary, subject_summary


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Subject Rank Summary
    """)
    return


@app.cell
def _(subject_summary):
    subject_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Route Rank Summary
    """)
    return


@app.cell
def _(route_summary):
    route_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Subject Rank Range Across Seeds

    Subjects sorted by mean rank, rank 1 at top. The horizontal bar
    spans `[min, max]` rank seen across the seeds; the dot marks the
    mean. Friendly names come from the dataset (post
    `team_names_conversion`), not the raw submission ids.
    """)
    return


@app.cell
def _(n_seeds, np, plt, subject_summary):
    _names = list(subject_summary.index)
    _n = len(_names)
    _y = np.arange(_n)
    _labels = [f"{i + 1}. {name}" for i, name in enumerate(_names)]
    _means = subject_summary["mean"].values
    _mins = subject_summary["min"].values
    _maxs = subject_summary["max"].values

    _fig, _ax = plt.subplots(1, 1, figsize=(8, max(4.0, 0.18 * _n)))
    _ax.errorbar(
        _means,
        _y,
        xerr=[_means - _mins, _maxs - _means],
        fmt="o",
        markersize=4,
        capsize=3,
        elinewidth=1,
        color="C0",
    )
    _ax.set_yticks(_y)
    _ax.set_yticklabels(_labels, fontsize=8)
    _ax.invert_yaxis()
    _ax.set_xlabel("Rank Across Seeds (Mean, Min to Max)")
    _ax.set_ylabel("Position (Sorted by Mean Rank)")
    _ax.set_title("Subject Rank Range Across Seeds (Auto-Threshold)")
    _ax.text(
        0.98,
        0.02,
        f"n subjects {_n}\nn seeds {n_seeds}",
        transform=_ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "edgecolor": "gray",
            "alpha": 0.9,
        },
    )
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Route Rank Range Across Seeds
    """)
    return


@app.cell
def _(n_seeds, np, plt, route_summary):
    _names = list(route_summary.index)
    _n = len(_names)
    _y = np.arange(_n)
    _labels = [f"{i + 1}. {name}" for i, name in enumerate(_names)]
    _means = route_summary["mean"].values
    _mins = route_summary["min"].values
    _maxs = route_summary["max"].values

    _fig, _ax = plt.subplots(1, 1, figsize=(8, max(4.0, 0.18 * _n)))
    _ax.errorbar(
        _means,
        _y,
        xerr=[_means - _mins, _maxs - _means],
        fmt="o",
        markersize=3,
        capsize=2,
        elinewidth=1,
        color="C2",
    )
    _ax.set_yticks(_y)
    _ax.set_yticklabels(_labels, fontsize=6)
    _ax.invert_yaxis()
    _ax.set_xlabel("Rank Across Seeds (Mean, Min to Max)")
    _ax.set_ylabel("Position (Sorted by Mean Rank)")
    _ax.set_title("Route Rank Range Across Seeds (Auto-Threshold)")
    _ax.text(
        0.98,
        0.01,
        f"n routes {_n}\nn seeds {n_seeds}",
        transform=_ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "edgecolor": "gray",
            "alpha": 0.9,
        },
    )
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Rank Spread Histograms

    Distribution of `max - min` rank spread per item. A spike at 0 means
    most items never moved across seeds; a long right tail means a
    handful of items can swing many positions.
    """)
    return


@app.cell
def _(plt, route_summary, subject_summary):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4))
    _axes[0].hist(subject_summary["spread"].values, bins=20, color="C0")
    _axes[0].set_title("Subject Rank Spread (Max - Min)")
    _axes[0].set_xlabel("Rank Spread")
    _axes[0].set_ylabel("Count of Subjects")
    _axes[1].hist(route_summary["spread"].values, bins=20, color="C2")
    _axes[1].set_title("Route Rank Spread (Max - Min)")
    _axes[1].set_xlabel("Rank Spread")
    _axes[1].set_ylabel("Count of Routes")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
