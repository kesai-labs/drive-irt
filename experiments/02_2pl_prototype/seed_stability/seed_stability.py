import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2PL Seed Stability

    **Question:** how stable is the 2PL fit at the default config across
    20 seeds?

    The sweep runs the default `2pl_irt.yaml` 20 times with seeds 0..19.
    The notebook computes pairwise cross-seed correlations of the fitted
    subject scores, route difficulties, and the new per-route
    discrimination axis. Pearson is invariant to the IRT shift
    indeterminacy, Spearman picks up rank flips that matter for the
    leaderboard. `min_*` is the worst pair in the 20x20 off-diagonal,
    `mean_*` the average.

    ## Step 1. Run the sweep

    Run [seed_sweep.sh](seed_sweep.sh).

    ## Step 2. Inspect

    The cells below summarize the sweep on the three axes (subject
    scores, route difficulties, per-route discriminations).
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

    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return OmegaConf, PROJECT_ROOT, RankingResult, instantiate, np, pd, plt


@app.cell
def _(OmegaConf, PROJECT_ROOT, RankingResult, instantiate, np, pd):
    MULTIRUN_DIR = (
        PROJECT_ROOT
        / "outputs/experiments/02_2pl_prototype/seed_stability/seed_sweep"
    )

    job_dirs = sorted(
        d
        for d in MULTIRUN_DIR.iterdir()
        if d.is_dir() and (d / "ranking.csv").exists()
    )
    assert job_dirs, f"no ranking jobs found in {MULTIRUN_DIR}"

    # Canonical subject and item ordering, taken from the dataset spec
    # in the first job's hydra config so the order matches what the
    # algorithm saw at training time. The friendly team name (post
    # `team_names_conversion` + per-team submission numbering, e.g.
    # "HistVLA-4") lives on metas_dict["submissions"][i].team_name; the
    # raw subject_id on disk is the eval_dir hash.
    _full_cfg = OmegaConf.load(job_dirs[0] / ".hydra" / "config.yaml")
    dataset = instantiate(_full_cfg.datasets)
    dataset.load()
    subject_ids = list(dataset.subject_ids)
    item_ids = list(dataset.item_ids)
    subject_id_to_name = {
        s.eval_dir: s.team_name for s in dataset.metas_dict["submissions"]
    }
    print(f"loaded {len(job_dirs)} seeds from {MULTIRUN_DIR}")
    print(f"S = {len(subject_ids)} subjects, N = {len(item_ids)} items")

    _scores_cols, _diffs_cols, _disc_cols, _losses = [], [], [], []
    for _i, _d in enumerate(job_dirs):
        _r = RankingResult.load(_d)
        assert _r.discriminations is not None, (
            f"job {_d} has no discrimination column; expected a 2PL run"
        )
        _scores_cols.append(
            pd.Series(_r.scores, index=_r.subject_ids, name=_i).reindex(subject_ids)
        )
        _diffs_cols.append(
            pd.Series(_r.difficulties, index=_r.item_ids, name=_i).reindex(item_ids)
        )
        _disc_cols.append(
            pd.Series(_r.discriminations, index=_r.item_ids, name=_i).reindex(item_ids)
        )
        _losses.append(float((_d / "loss.txt").read_text().strip()))

    scores = pd.concat(_scores_cols, axis=1)
    diffs = pd.concat(_diffs_cols, axis=1)
    disc = pd.concat(_disc_cols, axis=1)
    avg_loss = float(np.mean(_losses))
    return avg_loss, diffs, disc, job_dirs, scores, subject_id_to_name


@app.cell
def _(avg_loss, diffs, disc, job_dirs, np, pd, scores):
    # Off-diagonal mask over the seed-by-seed correlation matrix.
    _k = scores.shape[1]
    _mask = ~np.eye(_k, dtype=bool)

    def _summary(df: pd.DataFrame) -> dict[str, float]:
        _p = df.corr(method="pearson").values[_mask]
        _s = df.corr(method="spearman").values[_mask]
        return {
            "min_pearson": float(_p.min()),
            "mean_pearson": float(_p.mean()),
            "min_spearman": float(_s.min()),
            "mean_spearman": float(_s.mean()),
        }

    summary = pd.DataFrame(
        {
            "subject_score": _summary(scores),
            "route_difficulty": _summary(diffs),
            "route_discrimination": _summary(disc),
        }
    ).T
    summary.insert(0, "n_seeds", len(job_dirs))
    summary.insert(1, "avg_loss", avg_loss)
    return (summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Cross-Seed Correlations

    Three rows for the three latent axes the 2PL fit produces. The
    `route_discrimination` row is the new 2PL axis: a per-item slope
    is much harder to pin down than a difficulty, so this row is the
    canary for whether per-route discrimination is identified at
    NavHard's S, N.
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

    Within each seed, subjects are ranked by score (1 = best,
    `method='min'` so ties get the better rank). Teams are sorted by
    mean rank, rank 1 at the top. The horizontal bar spans `[min,
    max]` rank seen across the 20 seeds; the dot marks the mean.
    Cross-seed correlations above tell you how the score vectors
    agree; this chart tells you how many leaderboard slots each team
    can swing from SVI noise alone.
    """)
    return


@app.cell
def _(pd, scores, subject_id_to_name):
    # method='min' = competition ranking; ties get the smaller (better)
    # rank, matching the convention in 01/rank_stability.
    _ranks = scores.rank(axis=0, method="min", ascending=False)
    team_rank_summary = (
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
    return (team_rank_summary,)


@app.cell
def _(np, plt, scores, team_rank_summary):
    _names = list(team_rank_summary.index)
    _n = len(_names)
    _y = np.arange(_n)
    _labels = [f"{i + 1}. {name}" for i, name in enumerate(_names)]
    _means = team_rank_summary["mean"].values
    _mins = team_rank_summary["min"].values
    _maxs = team_rank_summary["max"].values
    _n_seeds = scores.shape[1]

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
    _ax.set_title("Per-Team Rank Range Across Seeds")
    _ax.text(
        0.98,
        0.02,
        f"n teams {_n}\nn seeds {_n_seeds}",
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
    _fig  # noqa: B018
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
