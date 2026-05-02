import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1PL Rank Change vs Baseline avg_epdms (Auto-Threshold)

    Compare the 1PL leaderboard against the simple `avg_epdms` baseline
    that ranks subjects by their mean per-route score (the
    `response_matrix` row mean) when the response matrix has been
    binarized by the max-entropy auto-threshold rule. Because the
    dataset is now 0/1 at $\tau^*$, the baseline collapses to the mean
    pass-rate-at-$\tau^*$ per submission, so this experiment isolates
    what 1PL adds over a naive thresholded pass rate.

    For each seed we compute `rank_delta = baseline_rank - 1pl_rank`,
    then average and std across the 30 seeds. Positive `rank_delta` =
    the 1PL fit promoted this subject relative to the simple average.
    Negative = it demoted them. `rank_delta_std` is the seed-to-seed
    wobble of the shift.

    Anchor: default `1pl_irt.yaml` (`epochs=1000, num_particles=8,
    lr_decay=0.995, priors=hierarchical, average_iterate_tail_percentage=0.025`),
    30 seeds, `datasets.automatic_threshold=true`,
    `datasets.exclude_no_timestamp=true`.

    ## Step 1. Run the sweep

    Run [rank_sweep.sh](rank_sweep.sh).

    ## Step 2. Inspect
    """)
    return


@app.cell
def _():
    from pathlib import Path

    import pandas as pd
    import yaml
    from hydra.utils import instantiate
    from IPython.display import display
    from omegaconf import OmegaConf

    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return (
        OmegaConf,
        PROJECT_ROOT,
        RankingResult,
        display,
        instantiate,
        pd,
        yaml,
    )


@app.cell
def _(OmegaConf, PROJECT_ROOT, RankingResult, instantiate, pd, yaml):
    MULTIRUN_DIR = (
        PROJECT_ROOT
        / "outputs/experiments/07_auto_threshold_1pl/rank_change/sweep"
    )
    _job_dirs = sorted(
        d
        for d in MULTIRUN_DIR.iterdir()
        if d.is_dir() and (d / "ranking.csv").exists()
    )
    assert _job_dirs, f"no ranking jobs found in {MULTIRUN_DIR}"

    # Instantiate the dataset from the first job's saved config so the
    # subject_ids and the (auto-thresholded) response_matrix used for
    # the baseline are the same ones the 1PL fit saw.
    _full_cfg = OmegaConf.load(_job_dirs[0] / ".hydra" / "config.yaml")
    dataset = instantiate(_full_cfg.datasets)
    dataset.load()
    subject_ids = list(dataset.subject_ids)
    sub_by_eval_dir = {s.eval_dir: s for s in dataset.metas_dict["submissions"]}
    chosen_threshold = dataset.metas_dict.get("chosen_threshold")
    print(f"auto-chosen threshold (from dataset): {chosen_threshold}")

    _cols = []
    for _d in _job_dirs:
        _cfg = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())[
            "ranking_algorithms"
        ]
        _seed = int(_cfg["seed"])
        _r = RankingResult.load(_d)
        _cols.append(
            pd.Series(_r.scores, index=_r.subject_ids, name=_seed).reindex(
                subject_ids
            )
        )
    scores = pd.concat(_cols, axis=1).sort_index(axis=1)
    n_seeds = scores.shape[1]
    print(f"loaded {n_seeds} seeds, {scores.shape[0]} subjects from {MULTIRUN_DIR}")

    # 1PL rank: highest score = rank 1. method='min' is competition
    # ranking; ties get the smaller (better) rank.
    rank_1pl = scores.rank(axis=0, method="min", ascending=False)
    return dataset, rank_1pl, sub_by_eval_dir


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Rank Delta Table

    Sorted ascending by `rank_delta`: subjects 1PL demoted most relative
    to the auto-thresholded `avg_epdms` (mean pass-at-tau*) sit at the
    top, subjects 1PL promoted most are at the bottom. Background
    gradient is `RdYlGn` symmetric around 0.
    """)
    return


@app.cell
def _(dataset, display, pd, rank_1pl, sub_by_eval_dir):
    baseline_score = pd.Series(
        dataset.response_matrix.mean(axis=1), index=dataset.subject_ids
    )
    baseline_rank = baseline_score.rank(ascending=False, method="min").astype(int)
    active = rank_1pl.index
    # rsub gives baseline_rank - rank_1pl with broadcasting on axis=0.
    per_seed_delta = rank_1pl.rsub(baseline_rank, axis=0).loc[active]
    table = (
        pd.DataFrame(
            {
                "team": [sub_by_eval_dir[sid].team_name for sid in active],
                "baseline_rank": baseline_rank.loc[active].values,
                "1pl_rank": rank_1pl.mean(axis=1).loc[active].values,
                "rank_delta": per_seed_delta.mean(axis=1).values,
                "rank_delta_std": per_seed_delta.std(axis=1).values,
            },
            index=active,
        )
        .sort_values("rank_delta", ascending=True)
        .reset_index(drop=True)
    )
    table.index = table.index + 1
    table.index.name = "#"
    _vmax = table["rank_delta"].abs().max() or 1.0
    styled = table.style.format(
        {
            "baseline_rank": "{:.0f}",
            "1pl_rank": "{:.1f}",
            "rank_delta": "{:+.1f}",
            "rank_delta_std": "{:.2f}",
        }
    ).background_gradient(
        subset=["rank_delta"], cmap="RdYlGn", vmin=-_vmax, vmax=_vmax
    )
    with pd.option_context("display.max_rows", None):
        display(styled)
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
