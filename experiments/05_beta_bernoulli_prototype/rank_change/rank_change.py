import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Beta-Bernoulli (ZIB) Rank Change vs Baseline avg_epdms

    Compare the ZIB leaderboard against the simple `avg_epdms` baseline
    that ranks subjects by their mean per-route score (the
    `response_matrix` row mean). For each seed we compute
    `rank_delta = baseline_rank - zib_rank`, then average and std across
    the 30 seeds. Positive `rank_delta` = the ZIB fit promoted this
    subject relative to the simple average. Negative = it demoted them.
    `rank_delta_std` is the seed-to-seed wobble of the shift.

    ZIB is fit on the *continuous* response matrix (no thresholding) and
    decouples the catastrophic-failure rate `pi0_n` from the conditional
    Beta mean, so promotion / demotion against `avg_epdms` reflects two
    things at once: (1) the difficulty-adjusted Beta likelihood reweights
    routes, and (2) the explicit zero spike absorbs failure mass that the
    raw average lumps in with low-but-nonzero scores.

    Anchor: default `beta_bernoulli.yaml` (`epochs=1000, lr=0.1,
    lr_decay=0.975, priors=hierarchical, phi_per_item=true,
    pi0_per_item=true`), 30 seeds, default NavHard leaderboard.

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
        / "outputs/experiments/05_beta_bernoulli_prototype/rank_change/sweep"
    )
    _job_dirs = sorted(
        d
        for d in MULTIRUN_DIR.iterdir()
        if d.is_dir() and (d / "ranking.csv").exists()
    )
    assert _job_dirs, f"no ranking jobs found in {MULTIRUN_DIR}"

    # Instantiate the dataset from the first job's saved config so the
    # subject_ids and the response_matrix used for the baseline are the
    # same ones the ZIB fit saw.
    _full_cfg = OmegaConf.load(_job_dirs[0] / ".hydra" / "config.yaml")
    dataset = instantiate(_full_cfg.datasets)
    dataset.load()
    subject_ids = list(dataset.subject_ids)
    sub_by_eval_dir = {s.eval_dir: s for s in dataset.metas_dict["submissions"]}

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

    # ZIB rank: highest score = rank 1. method='min' is competition
    # ranking; ties get the smaller (better) rank.
    rank_zib = scores.rank(axis=0, method="min", ascending=False)
    return dataset, rank_zib, sub_by_eval_dir


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Rank Delta Table

    Sorted ascending by `rank_delta`: subjects ZIB demoted most relative
    to `avg_epdms` are at the top, subjects ZIB promoted most are at the
    bottom. Background gradient is `RdYlGn` symmetric around 0.
    """)
    return


@app.cell
def _(dataset, display, pd, rank_zib, sub_by_eval_dir):
    baseline_score = pd.Series(
        dataset.response_matrix.mean(axis=1), index=dataset.subject_ids
    )
    baseline_rank = baseline_score.rank(ascending=False, method="min").astype(int)
    active = rank_zib.index
    # rsub gives baseline_rank - rank_zib with broadcasting on axis=0.
    per_seed_delta = rank_zib.rsub(baseline_rank, axis=0).loc[active]
    table = (
        pd.DataFrame(
            {
                "team": [sub_by_eval_dir[sid].team_name for sid in active],
                "baseline_rank": baseline_rank.loc[active].values,
                "zib_rank": rank_zib.mean(axis=1).loc[active].values,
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
            "zib_rank": "{:.1f}",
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
