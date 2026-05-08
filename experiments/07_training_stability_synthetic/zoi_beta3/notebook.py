import marimo

__generated_with = "0.23.5"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ZOIB3 Seed Stability vs `num_particles` (Synthetic)

    **Question:** how many SVI particles does 1PL-IRT need before the
    fitted ability scores and item difficulties stop drifting between
    seeds on the zero-one-inflated synthetic dataset?

    Companion to
    [05_training_stability_default_yaml/1pl](../../05_training_stability_default_yaml/zoi_beta3/notebook.py)
    on synthetic data. The sibling sweep [script.sh](script.sh) fits ZOIB3
    at `num_particles in {1, 2, 4, 8, 16}` across 20 seeds (`0..19`)
    per cell, all other knobs at their YAML default. For each cell we
    form the cross-seed score matrix `(S, K)` and difficulty matrix
    `(N, K)`, take the off-diagonal of the `K x K` seed-by-seed
    correlation matrix, and report `min` (worst pair) and `mean`
    (typical pair) of:

    - **Pearson on values:** sensitive to both ordering and the raw
      posterior-mean scale.
    - **Spearman on values:** rank correlation, monotone-invariant.
      Drops the moment two seeds disagree about which subject is
      better than which.
    - **Pearson on ranks:** Pearson on each seed's rank vector. Equal
      to Spearman on values when there are no ties; reported here so
      we can sanity-check the (rare) tie-handling difference.
    - **Spearman on ranks:** Spearman on rank vectors. Equal to
      Spearman on values up to ties; included for completeness.

    Reported separately for **subject ability** and **item difficulty**.
    Higher is better, `+1.0` means seed-to-seed agreement is exact.

    ## Step 1. Run the sweep

    Run [script.sh](script.sh).

    ## Step 2. Inspect

    The cells below load every job, group by `num_particles`, and
    summarise.
    """)
    return


@app.cell
def _():
    from collections import defaultdict
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from omegaconf import OmegaConf

    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return OmegaConf, PROJECT_ROOT, RankingResult, defaultdict, np, pd, plt


@app.cell
def _():
    METHOD = "zoi_beta3"
    METHOD_LABEL = "ZOIB3"
    return METHOD, METHOD_LABEL


@app.cell
def _(METHOD, OmegaConf, PROJECT_ROOT, RankingResult, defaultdict, pd):
    SWEEP_DIR = PROJECT_ROOT / f"outputs/experiments/07_training_stability_synthetic/{METHOD}/sweep"

    _job_dirs = sorted(
        d
        for d in SWEEP_DIR.iterdir()
        if d.is_dir() and (d / "ranking.csv").exists()
    )
    assert _job_dirs, f"no ranking jobs found in {SWEEP_DIR}"

    # Canonical subject and item ordering from the first job's config so
    # every (num_particles, seed) cell reads the same axes.
    _r0 = RankingResult.load(_job_dirs[0])
    subject_ids = sorted(_r0.subject_ids)
    item_ids = list(_r0.item_ids)

    # Group results by num_particles. abilities[K] / difficulties[K] are
    # (S, K_seeds) and (N, K_seeds) DataFrames with seeds as columns.
    _ab_cols: dict[int, list[pd.Series]] = defaultdict(list)
    _df_cols: dict[int, list[pd.Series]] = defaultdict(list)
    for _d in _job_dirs:
        _cfg = OmegaConf.load(_d / ".hydra" / "config.yaml")
        _np = int(_cfg.ranking_algorithms.num_particles)
        _seed = int(_cfg.ranking_algorithms.seed)
        _r = RankingResult.load(_d)
        _ab_cols[_np].append(
            pd.Series(_r.scores, index=_r.subject_ids, name=_seed).reindex(
                subject_ids
            )
        )
        _df_cols[_np].append(
            pd.Series(_r.difficulties, index=_r.item_ids, name=_seed).reindex(
                item_ids
            )
        )

    abilities = {
        np_: pd.concat(cols, axis=1).sort_index(axis=1)
        for np_, cols in _ab_cols.items()
    }
    difficulties = {
        np_: pd.concat(cols, axis=1).sort_index(axis=1)
        for np_, cols in _df_cols.items()
    }
    NUM_PARTICLES = sorted(abilities.keys())
    print(f"loaded {len(_job_dirs)} jobs from {SWEEP_DIR}")
    print(f"num_particles cells: {NUM_PARTICLES}")
    for _np in NUM_PARTICLES:
        print(
            f"  num_particles={_np}: {abilities[_np].shape[1]} seeds, "
            f"S={abilities[_np].shape[0]} subjects, "
            f"N={difficulties[_np].shape[0]} items"
        )
    return NUM_PARTICLES, abilities, difficulties


@app.cell
def _(np, pd):
    def pairwise_stats(df: pd.DataFrame) -> dict[str, float]:
        """Off-diagonal pairwise correlation summary for a (T, K_seeds) frame.

        Pearson on values, Spearman on values, Pearson on ranks, and
        Spearman on ranks; min and mean over the K*(K-1) off-diagonal
        cells of the seed-by-seed correlation matrix. With no ties
        Pearson-on-ranks equals Spearman-on-values and Spearman-on-ranks
        equals Spearman-on-values; the small differences that remain are
        a sanity check on tie handling.
        """
        _k = df.shape[1]
        _mask = ~np.eye(_k, dtype=bool)
        _ranks = df.rank(axis=0)
        _p_val = df.corr(method="pearson").values[_mask]
        _s_val = df.corr(method="spearman").values[_mask]
        _p_rk = _ranks.corr(method="pearson").values[_mask]
        _s_rk = _ranks.corr(method="spearman").values[_mask]
        return {
            "pearson_value_min": float(_p_val.min()),
            "pearson_value_mean": float(_p_val.mean()),
            "spearman_value_min": float(_s_val.min()),
            "spearman_value_mean": float(_s_val.mean()),
            "pearson_rank_min": float(_p_rk.min()),
            "pearson_rank_mean": float(_p_rk.mean()),
            "spearman_rank_min": float(_s_rk.min()),
            "spearman_rank_mean": float(_s_rk.mean()),
        }

    return (pairwise_stats,)


@app.cell
def _(NUM_PARTICLES, abilities, difficulties, pairwise_stats, pd):
    ability_summary = pd.DataFrame(
        {np_: pairwise_stats(abilities[np_]) for np_ in NUM_PARTICLES}
    ).T
    ability_summary.index.name = "num_particles"

    difficulty_summary = pd.DataFrame(
        {np_: pairwise_stats(difficulties[np_]) for np_ in NUM_PARTICLES}
    ).T
    difficulty_summary.index.name = "num_particles"
    return ability_summary, difficulty_summary


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Subject Ability: Cross-Seed Stability by `num_particles`

    Each row aggregates 20 seeds at one `num_particles` cell. `min` is
    the worst seed pair (most informative for picking an operating
    point: how bad can a single rerun look?); `mean` is typical.
    """)
    return


@app.cell
def _(ability_summary):
    ability_summary  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item Difficulty: Cross-Seed Stability by `num_particles`
    """)
    return


@app.cell
def _(difficulty_summary):
    difficulty_summary  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Stability Curves

    Min and mean pairwise rank-correlation against `num_particles`,
    one curve per metric, abilities and difficulties side-by-side.
    Knee in the curve marks the smallest `num_particles` that buys
    most of the available stability.
    """)
    return


@app.cell
def _(METHOD_LABEL, NUM_PARTICLES, ability_summary, difficulty_summary, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for _ax, _summary, _title in zip(
        _axes,
        [ability_summary, difficulty_summary],
        ["Subject Ability", "Item Difficulty"],
    ):
        _x = NUM_PARTICLES
        _ax.plot(
            _x, _summary["spearman_value_mean"], "o-", label="Spearman Mean"
        )
        _ax.plot(
            _x, _summary["spearman_value_min"], "o--", label="Spearman Min"
        )
        _ax.plot(
            _x, _summary["pearson_value_mean"], "s-", label="Pearson Mean"
        )
        _ax.plot(
            _x, _summary["pearson_value_min"], "s--", label="Pearson Min"
        )
        _ax.set_xscale("log", base=2)
        _ax.set_xticks(_x)
        _ax.set_xticklabels([str(_v) for _v in _x])
        _ax.set_xlabel("Num Particles")
        _ax.set_title(_title)
        _ax.set_ylim(top=1.005)
        _ax.legend(fontsize=8, loc="lower right")
    _axes[0].set_ylabel("Pairwise Cross-Seed Correlation")
    _fig.suptitle(f"{METHOD_LABEL} Seed Stability vs Num Particles (Synthetic)")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-Subject Rank Range Across Seeds

    For each `num_particles` cell, subjects are ranked by ability per
    seed (1 = best, `method='min'` so ties get the better rank). The
    bar spans `[min, max]` rank across the 20 seeds; the dot is the
    mean. A long bar means SVI noise is moving that subject across
    many leaderboard slots at this `num_particles` setting.
    """)
    return


@app.cell
def _(METHOD_LABEL, NUM_PARTICLES, abilities, np, pd, plt):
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
            .sort_values("mean")
        )

    _fig, _axes = plt.subplots(
        1,
        len(NUM_PARTICLES),
        figsize=(2.8 * len(NUM_PARTICLES), 10),
        sharex=True,
    )
    if len(NUM_PARTICLES) == 1:
        _axes = [_axes]
    for _ax, _np in zip(_axes, NUM_PARTICLES):
        _rs = _rank_summary(abilities[_np])
        _y = np.arange(len(_rs))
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
        _ax.set_yticks([])
        _ax.invert_yaxis()
        _ax.set_xlabel("Rank Across Seeds")
        _ax.set_title(f"num_particles = {_np}")
    _axes[0].set_ylabel("Subject (Sorted by Mean Rank)")
    _fig.suptitle(
        f"{METHOD_LABEL} Per-Subject Ability Rank Range Across 20 Seeds (Synthetic)"
    )
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Headline

    The smallest `num_particles` whose worst-pair Spearman on subject
    ability is within `0.005` of the best cell. Useful as the cheapest
    setting that buys most of the available stability.
    """)
    return


@app.cell
def _(METHOD_LABEL, ability_summary, mo):
    _best = ability_summary["spearman_value_min"].max()
    _ok = ability_summary[
        ability_summary["spearman_value_min"] >= _best - 0.005
    ]
    _knee = int(_ok.index.min())
    mo.md(
        f"""
        - **Best `min Spearman`:** {_best:.4f}
        - **Cheapest `num_particles` within 0.005:** {_knee}
        - **Operating point recommendation for {METHOD_LABEL}:** `num_particles = {_knee}`
        """
    )
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
