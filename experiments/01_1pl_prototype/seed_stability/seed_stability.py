import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1PL Seed Stability

    **Question:** which `(epochs, num_particles, lr, lr_decay)` configs give the
    most consistent 1PL fit across seeds, and at what loss?

    For each config the sweep runs 20 seeds. We then compute pairwise
    cross-seed correlations of the fitted subject scores: Pearson is
    invariant to the 1PL shift indeterminacy, Spearman picks up rank
    flips that matter for the leaderboard. `min_*` is the worst pair in
    the 20x20 off-diagonal, `mean_*` is the average.

    ## Step 1. Run the sweep

    Run [seed_sweep.sh](seed_sweep.sh).

    ## Step 2. Inspect

    The cells below scan the multirun and rank configs by the headline
    columns: `avg_loss`, `{min,mean}_pearson`, `{min,mean}_spearman`.
    """)
    return


@app.cell
def _():
    from collections import defaultdict
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import yaml

    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return PROJECT_ROOT, RankingResult, defaultdict, np, pd, yaml


@app.cell
def _(PROJECT_ROOT, RankingResult, defaultdict, np, pd, yaml):
    MULTIRUN_DIR = (
        PROJECT_ROOT
        / "outputs/experiments/01_1pl_prototype/seed_stability/seed_sweep"
    )
    HP_KEYS = ("epochs", "num_particles", "lr", "lr_decay")

    jobs_by_config: dict[tuple, list] = defaultdict(list)
    for _d in MULTIRUN_DIR.iterdir():
        if not _d.is_dir() or not (_d / "ranking.csv").exists():
            continue
        _cfg = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())[
            "ranking_algorithms"
        ]
        _key = tuple(_cfg[k] for k in HP_KEYS)
        _seed = int(_cfg["seed"])
        _loss = float((_d / "loss.txt").read_text().strip())
        jobs_by_config[_key].append((_seed, _d, _loss))

    n_configs = len(jobs_by_config)
    n_jobs = sum(len(v) for v in jobs_by_config.values())
    seeds_per_cfg = sorted({len(v) for v in jobs_by_config.values()})
    print(f"loaded {n_jobs} jobs across {n_configs} configs from {MULTIRUN_DIR}")
    print(f"seeds per config: {seeds_per_cfg}")

    # Canonical subject and item ordering, taken from the first job we see.
    # Subjects come back per-seed in best-first order so we reindex; items
    # are returned in caller order and are already aligned across seeds, but
    # we reindex anyway in case a future loader changes that.
    _first = next(iter(jobs_by_config.values()))[0][1]
    _r0 = RankingResult.load(_first)
    subject_ids = sorted(_r0.subject_ids)
    item_ids = list(_r0.item_ids)
    print(f"S = {len(subject_ids)} subjects, N = {len(item_ids)} items")

    rows = []
    for _key, _jobs in jobs_by_config.items():
        _scores_cols = []
        _diffs_cols = []
        _losses = []
        for _seed, _d, _loss in sorted(_jobs):
            _r = RankingResult.load(_d)
            _scores_cols.append(
                pd.Series(_r.scores, index=_r.subject_ids, name=_seed).reindex(
                    subject_ids
                )
            )
            _diffs_cols.append(
                pd.Series(
                    _r.difficulties, index=_r.item_ids, name=_seed
                ).reindex(item_ids)
            )
            _losses.append(_loss)
        _scores = pd.concat(_scores_cols, axis=1)
        _diffs = pd.concat(_diffs_cols, axis=1)
        _k = _scores.shape[1]
        _mask = ~np.eye(_k, dtype=bool)
        _pearson = _scores.corr(method="pearson").values[_mask]
        _spearman = _scores.corr(method="spearman").values[_mask]
        _diff_pearson = _diffs.corr(method="pearson").values[_mask]
        _diff_spearman = _diffs.corr(method="spearman").values[_mask]
        rows.append(
            {
                **dict(zip(HP_KEYS, _key)),
                "n_seeds": _k,
                "avg_loss": float(np.mean(_losses)),
                "min_pearson": float(_pearson.min()),
                "mean_pearson": float(_pearson.mean()),
                "min_spearman": float(_spearman.min()),
                "mean_spearman": float(_spearman.mean()),
                "route_min_pearson": float(_diff_pearson.min()),
                "route_mean_pearson": float(_diff_pearson.mean()),
                "route_min_spearman": float(_diff_spearman.min()),
                "route_mean_spearman": float(_diff_spearman.mean()),
            }
        )

    results = pd.DataFrame(rows).sort_values("avg_loss").reset_index(drop=True)
    return HP_KEYS, results


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Sorted by avg_loss (best fit first)
    """)
    return


@app.cell
def _(results):
    results  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Top 10 by mean_pearson
    """)
    return


@app.cell
def _(results):
    results.sort_values("mean_pearson", ascending=False).head(10)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Top 10 by min_spearman
    """)
    return


@app.cell
def _(results):
    results.sort_values("min_spearman", ascending=False).head(10)
    return


@app.cell
def _(HP_KEYS, mo, results):
    _best_loss = results.iloc[results["avg_loss"].idxmin()]
    _best_pearson = results.iloc[results["mean_pearson"].idxmax()]
    _best_spearman = results.iloc[results["min_spearman"].idxmax()]

    def _label(row):
        return ", ".join(f"{k}={row[k]}" for k in HP_KEYS)

    mo.md(
        f"""
        ### Best per criterion

        - **min avg_loss:** {_label(_best_loss)}, loss={_best_loss['avg_loss']:.4f}
        - **max mean_pearson:** {_label(_best_pearson)}, mean={_best_pearson['mean_pearson']:.4f}, min={_best_pearson['min_pearson']:.4f}
        - **max min_spearman:** {_label(_best_spearman)}, min={_best_spearman['min_spearman']:.4f}, mean={_best_spearman['mean_spearman']:.4f}
        """
    )
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
