import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1PL Tail-Averaging Seed Stability

    **Question:** does averaging the SVI iterate over the last X% of epochs
    tighten cross-seed correlations of the fitted scores compared with
    py-irt's lowest-ELBO snapshot?

    py-irt keeps the single SVI step with the lowest training loss. Under
    stochastic ELBO that step is the luckiest noise draw, not the best
    estimate of the variational mean. Averaging the iterate over the tail
    cancels gradient noise and should reduce middle-item jitter.

    Anchor: YAML defaults (`epochs=1000`, `num_particles=8`,
    `lr_decay=0.995`, `priors=hierarchical`) plus `lr=0.1`. Sweep
    `average_iterate_tail_percentage` in {null, 0.025, 0.05, 0.1, 0.2},
    20 seeds per cell. `null` reproduces the py-irt-style snapshot
    baseline.

    ## Step 1. Run the sweep

    Run [tail_averaging_seed_sweep.sh](tail_averaging_seed_sweep.sh).

    ## Step 2. Inspect

    The cells below scan the multirun, rank configs by the headline
    columns (`avg_loss`, `{min,mean}_pearson`, `{min,mean}_spearman`),
    and plot stability vs tail width.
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

    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return PROJECT_ROOT, RankingResult, defaultdict, np, pd, plt, yaml


@app.cell
def _(PROJECT_ROOT, RankingResult, defaultdict, np, pd, yaml):
    MULTIRUN_DIR = (
        PROJECT_ROOT
        / "outputs/experiments/01_1pl_prototype/tail_averaging_seed_stability/sweep"
    )
    HP_KEYS = (
        "average_iterate_tail_percentage",
    )

    jobs_by_config: dict[tuple, list] = defaultdict(list)
    for _d in MULTIRUN_DIR.iterdir():
        if not _d.is_dir() or not (_d / "ranking.csv").exists():
            continue
        _cfg = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())[
            "ranking_algorithms"
        ]
        # average_iterate_tail_percentage is None for the snapshot baseline;
        # tuple keys with None are fine, but we coerce to a sentinel so the
        # downstream pandas group-by treats it as a real category.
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
    scores_by_config = {}
    diffs_by_config = {}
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
        scores_by_config[_key] = _scores
        diffs_by_config[_key] = _diffs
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
    return HP_KEYS, diffs_by_config, results, scores_by_config


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### All Configs Sorted by avg_loss
    """)
    return


@app.cell
def _(results):
    results  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Sorted by min_spearman (Worst-Pair Leaderboard Agreement)
    """)
    return


@app.cell
def _(results):
    results.sort_values("min_spearman", ascending=False)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Subject Score Stability vs Tail Width

    `tail = 0` is the py-irt-style lowest-ELBO snapshot baseline (the
    `null` config). If iterate averaging works, the curve should rise as
    we widen the tail.
    """)
    return


@app.cell
def _(plt, results):
    _df = results.copy()
    # `null` percentage plots at x=0 as the snapshot baseline.
    _df["tail"] = _df["average_iterate_tail_percentage"].fillna(0.0)
    _df = _df.sort_values("tail")
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.2))
    _axes[0].plot(_df["tail"], _df["min_spearman"], marker="o")
    _axes[1].plot(_df["tail"], _df["mean_spearman"], marker="o")
    _axes[0].set_title("Subject Min Spearman vs Tail Width")
    _axes[0].set_ylabel("Min Pairwise Spearman")
    _axes[1].set_title("Subject Mean Spearman vs Tail Width")
    _axes[1].set_ylabel("Mean Pairwise Spearman")
    for _ax in _axes:
        _ax.set_xlabel("Tail Averaging Fraction (0 = Snapshot Baseline)")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Subject Pearson View

    Pearson is invariant to the 1PL shift indeterminacy and tracks
    point-estimate noise rather than rank flips.
    """)
    return


@app.cell
def _(plt, results):
    _df = results.copy()
    _df["tail"] = _df["average_iterate_tail_percentage"].fillna(0.0)
    _df = _df.sort_values("tail")
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.2))
    _axes[0].plot(_df["tail"], _df["min_pearson"], marker="o")
    _axes[1].plot(_df["tail"], _df["mean_pearson"], marker="o")
    _axes[0].set_title("Subject Min Pearson vs Tail Width")
    _axes[0].set_ylabel("Min Pairwise Pearson")
    _axes[1].set_title("Subject Mean Pearson vs Tail Width")
    _axes[1].set_ylabel("Mean Pairwise Pearson")
    for _ax in _axes:
        _ax.set_xlabel("Tail Averaging Fraction (0 = Snapshot Baseline)")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Route Difficulty Stability vs Tail Width

    Same view, but on the per-route difficulties (`b` in 1PL) instead of
    subject abilities. Routes are not ranked on the leaderboard, but
    seed-to-seed scatter on `b` matters whenever difficulty values are
    used downstream (e.g. item bank curation, route reweighting).
    """)
    return


@app.cell
def _(plt, results):
    _df = results.copy()
    _df["tail"] = _df["average_iterate_tail_percentage"].fillna(0.0)
    _df = _df.sort_values("tail")
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.2))
    _axes[0].plot(_df["tail"], _df["route_min_spearman"], marker="o")
    _axes[1].plot(_df["tail"], _df["route_mean_spearman"], marker="o")
    _axes[0].set_title("Route Min Spearman vs Tail Width")
    _axes[0].set_ylabel("Min Pairwise Spearman")
    _axes[1].set_title("Route Mean Spearman vs Tail Width")
    _axes[1].set_ylabel("Mean Pairwise Spearman")
    for _ax in _axes:
        _ax.set_xlabel("Tail Averaging Fraction (0 = Snapshot Baseline)")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell
def _(plt, results):
    _df = results.copy()
    _df["tail"] = _df["average_iterate_tail_percentage"].fillna(0.0)
    _df = _df.sort_values("tail")
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.2))
    _axes[0].plot(_df["tail"], _df["route_min_pearson"], marker="o")
    _axes[1].plot(_df["tail"], _df["route_mean_pearson"], marker="o")
    _axes[0].set_title("Route Min Pearson vs Tail Width")
    _axes[0].set_ylabel("Min Pairwise Pearson")
    _axes[1].set_title("Route Mean Pearson vs Tail Width")
    _axes[1].set_ylabel("Mean Pairwise Pearson")
    for _ax in _axes:
        _ax.set_xlabel("Tail Averaging Fraction (0 = Snapshot Baseline)")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Is Averaging Doing Any Work?

    For each item (subject or route) we compute the std of its score
    across the 20 seeds, under each tail setting. Then we scatter:
    `x = cross-seed std under snapshot`, `y = cross-seed std under tail
    averaging`. Points below the y=x line are items that got tighter when
    we switched on averaging; points on the line are items where
    averaging changed nothing. A cloud that hugs the line means averaging
    is a no-op; a cloud pulled below the line means averaging is doing
    real work.
    """)
    return


@app.cell
def _(diffs_by_config, plt, scores_by_config):
    _baseline = next(k for k in scores_by_config if k[0] is None)
    _tails = sorted(
        (k for k in scores_by_config if k[0] is not None), key=lambda k: k[0]
    )
    _bs_subj = scores_by_config[_baseline].std(axis=1).values
    _bs_route = diffs_by_config[_baseline].std(axis=1).values
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 5))
    for _k in _tails:
        _s = scores_by_config[_k].std(axis=1).values
        _r = diffs_by_config[_k].std(axis=1).values
        _axes[0].scatter(_bs_subj, _s, alpha=0.6, s=18, label=f"tail={_k[0]}")
        _axes[1].scatter(_bs_route, _r, alpha=0.6, s=18, label=f"tail={_k[0]}")
    for _ax, _kind in zip(_axes, ("Subject", "Route")):
        _hi = max(_ax.get_xlim()[1], _ax.get_ylim()[1])
        _ax.plot([0, _hi], [0, _hi], "k--", lw=1, alpha=0.5, label="y = x")
        _ax.set_xlim(0, _hi)
        _ax.set_ylim(0, _hi)
        _ax.set_aspect("equal", adjustable="box")
        _ax.set_xlabel(f"{_kind} Cross-Seed Std (Snapshot)")
        _ax.set_ylabel(f"{_kind} Cross-Seed Std (Tail Averaged)")
        _ax.set_title(f"Per-{_kind} Stability: Below y=x = Averaging Helped")
        _ax.legend(loc="upper left", fontsize=8)
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Best per Criterion
    """)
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
