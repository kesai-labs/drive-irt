import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1PL Seed Stability

    **Question:** How stable are 1PL-IRT (Rasch) estimates when only the random seed varies?

    **Approach:** With the lowest-loss config from [hp_search.py](../hp_search/hp_search.py) baked into [1pl_irt.yaml](../../../alpasim_metric/configs/ranking_algorithms/1pl_irt.yaml), sweep seeds and analyse rank robustness. The analysis below reads from `MULTIRUN_DIR`.
    """)
    return


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import yaml

    from alpasim_metric.common import colors
    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.common.viz import show_worst_partners
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return (
        PROJECT_ROOT,
        Path,
        RankingResult,
        colors,
        np,
        pd,
        plt,
        show_worst_partners,
        sns,
        yaml,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Seed sweep (analyzed below)

    Run [seed_sweep.sh](seed_sweep.sh).

    > Note: this run uses py-irt's `hierarchical` 1PL prior: the population mean/variance of ability and difficulty is inferred from data rather than fixed. Absolute skill/difficulty magnitudes are still not comparable across seeds (latent scale not identified); only relative rankings and per-unit stability are.
    """)
    return


@app.cell
def _(PROJECT_ROOT, RankingResult, np, pd, yaml):
    MULTIRUN_DIR = (
        PROJECT_ROOT / "outputs/experiments/01_1pl_prototype/seed_stability/seed_sweep"
    )
    job_dirs = sorted(
        [
            _d
            for _d in MULTIRUN_DIR.iterdir()
            if _d.is_dir() and (_d / "ranking.csv").exists()
        ],
        key=lambda p: int(p.name),
    )
    canonical = RankingResult.load(job_dirs[0])
    subject_ids = sorted(canonical.subject_ids)
    item_ids = sorted(canonical.item_ids)
    skill_rows = []
    diff_rows = []
    # Canonical orderings so per-seed series align (rankings are saved sorted by score).
    losses = []
    seeds = []
    for _d in job_dirs:
        _cfg = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())
        _seed = int(_cfg["ranking_algorithms"]["seed"])
        seeds.append(_seed)
        _result = RankingResult.load(_d)
        skill_rows.append(
            pd.Series(_result.scores, index=_result.subject_ids, name=_seed).reindex(
                subject_ids
            )
        )
        diff_rows.append(
            pd.Series(_result.difficulties, index=_result.item_ids, name=_seed).reindex(
                item_ids
            )
        )
        losses.append(float((_d / "loss.txt").read_text().strip()))
    skill = pd.concat(skill_rows, axis=1)
    difficulty = pd.concat(diff_rows, axis=1)
    N_SEEDS = len(seeds)
    seed_skill_mean = skill.mean(axis=0)
    skill = skill.sub(seed_skill_mean, axis=1)
    difficulty = difficulty.sub(seed_skill_mean, axis=1)
    model_ranks = skill.rank(axis=0, ascending=False, method="min").astype(int)
    route_ranks = difficulty.rank(axis=0, ascending=False, method="min").astype(int)
    print(f"loaded {N_SEEDS} runs from {MULTIRUN_DIR}")
    print(f"skill {skill.shape}, difficulty {difficulty.shape}")
    # Center each seed by its skill mean so all seeds share a common zero reference.
    print(
        f"loss across seeds: mean={np.mean(losses):.3f}  std={np.std(losses):.3f}  min={np.min(losses):.3f}  max={np.max(losses):.3f}"
    )  # rows = submission, cols = seed
    return (
        N_SEEDS,
        difficulty,
        item_ids,
        job_dirs,
        model_ranks,
        route_ranks,
        seeds,
        skill,
        subject_ids,
    )


@app.cell
def _(model_ranks, pd, route_ranks):
    model_rank_spread = (model_ranks.max(axis=1) - model_ranks.min(axis=1)).rename(
        "model_rank_spread"
    )
    route_rank_spread = (route_ranks.max(axis=1) - route_ranks.min(axis=1)).rename(
        "route_rank_spread"
    )

    summary = pd.DataFrame(
        {
            "metric": [
                "model rank",
                "route rank (by difficulty)",
            ],
            "n_units": [
                len(model_rank_spread),
                len(route_rank_spread),
            ],
            "mean_spread": [
                model_rank_spread.mean(),
                route_rank_spread.mean(),
            ],
            "median_spread": [
                model_rank_spread.median(),
                route_rank_spread.median(),
            ],
            "max_spread": [
                model_rank_spread.max(),
                route_rank_spread.max(),
            ],
        }
    )
    summary.style.format(
        {"mean_spread": "{:.4f}", "median_spread": "{:.4f}", "max_spread": "{:.4f}"}
    )
    return model_rank_spread, route_rank_spread


@app.cell
def _(pd, plt, sns):
    def _hist(
        ax: plt.Axes,
        values: pd.Series,
        title: str,
        xlabel: str,
        color: str,
        bins: int | range = 25,
    ) -> None:
        """Draw a histogram with the project-standard stats box and axis hygiene."""
        sns.histplot(
            values,
            bins=bins,
            kde=False,
            color=color,
            edgecolor="black",
            linewidth=0.9,
            alpha=1.0,
            ax=_ax,
        )
        stats_text = f"mean   {values.mean():.3f}\nmedian {values.median():.3f}\nmax    {values.max():.3f}\nn      {len(values)}"
        _ax.text(
            0.015,
            0.95,
            stats_text,
            transform=_ax.transAxes,
            ha="left",
            va="top",
            family="monospace",
            fontsize=9,
            color="#333333",
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor="white",
                edgecolor="#dddddd",
                linewidth=0.6,
            ),
        )
        _ax.set_title(title, loc="center")
        _ax.set_xlabel(xlabel)
        _ax.set_ylabel("Count")
        _ax.set_axisbelow(True)

    return


@app.cell
def _(colors, model_rank_spread, plt, route_rank_spread):
    (_fig, _axes) = plt.subplots(2, 1, figsize=(10, 7.5))
    _hist(
        _axes[0],
        model_rank_spread,
        "Model Rank Spread Across Seeds",
        "Rank Spread  (Max − Min)",
        colors.SUBJECT_COLOR,
        bins=range(0, int(model_rank_spread.max()) + 2),
    )
    _hist(
        _axes[1],
        route_rank_spread,
        "Route Rank Spread Across Seeds",
        "Rank Spread  (Max − Min)",
        colors.TASK_COLOR,
        bins=range(0, int(route_rank_spread.max()) + 2),
    )
    _fig.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Parameter Correlation Across Seeds

    Spread (max − min) tells us how much absolute values wobble. Correlation across seeds tells us whether the *pattern* is preserved, i.e. whether two seeds agree on which models are strong vs weak and which routes are hard vs easy, even if they disagree on absolute numbers. Pearson captures linear agreement on raw values, Spearman captures rank agreement.
    """)
    return


@app.cell
def _(difficulty, np, pd, skill):
    def _pairwise_stats(wide: pd.DataFrame) -> dict[str, float]:
        """Off-diagonal pairwise Pearson & Spearman across the N_SEEDS columns."""
        pearson = wide.corr(method="pearson").values
        spearman = wide.corr(method="spearman").values
        k = wide.shape[1]
        mask = ~np.eye(k, dtype=bool)
        return {
            "pearson_mean": float(pearson[mask].mean()),
            "pearson_min": float(pearson[mask].min()),
            "spearman_mean": float(spearman[mask].mean()),
            "spearman_min": float(spearman[mask].min()),
        }

    stats = {
        "skill (per model)": _pairwise_stats(skill),
        "difficulty (per route)": _pairwise_stats(difficulty),
    }
    corr_summary = pd.DataFrame(stats).T
    corr_summary.style.format("{:.4f}").background_gradient(
        cmap="RdYlGn", vmin=0, vmax=1
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Posterior Uncertainty vs Cross-Seed Instability

    Each run now writes the 1PL posterior std (`score_std`, `difficulty_std`) alongside the point estimates. A sanity check: does the model's *self-reported* uncertainty line up with what we actually observe when we re-fit under different seeds?

    Two questions per unit (model / route):
    1. **Where does uncertainty concentrate?** Correlate uncertainty with the point estimate itself (skill, difficulty) and with the unit's rank.
    2. **Does uncertainty predict instability?** Correlate uncertainty with cross-seed spread (max − min of the point estimate). If high-uncertainty units are the same ones that wobble most across seeds, the posterior std is a trustworthy signal.

    Uncertainty is aggregated by taking the mean `score_std` / `difficulty_std` across the seed sweep.
    """)
    return


@app.cell
def _(
    RankingResult,
    colors,
    difficulty,
    display,
    item_ids,
    job_dirs,
    model_ranks,
    pd,
    plt,
    route_ranks,
    seeds,
    skill,
    subject_ids,
):
    from scipy.stats import pearsonr, spearmanr

    skill_std_rows = []
    # Load per-seed posterior std (requires runs produced after the uncertainty refactor).
    diff_std_rows = []
    for _d, _seed in zip(job_dirs, seeds):
        _result = RankingResult.load(_d)
        skill_std_rows.append(
            pd.Series(
                _result.score_uncertainty, index=_result.subject_ids, name=_seed
            ).reindex(subject_ids)
        )
        diff_std_rows.append(
            pd.Series(
                _result.difficulty_uncertainty, index=_result.item_ids, name=_seed
            ).reindex(item_ids)
        )
    skill_std = pd.concat(skill_std_rows, axis=1)
    diff_std = pd.concat(diff_std_rows, axis=1)
    model_frame = pd.DataFrame(
        {
            "uncertainty": skill_std.mean(axis=1),
            "skill": skill.mean(axis=1),
            "rank": model_ranks.mean(axis=1),
        }
    )
    route_frame = pd.DataFrame(
        {
            "uncertainty": diff_std.mean(axis=1),
            "difficulty": difficulty.mean(axis=1),
            "rank": route_ranks.mean(axis=1),
        }
    )

    def _corr_row(x: pd.Series, y: pd.Series) -> dict[str, float]:
        pr = pearsonr(x, _y)
        sr = spearmanr(x, _y)
        return {
            "pearson_r": pr.statistic,
            "pearson_p": pr.pvalue,
            "spearman_r": sr.statistic,
            "spearman_p": sr.pvalue,
        }

    corr_rows = []
    for label, frame, value_col in [
        ("models: uncertainty vs skill", model_frame, "skill"),
        ("models: uncertainty vs rank", model_frame, "rank"),
        ("routes: uncertainty vs difficulty", route_frame, "difficulty"),
        ("routes: uncertainty vs rank (by diff)", route_frame, "rank"),
    ]:  # submissions × seeds
        corr_rows.append(
            {"pair": label, **_corr_row(frame["uncertainty"], frame[value_col])}
        )  # tasks × seeds
    corr_df = pd.DataFrame(corr_rows).set_index("pair")
    display(
        corr_df.style.format(
            {
                "pearson_r": "{:.3f}",
                "pearson_p": "{:.2e}",
                "spearman_r": "{:.3f}",
                "spearman_p": "{:.2e}",
            }
        ).background_gradient(
            subset=["pearson_r", "spearman_r"], cmap="RdYlGn", vmin=-1, vmax=1
        )
    )

    def _scatter(
        ax: plt.Axes,
        x: pd.Series,
        y: pd.Series,
        color: str,
        title: str,
        xlabel: str,
        ylabel: str,
    ) -> None:
        """Draw a scatter with the project-standard correlation stats box."""
        _ax.scatter(
            x, _y, s=28, color=color, alpha=0.75, edgecolor="black", linewidth=0.4
        )
        pr = pearsonr(x, _y).statistic
        sr = spearmanr(x, _y).statistic
        _ax.text(
            0.015,
            0.95,
            f"pearson  {pr:+.3f}\nspearman {sr:+.3f}\nn        {len(x)}",
            transform=_ax.transAxes,
            ha="left",
            va="top",
            family="monospace",
            fontsize=9,
            color="#333333",
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor="white",
                edgecolor="#dddddd",
                linewidth=0.6,
            ),
        )
        _ax.set_title(title, loc="center")
        _ax.set_xlabel(xlabel)
        _ax.set_ylabel(ylabel)
        _ax.set_axisbelow(True)

    (_fig, _axes) = plt.subplots(2, 2, figsize=(10.5, 8.5))
    _scatter(
        _axes[0, 0],
        model_frame["skill"],
        model_frame["uncertainty"],
        colors.SUBJECT_COLOR,
        "Model Uncertainty Against Skill",
        "Mean Skill",
        "Mean Posterior Std",
    )
    _scatter(
        _axes[0, 1],
        model_frame["rank"],
        model_frame["uncertainty"],
        colors.SUBJECT_COLOR,
        "Model Uncertainty Against Rank",
        "Mean Rank  (1 = Best)",
        "Mean Posterior Std",
    )
    _scatter(
        _axes[1, 0],
        route_frame["difficulty"],
        route_frame["uncertainty"],
        colors.TASK_COLOR,
        "Route Uncertainty Against Difficulty",
        "Mean Difficulty",
        "Mean Posterior Std",
    )
    _scatter(
        _axes[1, 1],
        route_frame["rank"],
        route_frame["uncertainty"],
        colors.TASK_COLOR,
        "Route Uncertainty Against Rank",
        "Mean Rank  (1 = Hardest)",
        "Mean Posterior Std",
    )
    _fig.tight_layout()
    plt.show()
    return diff_std, pearsonr, skill_std, spearmanr


@app.cell
def _(PROJECT_ROOT, display, pd, skill, skill_std, subject_ids):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    dataset = instantiate(
        OmegaConf.load(
            PROJECT_ROOT / "alpasim_metric/configs/datasets/navhard_leaderboard.yaml"
        )
    )
    dataset.load()
    sub_by_eval_dir = {s.eval_dir: s for s in dataset.metas_dict["submissions"]}
    ranking_df = (
        pd.DataFrame(
            {
                "team": [sub_by_eval_dir[sid].team_name for sid in subject_ids],
                "skill": skill.mean(axis=1).values,
                "uncertainty": skill_std.mean(axis=1).values,
            }
        )
        .sort_values("skill", ascending=False)
        .reset_index(drop=True)
    )
    ranking_df.index = ranking_df.index + 1
    ranking_df.index.name = "rank"
    with pd.option_context("display.max_rows", None):
        display(ranking_df.style.format({"skill": "{:+.3f}", "uncertainty": "{:.3f}"}))
    return OmegaConf, dataset, instantiate, ranking_df, sub_by_eval_dir


@app.cell
def _(N_SEEDS, colors, np, plt, ranking_df):
    (_fig, _ax) = plt.subplots(figsize=(9, max(4, 0.28 * len(ranking_df))))
    _y = ranking_df.index.to_numpy()
    x_grid = np.linspace(
        (ranking_df["skill"] - 3 * ranking_df["uncertainty"]).min(),
        (ranking_df["skill"] + 3 * ranking_df["uncertainty"]).max(),
        400,
    )
    # Gaussian density strips above each row: bell curve centered at skill, width = uncertainty.
    for rank, mu, sigma in zip(_y, ranking_df["skill"], ranking_df["uncertainty"]):
        density = np.exp(-0.5 * ((x_grid - mu) / sigma) ** 2)
        _ax.fill_between(
            x_grid,
            rank,
            rank - 0.4 * density,
            color=colors.SUBJECT_COLOR,
            alpha=0.2,
            linewidth=0,
        )
    _ax.errorbar(
        ranking_df["skill"],
        _y,
        xerr=ranking_df["uncertainty"],
        fmt="o",
        color=colors.SUBJECT_COLOR,
        ecolor=colors.SUBJECT_COLOR,
        elinewidth=1.2,
        capsize=3,
        markersize=5,
        markeredgecolor="black",
        markeredgewidth=0.5,
    )
    _ax.text(
        0.985,
        0.015,
        f"n teams {len(ranking_df)}\nn seeds {N_SEEDS}",
        transform=_ax.transAxes,
        ha="right",
        va="bottom",
        family="monospace",
        fontsize=9,
        color="#333333",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            edgecolor="#dddddd",
            linewidth=0.6,
        ),
    )
    _ax.set_yticks(_y)
    _ax.set_yticklabels([f"{r}. {t}" for (r, t) in zip(_y, ranking_df["team"])])
    _ax.invert_yaxis()
    _ax.set_xlabel("Skill  (Mean ± Posterior Std)")
    _ax.set_ylabel("Rank  (1 = Best)")
    _ax.set_axisbelow(True)
    _fig.tight_layout()
    plt.show()
    return


@app.cell
def _(N_SEEDS, colors, model_ranks, np, pd, plt, sub_by_eval_dir, subject_ids):
    rank_df = (
        pd.DataFrame(
            {
                "team": [sub_by_eval_dir[sid].team_name for sid in subject_ids],
                "mean_rank": model_ranks.mean(axis=1).values,
                "min_rank": model_ranks.min(axis=1).values,
                "max_rank": model_ranks.max(axis=1).values,
            }
        )
        .sort_values("mean_rank")
        .reset_index(drop=True)
    )
    _y = np.arange(1, len(rank_df) + 1)
    _xerr = np.vstack(
        [
            rank_df["mean_rank"] - rank_df["min_rank"],
            rank_df["max_rank"] - rank_df["mean_rank"],
        ]
    )
    (_fig, _ax) = plt.subplots(figsize=(9, max(4, 0.28 * len(rank_df))))
    _ax.errorbar(
        rank_df["mean_rank"],
        _y,
        xerr=_xerr,
        fmt="o",
        color=colors.SUBJECT_COLOR,
        ecolor=colors.SUBJECT_COLOR,
        elinewidth=1.2,
        capsize=3,
        markersize=5,
        markeredgecolor="black",
        markeredgewidth=0.5,
    )
    _ax.text(
        0.985,
        0.015,
        f"n teams {len(rank_df)}\nn seeds {N_SEEDS}",
        transform=_ax.transAxes,
        ha="right",
        va="bottom",
        family="monospace",
        fontsize=9,
        color="#333333",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            edgecolor="#dddddd",
            linewidth=0.6,
        ),
    )
    _ax.set_yticks(_y)
    _ax.set_yticklabels([f"{r}. {t}" for (r, t) in zip(_y, rank_df["team"])])
    _ax.invert_yaxis()
    _ax.set_xlabel("Rank Across Seeds  (Mean, Min to Max)")
    _ax.set_ylabel("Position  (Sorted by Mean Rank)")
    _ax.set_axisbelow(True)
    _fig.tight_layout()
    plt.show()
    return


@app.cell
def _(N_SEEDS, colors, item_ids, np, pd, plt, route_ranks):
    route_rank_df = (
        pd.DataFrame(
            {
                "route": item_ids,
                "mean_rank": route_ranks.mean(axis=1).values,
                "min_rank": route_ranks.min(axis=1).values,
                "max_rank": route_ranks.max(axis=1).values,
            }
        )
        .sort_values("mean_rank")
        .reset_index(drop=True)
    )
    _y = np.arange(1, len(route_rank_df) + 1)
    _xerr = np.vstack(
        [
            route_rank_df["mean_rank"] - route_rank_df["min_rank"],
            route_rank_df["max_rank"] - route_rank_df["mean_rank"],
        ]
    )
    (_fig, _ax) = plt.subplots(figsize=(9, max(4, 0.28 * len(route_rank_df))))
    _ax.errorbar(
        route_rank_df["mean_rank"],
        _y,
        xerr=_xerr,
        fmt="o",
        color=colors.TASK_COLOR,
        ecolor=colors.TASK_COLOR,
        elinewidth=1.2,
        capsize=3,
        markersize=5,
        markeredgecolor="black",
        markeredgewidth=0.5,
    )
    _ax.text(
        0.985,
        0.015,
        f"n routes {len(route_rank_df)}\nn seeds {N_SEEDS}",
        transform=_ax.transAxes,
        ha="right",
        va="bottom",
        family="monospace",
        fontsize=9,
        color="#333333",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            edgecolor="#dddddd",
            linewidth=0.6,
        ),
    )
    _ax.set_yticks(_y)
    _ax.set_yticklabels([f"{r}. {t}" for (r, t) in zip(_y, route_rank_df["route"])])
    _ax.invert_yaxis()
    _ax.set_xlabel("Rank Across Seeds  (Mean, Min to Max)")
    _ax.set_ylabel("Position  (Sorted by Mean Rank)")
    _ax.set_axisbelow(True)
    _fig.tight_layout()
    plt.show()
    return


@app.cell
def _(colors, model_rank_spread, np, pearsonr, plt, skill_std, spearmanr):
    mean_uncertainty = skill_std.mean(axis=1)
    pr = pearsonr(model_rank_spread, mean_uncertainty)
    sr = spearmanr(model_rank_spread, mean_uncertainty)
    (slope, intercept) = np.polyfit(model_rank_spread, mean_uncertainty, 1)
    (_fig, _ax) = plt.subplots(figsize=(7, 5))
    _ax.scatter(
        model_rank_spread,
        mean_uncertainty,
        s=30,
        color=colors.SUBJECT_COLOR,
        alpha=0.8,
        edgecolor="black",
        linewidth=0.4,
    )
    x_line = np.array([model_rank_spread.min(), model_rank_spread.max()])
    _ax.plot(
        x_line,
        slope * x_line + intercept,
        color="#333333",
        linewidth=1.2,
        linestyle="--",
        label=f"y = {slope:+.3f}x {intercept:+.3f}",
    )
    _ax.legend(loc="lower right", frameon=True, fontsize=9)
    _ax.text(
        0.015,
        0.95,
        f"pearson  {pr.statistic:+.3f}\nspearman {sr.statistic:+.3f}\nn        {len(model_rank_spread)}",
        transform=_ax.transAxes,
        ha="left",
        va="top",
        family="monospace",
        fontsize=9,
        color="#333333",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            edgecolor="#dddddd",
            linewidth=0.6,
        ),
    )
    _ax.set_xlabel("Rank Spread Across Seeds  (Max − Min)")
    _ax.set_ylabel("Mean Posterior Std")
    _ax.set_axisbelow(True)
    _fig.tight_layout()
    plt.show()
    return


@app.cell
def _(
    PROJECT_ROOT,
    Path,
    RankingResult,
    display,
    model_ranks,
    pd,
    sub_by_eval_dir,
    subject_ids,
):
    BASELINE_DIR = (
        PROJECT_ROOT
        / "outputs/ranking/navhard_leaderboard/avg_epdms/2026.04.23.12.21.08"
    )
    baseline_result = RankingResult.load(BASELINE_DIR)
    baseline = pd.Series(baseline_result.scores, index=baseline_result.subject_ids)
    baseline_rank = (
        baseline.rank(ascending=False, method="min").astype(int).reindex(subject_ids)
    )
    per_seed_delta = model_ranks.rsub(baseline_rank, axis=0)
    rank_delta = per_seed_delta.mean(axis=1)
    rank_delta_std = per_seed_delta.std(axis=1)
    shuffle_df = (
        pd.DataFrame(
            {
                "team": [sub_by_eval_dir[sid].team_name for sid in subject_ids],
                "baseline_rank": baseline_rank.values,
                "1pl_rank": model_ranks.mean(axis=1).values,
                "rank_delta": rank_delta.values,
                "rank_delta_std": rank_delta_std.values,
            }
        )
        .sort_values("rank_delta", ascending=True)
        .reset_index(drop=True)
    )
    shuffle_df.index = shuffle_df.index + 1  # baseline - 1pl per seed
    shuffle_df.index.name = "#"
    TABLE_STYLES = [
        {
            "selector": "",
            "props": [
                ("border-collapse", "collapse"),
                ("font-variant-numeric", "tabular-nums"),
            ],
        },
        {
            "selector": "th, td",
            "props": [("border", "1px solid #bbb"), ("padding", "4px 10px")],
        },
        {
            "selector": "thead th",
            "props": [
                ("background-color", "#f3f3f3"),
                ("border-bottom", "2px solid #888"),
            ],
        },
    ]
    vmax = shuffle_df["rank_delta"].abs().max()
    styled = (
        shuffle_df.style.format(
            {
                "baseline_rank": "{:.0f}",
                "1pl_rank": "{:.1f}",
                "rank_delta": "{:+.1f}",
                "rank_delta_std": "{:.2f}",
            }
        )
        .background_gradient(
            subset=["rank_delta"], cmap="RdYlGn", vmin=-vmax, vmax=vmax
        )
        .set_table_styles(TABLE_STYLES)
    )
    REPORT_DIR = Path("report/experiments/01_1pl_prototype")
    (REPORT_DIR / "rank_delta_table.html").write_text(styled.to_html())
    print("saved rank_delta_table.html")
    with pd.option_context("display.max_rows", None):
        display(styled)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Person-Fit Statistics

    For each cell $(s, n)$, flag a confident violation when the posterior CIs on $\theta_s$ and $\beta_n$ do not overlap but the observed outcome contradicts the implied ordering:

    $$g_{s,n} = \mathbb{1}\!\left[q_{97.5}(\theta_s) < q_{2.5}(\beta_n)\right] \cdot \mathbb{1}\!\left[X_{s,n} > 0.7\right] + \mathbb{1}\!\left[q_{2.5}(\theta_s) > q_{97.5}(\beta_n)\right] \cdot \mathbb{1}\!\left[X_{s,n} < 0.7\right]$$

    The global fraction $\frac{1}{SN}\sum_{s,n} g_{s,n}$ is a goodness-of-fit scalar: lower is better. Per-subject sums identify aberrant planners; per-item sums identify misfitting routes. CIs use $z = 1.96$ applied to the seed-averaged posterior std.

    Easy violations: subject is confidently above the item's difficulty but still fails (theta_lo > beta_hi and X < 0.7) — a strong model failing an easy route
    Hard violations: subject is confidently below the item's difficulty but still passes (theta_hi < beta_lo and X > 0.7) — a weak model passing a hard route
    """)
    return


@app.cell
def _(
    dataset,
    diff_std,
    difficulty,
    display,
    item_ids,
    pd,
    skill,
    skill_std,
    sub_by_eval_dir,
    subject_ids,
):
    # Align response matrix to canonical subject / item order.
    _X_df = pd.DataFrame(
        dataset.response_matrix, index=dataset.subject_ids, columns=dataset.item_ids
    ).reindex(index=subject_ids, columns=item_ids)
    X = _X_df.to_numpy()
    theta_mean = skill.mean(axis=1).to_numpy()
    beta_mean = difficulty.mean(axis=1).to_numpy()
    theta_std = skill_std.mean(axis=1).to_numpy()
    beta_std = diff_std.mean(axis=1).to_numpy()  # (S, N)
    Z = 1.96
    # skill and difficulty are already centered per seed (seed_skill_mean subtracted at load).
    theta_hi = (theta_mean + Z * theta_std)[:, None]  # (S,)
    theta_lo = (theta_mean - Z * theta_std)[:, None]  # (N,)
    beta_hi = (beta_mean + Z * beta_std)[None, :]
    beta_lo = (beta_mean - Z * beta_std)[None, :]  # (S,)
    g_easy = ((theta_lo > beta_hi) * (X < 0.7)).astype(float)  # (N,)
    g_hard = ((theta_hi < beta_lo) * (X > 0.7)).astype(float)
    _g = g_easy + g_hard  # 95% CI
    _global_frac = float(_g.mean())
    _per_subject_easy = pd.Series(g_easy.sum(axis=1), index=subject_ids)  # (S, 1)
    _per_subject_hard = pd.Series(g_hard.sum(axis=1), index=subject_ids)  # (S, 1)
    _per_subject = _per_subject_easy + _per_subject_hard  # (1, N)
    _per_item = pd.Series(_g.sum(axis=0), index=item_ids)  # (1, N)
    _pf_df = (
        pd.DataFrame(
            {
                "team": [sub_by_eval_dir[sid].team_name for sid in subject_ids],
                "violations": _per_subject.values,
                "easy_violations": _per_subject_easy.values,
                "hard_violations": _per_subject_hard.values,
                "violation_rate": (_per_subject / len(item_ids)).values,
            },
            index=subject_ids,
        )
        .sort_values("violations", ascending=False)
        .reset_index(drop=True)
    )
    # Easy violation: planner confidently above item difficulty yet fails (strong model, easy route).
    # Hard violation: planner confidently below item difficulty yet passes (weak model, hard route).
    print(
        f"Global violation fraction: {_global_frac:.4f}  ({_g.sum():.0f} / {_g.size} cells)"
    )
    print(f"  easy violations (strong fails easy): {g_easy.sum():.0f}")
    print(f"  hard violations (weak passes hard):  {g_hard.sum():.0f}")
    display(
        _pf_df.style.format(
            {
                "violations": "{:.0f}",
                "easy_violations": "{:.0f}",
                "hard_violations": "{:.0f}",
                "violation_rate": "{:.3f}",
            }
        ).background_gradient(subset=["violation_rate"], cmap="YlOrRd")
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Let $\mathbf{X} \in {0,1}^{S \times N}$ be the binarized response matrix. The 1PL IRT model is fit across $K$ random seeds, yielding posterior estimates $\hat{\theta}_s^{(k)}$ (subject skill) and $\hat{\beta}_n^{(k)}$ (item difficulty). Take seed-averaged point estimates:

    $$\theta_s = \frac{1}{K}\sum_{k=1}^K \hat{\theta}s^{(k)}, \qquad \beta_n = \frac{1}{K}\sum{k=1}^K \hat{\beta}_n^{(k)}$$

    Both are on the same logit scale, centered per seed before averaging. A cell $(s, n)$ is a violation when the IRT ordering contradicts the observed response, with pass threshold $\tau = 0.7$:

    $$g^{\text{easy}}{sn} = \mathbf{1}[\theta_s > \beta_n] \cdot \mathbf{1}[X{sn} < \tau]$$

    $$g^{\text{hard}}{sn} = \mathbf{1}[\theta_s < \beta_n] \cdot \mathbf{1}[X{sn} > \tau]$$

    Easy violation: IRT ranks this model above this item's difficulty, yet the model fails — the item should have been easy.
    Hard violation: IRT ranks this model below this item's difficulty, yet the model passes — the item should have been hard.
    Global violation fraction and per-submission rate are the same as above:

    $$\bar{g} = \frac{1}{SN}\sum_{s,n} g_{sn}, \qquad v_s = \frac{1}{N}\sum_n g_{sn}$$
    """)
    return


@app.cell
def _(
    dataset,
    difficulty,
    display,
    item_ids,
    pd,
    skill,
    sub_by_eval_dir,
    subject_ids,
):
    _X_df = pd.DataFrame(
        dataset.response_matrix, index=dataset.subject_ids, columns=dataset.item_ids
    ).reindex(index=subject_ids, columns=item_ids)
    X_1 = _X_df.to_numpy()
    theta_mean_1 = skill.mean(axis=1).to_numpy()[:, None]
    beta_mean_1 = difficulty.mean(axis=1).to_numpy()[None, :]
    g_easy_1 = ((theta_mean_1 > beta_mean_1) & (X_1 < 0.7)).astype(float)
    g_hard_1 = ((theta_mean_1 < beta_mean_1) & (X_1 > 0.7)).astype(float)
    _g = g_easy_1 + g_hard_1
    _global_frac = float(_g.mean())
    _per_subject_easy = pd.Series(g_easy_1.sum(axis=1), index=subject_ids)
    _per_subject_hard = pd.Series(g_hard_1.sum(axis=1), index=subject_ids)
    _per_subject = _per_subject_easy + _per_subject_hard
    _per_item = pd.Series(_g.sum(axis=0), index=item_ids)
    _pf_df = (
        pd.DataFrame(
            {
                "team": [sub_by_eval_dir[sid].team_name for sid in subject_ids],
                "violations": _per_subject.values,
                "easy_violations": _per_subject_easy.values,
                "hard_violations": _per_subject_hard.values,
                "violation_rate": (_per_subject / len(item_ids)).values,
            },
            index=subject_ids,
        )
        .sort_values("violations", ascending=False)
        .reset_index(drop=True)
    )
    print(
        f"Global violation fraction: {_global_frac:.4f}  ({_g.sum():.0f} / {_g.size} cells)"
    )
    print(f"  easy violations (strong fails easy): {g_easy_1.sum():.0f}")
    print(f"  hard violations (weak passes hard):  {g_hard_1.sum():.0f}")
    display(
        _pf_df.style.format(
            {
                "violations": "{:.0f}",
                "easy_violations": "{:.0f}",
                "hard_violations": "{:.0f}",
                "violation_rate": "{:.3f}",
            }
        ).background_gradient(subset=["violation_rate"], cmap="YlOrRd")
    )
    return (X_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Let $\mathbf{X} \in \mathbb{R}^{S \times N}$ be the raw EPDMS score matrix for $S$ submissions and $N$ routes, with $X_{sn} \in [0, 1]$.

    Define the model strength and route difficulty as marginal means:

    $$\theta_s = \frac{1}{N}\sum_{n=1}^N X_{sn}, \qquad \beta_n = \frac{1}{S}\sum_{s=1}^S X_{sn}$$

    A cell $(s, n)$ is a violation when the observed score is inconsistent with the relative ordering of model strength and route difficulty. Fixing a pass threshold $\tau = 0.7$:

    $$g^{\text{easy}}{sn} = \mathbf{1}[\theta_s > \beta_n] \cdot \mathbf{1}[X{sn} < 0.7]$$

    $$g^{\text{hard}}{sn} = \mathbf{1}[\theta_s < \beta_n] \cdot \mathbf{1}[X{sn} > 0.7]$$

    Easy violation: a model stronger than average on this route fails it — the route should have been easy for this model.
    Hard violation: a model weaker than average on this route passes it — the route should have been hard for this model.
    The total violation indicator is $g_{sn} = g^{\text{easy}}{sn} + g^{\text{hard}}{sn}$, and the global violation fraction is:

    $$\bar{g} = \frac{1}{SN} \sum_{s,n} g_{sn}$$

    Per-submission violation rate: $v_s = \frac{1}{N}\sum_n g_{sn}$.
    """)
    return


@app.cell
def _(dataset, display, item_ids, pd, sub_by_eval_dir, subject_ids):
    _X_df = pd.DataFrame(
        dataset.response_matrix, index=dataset.subject_ids, columns=dataset.item_ids
    ).reindex(index=subject_ids, columns=item_ids)
    X_raw = _X_df.to_numpy()
    theta_mean_2 = X_raw.mean(axis=1)[:, None]
    beta_mean_2 = X_raw.mean(axis=0)[None, :]
    PASS_THRESHOLD = 0.7
    g_easy_2 = ((theta_mean_2 > beta_mean_2) & (X_raw < PASS_THRESHOLD)).astype(float)
    g_hard_2 = ((theta_mean_2 < beta_mean_2) & (X_raw > PASS_THRESHOLD)).astype(float)
    _g = g_easy_2 + g_hard_2
    _global_frac = float(_g.mean())
    _per_subject_easy = pd.Series(g_easy_2.sum(axis=1), index=subject_ids)
    _per_subject_hard = pd.Series(g_hard_2.sum(axis=1), index=subject_ids)
    _per_subject = _per_subject_easy + _per_subject_hard
    _per_item = pd.Series(_g.sum(axis=0), index=item_ids)
    pf_epdms_df = (
        pd.DataFrame(
            {
                "team": [sub_by_eval_dir[sid].team_name for sid in subject_ids],
                "avg_epdms": X_raw.mean(axis=1),
                "violations": _per_subject.values,
                "easy_violations": _per_subject_easy.values,
                "hard_violations": _per_subject_hard.values,
                "violation_rate": (_per_subject / len(item_ids)).values,
            },
            index=subject_ids,
        )
        .sort_values("violations", ascending=False)
        .reset_index(drop=True)
    )
    print(
        f"Global violation fraction: {_global_frac:.4f}  ({_g.sum():.0f} / {_g.size} cells)"
    )
    print(f"  easy violations (strong model fails easy route): {g_easy_2.sum():.0f}")
    print(f"  hard violations (weak model passes hard route):  {g_hard_2.sum():.0f}")
    display(
        pf_epdms_df.style.format(
            {
                "avg_epdms": "{:.3f}",
                "violations": "{:.0f}",
                "easy_violations": "{:.0f}",
                "hard_violations": "{:.0f}",
                "violation_rate": "{:.3f}",
            }
        ).background_gradient(subset=["violation_rate"], cmap="YlOrRd")
    )
    return beta_mean_2, g_easy_2, g_hard_2, theta_mean_2


@app.cell
def _(display, g_easy_2, g_hard_2, item_ids, pd, subject_ids):
    per_item_easy = pd.Series(g_easy_2.sum(axis=0), index=item_ids)
    per_item_hard = pd.Series(g_hard_2.sum(axis=0), index=item_ids)
    route_pf_df = (
        pd.DataFrame(
            {
                "route": item_ids,
                "violations": (per_item_easy + per_item_hard).values,
                "easy_violations": per_item_easy.values,
                "hard_violations": per_item_hard.values,
                "violation_rate": (
                    (per_item_easy + per_item_hard) / len(subject_ids)
                ).values,
            }
        )
        .sort_values("violations", ascending=False)
        .reset_index(drop=True)
    )
    route_pf_df.index = route_pf_df.index + 1
    route_pf_df.index.name = "#"
    with pd.option_context("display.max_rows", None):
        display(
            route_pf_df.style.format(
                {
                    "violations": "{:.0f}",
                    "easy_violations": "{:.0f}",
                    "hard_violations": "{:.0f}",
                    "violation_rate": "{:.3f}",
                }
            ).background_gradient(subset=["violation_rate"], cmap="YlOrRd")
        )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Item-Fit Statistics

    For each route, compute the residual $X_{s,n} - \hat X_{s,n}$ where $\hat X_{s,n} = \sigma(\theta_s - \beta_n)$ is the 1PL predicted response. Two per-item summaries:

    - **Outfit MSE**: unweighted mean squared residual $\frac{1}{S}\sum_s (X_{s,n} - \hat X_{s,n})^2$. Outlier-sensitive; dominated by responses far from the ICC.
    - **Infit MSE**: information-weighted MSE $\frac{\sum_s w_{s,n}(X_{s,n} - \hat X_{s,n})^2}{\sum_s w_{s,n}}$ where $w_{s,n} = \hat X_{s,n}(1 - \hat X_{s,n})$. Down-weights extreme ability-difficulty gaps.

    Routes with large outfit or infit are noisier than the model expects and are candidates for inspection or removal.
    """)
    return


@app.cell
def _(X_1, beta_mean_2, colors, display, item_ids, pd, plt, theta_mean_2):
    from scipy.special import expit

    P_hat = expit(theta_mean_2[:, None] - beta_mean_2[None, :])
    R = X_1 - P_hat
    item_outfit = (R**2).mean(axis=0)
    W = P_hat * (1 - P_hat)
    item_infit = (W * R**2).sum(axis=0) / W.sum(axis=0)
    item_fit_df = (
        pd.DataFrame(
            {"item": item_ids, "outfit_mse": item_outfit, "infit_mse": item_infit}
        )
        .sort_values("outfit_mse", ascending=False)
        .reset_index(drop=True)
    )
    item_fit_df.index = item_fit_df.index + 1
    item_fit_df.index.name = "#"
    print(f"Items with outfit MSE > 0.15: {(item_outfit > 0.15).sum()}")
    with pd.option_context("display.max_rows", None):
        display(
            item_fit_df.style.format(
                {"outfit_mse": "{:.4f}", "infit_mse": "{:.4f}"}
            ).background_gradient(subset=["outfit_mse", "infit_mse"], cmap="YlOrRd")
        )
    (_fig, _axes) = plt.subplots(1, 2, figsize=(11, 4))
    _hist(_axes[0], pd.Series(item_outfit), "Item Outfit MSE", "MSE", colors.TASK_COLOR)
    _hist(_axes[1], pd.Series(item_infit), "Item Infit MSE", "MSE", colors.TASK_COLOR)
    _fig.tight_layout()
    plt.show()
    return (R,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Local Independence: Yen's Q3

    IRT assumes that once a planner's ability $\theta_s$ is accounted for, its scores on any two routes are independent. Routes that share a scenario, map, or traffic seed violate this: planners that do well on one will tend to do well on the other for reasons the model has not captured.

    **Yen's $Q_3$** checks this directly: pairwise Pearson correlation of per-item residual vectors across planners:

    $$Q_3(n, n') = \mathrm{Corr}_s(X_{s,n} - \hat X_{s,n},\; X_{s,n'} - \hat X_{s,n'}).$$

    Under a well-fitting model with $S$ planners, the expected $Q_3 \approx -1/(S-1)$ (small negative, due to the sum-zero constraint on residuals). Pairs well above this baseline (> `Q3_DELTA` corrected) share variance not captured by the model and should be treated as a cluster or pruned to one representative.
    """)
    return


@app.cell
def _(R, display, item_ids, np, pd, subject_ids):
    Q3_DELTA = 0.7  # flag pairs this far above the expected baseline
    S_n = len(subject_ids)
    Q3_baseline = -1.0 / (S_n - 1)
    Q3_threshold = Q3_baseline + Q3_DELTA
    R_df = pd.DataFrame(R, index=subject_ids, columns=item_ids)
    Q3_mat = R_df.corr(method="pearson")
    n_items = len(item_ids)
    flag_count: dict[str, int] = {}  # (N, N)
    max_q3: dict[str, float] = {}
    worst_partner: dict[str, str] = {}
    for i in range(n_items):
        # Flagged pair graph: for each route, count partners and track worst Q3.
        # Summarised per-route so the table is at most N rows instead of O(N²).
        for j in range(i + 1, n_items):
            q = float(Q3_mat.iloc[i, j])
            if q > Q3_threshold:
                (a, b) = (item_ids[i], item_ids[j])
                for src, tgt in [(a, b), (b, a)]:
                    flag_count[src] = flag_count.get(src, 0) + 1
                    if q > max_q3.get(src, -np.inf):
                        max_q3[src] = q
                        worst_partner[src] = tgt
    n_flagged_pairs = sum(flag_count.values()) // 2
    print(f"Q3 baseline (expected under perfect fit): {Q3_baseline:.4f}")
    print(f"Q3 threshold (baseline + {Q3_DELTA}):            {Q3_threshold:.4f}")
    print(
        f"Flagged pairs: {n_flagged_pairs}  |  Routes involved: {len(flag_count)} / {n_items}"
    )
    if flag_count:
        route_summary = (
            pd.DataFrame(
                {
                    "item": list(flag_count.keys()),
                    "n_flagged_partners": list(flag_count.values()),
                    "max_Q3": [max_q3[k] for k in flag_count],
                    "worst_partner": [worst_partner[k] for k in flag_count],
                }
            )
            .sort_values("n_flagged_partners", ascending=False)
            .reset_index(drop=True)
        )
        route_summary.index = route_summary.index + 1
        route_summary.index.name = "#"
        display(
            route_summary.style.format(
                {"n_flagged_partners": "{:.0f}", "max_Q3": "{:+.4f}"}
            ).background_gradient(
                subset=["n_flagged_partners", "max_Q3"], cmap="YlOrRd"
            )
        )
    return (Q3_mat,)


@app.cell
def _(Q3_mat, show_worst_partners):
    show_worst_partners("59bf40c427da5eb1", Q3_mat, n=7)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Temporal Development of the Baseline-vs-1PL Table

    **Question:** How does the 1PL-IRT leaderboard diverge from the `avg_epdms` baseline as submissions arrive chronologically? Which teams shift most, and is the shift stable across time?

    Two Hydra multiruns keyed on the same temporal cutoff $k$ (the first $k$ submissions in `submitted_at` order, with `datasets.exclude_no_timestamp=true` dropping orphan eval dirs):

    1. **1PL sweep** — `1pl_irt` × `seed=range(0,20)`, `43 × 20 = 860` jobs.
    2. **Baseline sweep** — `avg_epdms` (deterministic), 43 jobs.

    Two distinct deltas appear in each per-cutoff table:

    - **`Δ rank`** (RdYlGn-tinted) — `baseline_rank − mean_1pl_rank` at this cutoff. The cross-estimator gap at fixed time.
    - **`Δ step`** (colored by direction) — `mean_1pl_rank[prev] − mean_1pl_rank[curr]`. How the team moved on the 1PL leaderboard since the previous cutoff.

    ## Sweep commands

    Run [temporal_1pl.sh](temporal_1pl.sh) and [temporal_baseline.sh](temporal_baseline.sh) (CPU is fine for the baseline).
    """)
    return


@app.cell
def _(colors):
    from IPython.display import display
    from pandas.io.formats.style import Styler

    TEAM_COLOR_UP = colors.SUBJECT_COLOR  # ▲ winning rank
    TEAM_COLOR_DOWN = colors.TASK_COLOR  # ▼ losing rank
    TEAM_COLOR_NEW = "#2E7D32"  # ★ new entry
    return Styler, TEAM_COLOR_DOWN, TEAM_COLOR_NEW, TEAM_COLOR_UP, display


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load the 1PL temporal multirun

    Scan every Hydra job directory once and collapse the per-seed skill vectors into a per-cutoff rank matrix (`submission × seed`).
    """)
    return


@app.cell
def _(PROJECT_ROOT, RankingResult, pd, yaml):
    MULTIRUN_DIR_1PL_TEMPORAL = (
        PROJECT_ROOT
        / "outputs/experiments/01_1pl_prototype/seed_stability/temporal_1pl"
    )
    _records: list[dict] = []
    for _d in MULTIRUN_DIR_1PL_TEMPORAL.iterdir():
        if not _d.is_dir() or not (_d / "ranking.csv").exists():
            continue
        _cfg = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())
        _records.append(
            {
                "step": int(_cfg["datasets"]["n_first_by_time"]),
                "seed": int(_cfg["ranking_algorithms"]["seed"]),
                "dir": _d,
            }
        )
    jobs_1pl_temporal = (
        pd.DataFrame(_records).sort_values(["step", "seed"]).reset_index(drop=True)
    )
    steps = sorted(jobs_1pl_temporal["step"].unique().tolist())
    N_SEEDS_TEMPORAL = jobs_1pl_temporal["seed"].nunique()
    rank_by_step_1pl: dict[int, pd.DataFrame] = {}
    for step, grp in jobs_1pl_temporal.groupby("step"):
        rows = []
        for _, _row in grp.iterrows():
            _result = RankingResult.load(_row["dir"])
            rows.append(
                pd.Series(_result.scores, index=_result.subject_ids, name=_row["seed"])
            )
        _scores = pd.concat(rows, axis=1).sort_index()
        rank_by_step_1pl[step] = _scores.rank(
            axis=0, ascending=False, method="min"
        ).astype(int)
    print(
        f"1pl: {len(jobs_1pl_temporal)} jobs over {len(steps)} cutoffs × {N_SEEDS_TEMPORAL} seeds"
    )
    print(f"step range: {steps[0]} … {steps[-1]}")
    return rank_by_step_1pl, steps


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load the baseline temporal multirun

    `avg_epdms` is deterministic, so one job per cutoff is enough. The loader produces `baseline_rank_by_step[k]`, one `subject_id → rank` series per cutoff.
    """)
    return


@app.cell
def _(PROJECT_ROOT, RankingResult, pd, steps, yaml):
    MULTIRUN_DIR_BASELINE_TEMPORAL = (
        PROJECT_ROOT
        / "outputs/experiments/01_1pl_prototype/seed_stability/temporal_baseline"
    )
    _records = []
    for _d in MULTIRUN_DIR_BASELINE_TEMPORAL.iterdir():
        if not _d.is_dir() or not (_d / "ranking.csv").exists():
            continue
        _cfg = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())
        _records.append({"step": int(_cfg["datasets"]["n_first_by_time"]), "dir": _d})
    jobs_baseline_temporal = (
        pd.DataFrame(_records).sort_values("step").reset_index(drop=True)
    )
    assert sorted(jobs_baseline_temporal["step"].unique().tolist()) == steps, (
        "baseline sweep cutoffs do not match the 1PL sweep"
    )
    baseline_rank_by_step: dict[int, pd.Series] = {}
    for _, _row in jobs_baseline_temporal.iterrows():
        _result = RankingResult.load(_row["dir"])
        _scores = pd.Series(_result.scores, index=_result.subject_ids)
        baseline_rank_by_step[int(_row["step"])] = _scores.rank(
            ascending=False, method="min"
        ).astype(int)
    print(f"baseline: {len(jobs_baseline_temporal)} jobs across {len(steps)} cutoffs")
    return (baseline_rank_by_step,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Per-submission labels and temporal deltas

    For each submission: its team name and the temporal-delta marker encoding its 1PL-rank movement since the previous cutoff.

    Marker convention:

    - `up +N` -- team moved up by `N` 1PL positions since the previous cutoff
    - `down -N` -- team moved down by `N` 1PL positions
    - `star` -- submission is new at this cutoff
    - `=` -- no change
    """)
    return


@app.cell
def _(
    OmegaConf,
    PROJECT_ROOT,
    instantiate,
    pd,
    rank_by_step_1pl: "dict[int, pd.DataFrame]",
    steps,
):
    cfg_temporal = OmegaConf.load(
        PROJECT_ROOT / "alpasim_metric/configs/datasets/navhard_leaderboard.yaml"
    )
    cfg_temporal.exclude_no_timestamp = True
    dataset_temporal = instantiate(cfg_temporal)
    dataset_temporal.load()
    ordered_subs = sorted(
        dataset_temporal.metas_dict["submissions"], key=lambda s: s.submitted_at
    )
    assert len(ordered_subs) >= steps[-1], (
        "sweep covers more submissions than are in the dataset"
    )
    label_by_sid: dict[str, str] = {s.eval_dir: s.team_name for s in ordered_subs}
    mean_1pl_rank_by_step: dict[int, pd.Series] = {
        step: rank_by_step_1pl[step].mean(axis=1) for step in steps
    }

    def _temporal_marker(sid: str, step: int) -> str:
        """Marker + signed delta encoding the 1PL mean-rank change since the previous cutoff.

        Sign convention: positive = rank improved (moved up). Marker and sign
        agree: ``▲ +3.0`` is up three, ``▼ -3.0`` is down three.
        """
        prev = step - 1
        if (
            prev not in mean_1pl_rank_by_step
            or sid not in mean_1pl_rank_by_step[prev].index
        ):
            return "★"
        delta = mean_1pl_rank_by_step[prev][sid] - mean_1pl_rank_by_step[step][sid]
        if abs(delta) < 0.5:
            return "="
        marker = "▲" if delta > 0 else "▼"
        return f"{marker} {delta:+.1f}"

    _preview = steps[5] if len(steps) > 5 else steps[-1]
    print(f"preview markers at step {_preview}:")
    for sid in mean_1pl_rank_by_step[_preview].sort_values().index[:6]:
        print(f"  {_temporal_marker(sid, _preview):>8}  {label_by_sid[sid]}")
    return (label_by_sid,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Per-step table

    One `Styler` per cutoff. Schema:

    | column | definition |
    |---|---|
    | `Delta step` | 1PL-rank movement since previous cutoff: `up +N`, `down -N`, `new` (star), `=` (unchanged). Colored navy / burgundy / green |
    | `team` | team name |
    | `baseline_rank` | rank under `avg_epdms` at this cutoff |
    | `1pl_rank` | mean rank across 20 seeds under 1PL at this cutoff |
    | `Delta rank` | `baseline_rank - 1pl_rank`, averaged across seeds (positive = promoted by 1PL). RdYlGn gradient, symmetric around zero |
    | `Delta rank std` | seed-std of `baseline_rank - 1pl_rank` at this cutoff |

    Sorted ascending by `1pl_rank` (best 1PL team first).
    """)
    return


@app.cell
def _(
    Styler,
    TEAM_COLOR_DOWN,
    TEAM_COLOR_NEW,
    TEAM_COLOR_UP,
    baseline_rank_by_step: "dict[int, pd.Series]",
    display,
    label_by_sid: dict[str, str],
    pd,
    rank_by_step_1pl: "dict[int, pd.DataFrame]",
    steps,
):
    def _step_marker_css(val: str) -> str:
        """Color the `Δ step` cell based on the marker character."""
        if val.startswith("▲"):
            return f"color: {TEAM_COLOR_UP}; font-weight: 600;"
        if val.startswith("▼"):
            return f"color: {TEAM_COLOR_DOWN}; font-weight: 600;"
        if val.startswith("★"):
            return f"color: {TEAM_COLOR_NEW}; font-weight: 600;"
        return ""

    def build_table(step: int) -> Styler:
        """Baseline-vs-1PL table at cutoff ``step``, sorted best-first on 1PL rank."""
        baseline_rank = baseline_rank_by_step[step]
        ranks_1pl = rank_by_step_1pl[step]
        active = baseline_rank.index
        per_seed_delta = ranks_1pl.rsub(baseline_rank, axis=0)
        df = (
            pd.DataFrame(
                {
                    "Δ step": [_temporal_marker(sid, step) for sid in active],
                    "team": [label_by_sid[sid] for sid in active],
                    "baseline_rank": baseline_rank.values,
                    "1pl_rank": ranks_1pl.mean(axis=1).loc[active].values,
                    "Δ rank": per_seed_delta.mean(axis=1).loc[active].values,
                    "Δ rank std": per_seed_delta.std(axis=1).loc[active].values,
                },
                index=active,
            )
            .sort_values("1pl_rank", ascending=True)
            .reset_index(drop=True)
        )
        df.index = df.index + 1
        df.index.name = "#"
        vmax = df["Δ rank"].abs().max() or 1.0
        return (
            df.style.format(
                {
                    "baseline_rank": "{:.0f}",
                    "1pl_rank": "{:.1f}",
                    "Δ rank": "{:+.1f}",
                    "Δ rank std": "{:.2f}",
                }
            )
            .background_gradient(
                subset=["Δ rank"], cmap="RdYlGn", vmin=-vmax, vmax=vmax
            )
            .map(_step_marker_css, subset=["Δ step"])
            .set_properties(
                subset=["Δ step"],
                **{
                    "font-family": "monospace",
                    "white-space": "pre",
                    "text-align": "right",
                },
            )
            .set_properties(subset=["team"], **{"text-align": "right"})
            .set_table_styles(
                [
                    {
                        "selector": "",
                        "props": [
                            ("border-collapse", "collapse"),
                            ("margin", "0.5em auto"),
                            ("font-variant-numeric", "tabular-nums"),
                        ],
                    },
                    {
                        "selector": "th, td",
                        "props": [
                            ("border", "1px solid #bbb"),
                            ("padding", "4px 10px"),
                        ],
                    },
                    {
                        "selector": "thead th",
                        "props": [
                            ("background-color", "#f3f3f3"),
                            ("border-bottom", "2px solid #888"),
                        ],
                    },
                    {
                        "selector": "tbody tr:nth-child(even) td",
                        "props": [("background-color", "#fafafa")],
                    },
                ]
            )
        )

    _preview = steps[5] if len(steps) > 5 else steps[-1]
    print(f"preview table at step {_preview}:")
    display(build_table(_preview))
    return (build_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Render the inline-table slider

    Render every cutoff's table once via `Styler.to_html()`, inline all of them into a single `slider.html`, then let a short JS block show exactly the panel whose `data-step` matches the slider value. No network round-trips on drag, so scrubbing is instant.
    """)
    return


@app.cell
def _(Path, build_table, steps):
    REPORT_DIR_TEMPORAL = Path("report/experiments/01_1pl_prototype")
    REPORT_DIR_TEMPORAL.mkdir(parents=True, exist_ok=True)

    tables_html = {step: build_table(step).to_html() for step in steps}

    ROW_PX = 28
    HEADER_PX = 48
    panel_min_height = steps[-1] * ROW_PX + HEADER_PX

    panels = "\n".join(
        f'<div class="ts-panel" data-step="{step}"'
        f' style="display: {"block" if step == steps[0] else "none"};'
        f' min-height: {panel_min_height}px;">{html}</div>'
        for step, html in tables_html.items()
    )

    slider_html = f"""<style>
    .temporal-slider table {{
      margin: 0 auto;
      font-variant-numeric: tabular-nums;
    }}
    </style>
    <div class="temporal-slider" style="max-width: 900px; margin: 1em auto;">
      <div style="display: flex; gap: 0.75em; align-items: center; margin-bottom: 0.75em;">
        <span style="font-family: monospace;">step</span>
        <input type="range" id="ts-step" min="{steps[0]}" max="{steps[-1]}"
               value="{steps[0]}" style="flex: 1;">
        <span id="ts-step-label" style="font-family: monospace; min-width: 2.5em; text-align: right;">{steps[0]}</span>
      </div>
      {panels}
    </div>
    <script>
    (function() {{
      const slider = document.getElementById("ts-step");
      const label = document.getElementById("ts-step-label");
      const panels = document.querySelectorAll(".temporal-slider .ts-panel");
      function update() {{
        panels.forEach(p => {{
          p.style.display = p.dataset.step === slider.value ? "block" : "none";
        }});
        label.textContent = slider.value;
      }}
      slider.addEventListener("input", update);
    }})();
    </script>
    """

    (REPORT_DIR_TEMPORAL / "slider.html").write_text(slider_html)
    print(
        f"wrote {len(steps)} tables + slider to {REPORT_DIR_TEMPORAL / 'slider.html'}"
    )
    print(f"panel min-height: {panel_min_height}px")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Interactive slider (notebook)

    Drag to scrub through cutoffs; the rendered table re-draws in place. Same content that ships to the report.
    """)
    return


@app.cell
def _(mo, steps):
    step_slider = mo.ui.slider(
        start=steps[0],
        stop=steps[-1],
        step=1,
        value=steps[0],
        label="step",
        show_value=True,
    )
    step_slider
    return (step_slider,)


@app.cell
def _(build_table, step_slider):
    build_table(step_slider.value)
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
