import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Auto-1PL Prototype

    **Question.** The `navhard_leaderboard` dataset now supports `automatic_threshold: true`, which picks the binarization threshold that maximizes the mean per-task Bernoulli entropy of the binarized response matrix. What threshold does it pick on NavHard, and how stable is that choice as submissions accumulate?

    **Criterion.** For candidate $\tau \in [\min, \max]$ of the response matrix,

    $$H(\tau) = \frac{1}{T} \sum_t \Big[ -p_t(\tau) \log p_t(\tau) - (1 - p_t(\tau)) \log (1 - p_t(\tau)) \Big],$$

    where $p_t(\tau)$ is the fraction of subjects with score $\geq \tau$ on task $t$. Tasks where everyone passes or everyone fails contribute zero, so maximizing $H$ picks the split that makes as many tasks as possible carry information.

    **Two views.**

    1. $H(\tau)$ curve on the full leaderboard, with the chosen $\tau$ marked.
    2. Chosen $\tau$ as a function of the temporal cutoff $k$ (first $k$ submissions in `submitted_at` order).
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
    from hydra.utils import instantiate
    from IPython.display import display
    from omegaconf import OmegaConf
    from pandas.io.formats.style import Styler
    from scipy.stats import pearsonr, spearmanr

    from alpasim_metric.common import colors
    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.common.tables import sortable_html
    from alpasim_metric.datasets.navhard_leaderboard.help import (
        max_entropy_threshold_sweep,
    )
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    CFG_PATH = str(
        PROJECT_ROOT / "alpasim_metric/configs/datasets/navhard_leaderboard.yaml"
    )
    TEAM_COLOR_UP = colors.SUBJECT_COLOR  # ▲ winning rank
    TEAM_COLOR_DOWN = colors.TASK_COLOR  # ▼ losing rank
    TEAM_COLOR_NEW = "#2E7D32"  # ★ new entry
    return (
        CFG_PATH,
        OmegaConf,
        PROJECT_ROOT,
        Path,
        RankingResult,
        Styler,
        TEAM_COLOR_DOWN,
        TEAM_COLOR_NEW,
        TEAM_COLOR_UP,
        colors,
        display,
        instantiate,
        max_entropy_threshold_sweep,
        np,
        pd,
        pearsonr,
        plt,
        sns,
        sortable_html,
        spearmanr,
        yaml,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Entropy curve on the full leaderboard

    Load the dataset without any thresholding (`threshold: null`, `automatic_threshold: false`) so the response matrix stays continuous, then sweep candidate thresholds and compute $H(\tau)$.
    """)
    return


@app.cell
def _(CFG_PATH, OmegaConf, instantiate, max_entropy_threshold_sweep, np):
    cfg = OmegaConf.load(CFG_PATH)
    cfg.exclude_no_timestamp = True

    dataset = instantiate(cfg)
    dataset.load()
    R = dataset.response_matrix  # (S, T), continuous

    taus, entropies = max_entropy_threshold_sweep(R, n_candidates=201)
    chosen_tau = float(taus[int(np.argmax(entropies))])
    chosen_H = float(entropies.max())
    pass_rate_at_chosen = float((R >= chosen_tau).mean())

    print(f"chosen threshold     {chosen_tau:.4f}")
    print(f"entropy at chosen    {chosen_H:.4f} nats")
    print(f"global pass rate     {pass_rate_at_chosen:.4f}")
    return (
        R,
        chosen_H,
        chosen_tau,
        dataset,
        entropies,
        pass_rate_at_chosen,
        taus,
    )


@app.cell
def _(
    R,
    chosen_H,
    chosen_tau,
    colors,
    entropies,
    pass_rate_at_chosen,
    plt,
    taus,
):
    (_fig, _ax) = plt.subplots(figsize=(7, 4))
    _ax.plot(taus, entropies, color=colors.SUBJECT_COLOR, linewidth=1.8)
    _ax.axvline(
        chosen_tau,
        color=colors.TASK_COLOR,
        linewidth=1.2,
        linestyle="--",
        label=f"argmax $\\tau^*$ = {chosen_tau:.3f}",
    )
    _ax.scatter(
        [chosen_tau],
        [chosen_H],
        s=60,
        color=colors.TASK_COLOR,
        edgecolor="black",
        linewidth=0.5,
        zorder=3,
    )
    _stats_text = f"argmax   {chosen_tau:.3f}\nH(max)   {chosen_H:.3f}\npass@    {pass_rate_at_chosen:.3f}\nn        {R.shape[0]} × {R.shape[1]}"
    _ax.text(
        0.015,
        0.95,
        _stats_text,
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
    _ax.set_title("Mean Per-Task Bernoulli Entropy vs Threshold")
    _ax.set_xlabel("Threshold $\\tau$")
    _ax.set_ylabel("Mean Per-Task Entropy (nats)")
    _ax.set_axisbelow(True)
    _ax.legend(loc="lower center")
    _fig.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Chosen threshold as submissions accumulate

    Re-instantiate the dataset with `automatic_threshold: true` for each temporal cutoff $k \in \{5, \dots, 47\}$ (first $k$ submissions by `submitted_at`) and read the chosen threshold from `metas_dict["chosen_threshold"]`.
    """)
    return


@app.cell
def _(CFG_PATH, OmegaConf, instantiate, pd):
    cfg_auto = OmegaConf.load(CFG_PATH)
    cfg_auto.exclude_no_timestamp = True
    cfg_auto.automatic_threshold = True
    _records: list[dict] = []
    for k in range(5, 48):
        cfg_auto.n_first_by_time = k
        ds_k = instantiate(cfg_auto)
        ds_k.load()
        _records.append(
            {
                "step": k,
                "chosen": float(ds_k.metas_dict["chosen_threshold"]),
                "pass_rate": float(ds_k.response_matrix.mean()),
            }
        )
    temporal = pd.DataFrame(_records)
    temporal  # noqa: B018
    return (temporal,)


@app.cell
def _(chosen_tau, colors, plt, temporal):
    (_fig, _ax) = plt.subplots(figsize=(7, 4))
    _ax.plot(
        temporal["step"],
        temporal["chosen"],
        color=colors.SUBJECT_COLOR,
        linewidth=1.5,
        marker="o",
        markersize=4,
        markeredgecolor="black",
        markeredgewidth=0.5,
    )
    _ax.axhline(
        chosen_tau,
        color=colors.TASK_COLOR,
        linestyle="--",
        linewidth=1.0,
        label=f"full-dataset $\\tau^*$ = {chosen_tau:.3f}",
    )
    _stats_text = f"mean     {temporal['chosen'].mean():.3f}\nmedian   {temporal['chosen'].median():.3f}\nmin      {temporal['chosen'].min():.3f}\nmax      {temporal['chosen'].max():.3f}\nn        {len(temporal)}"
    _ax.text(
        0.015,
        0.95,
        _stats_text,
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
    _ax.set_title("Chosen Threshold Across Temporal Cutoffs")
    _ax.set_xlabel("Temporal Cutoff $k$ (First $k$ Submissions)")
    _ax.set_ylabel("Chosen Threshold $\\tau^*$")
    _ax.set_axisbelow(True)
    _ax.legend(loc="upper right")
    _fig.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Baseline vs Auto-Threshold 1PL Ranking (Final Leaderboard)

    Does the automatic threshold change the 1PL leaderboard relative to the baseline? Only the full cutoff ($k = 47$).

    - **Baseline** — `avg_epdms` on the raw (continuous) response matrix, i.e. mean score per submission.
    - **1PL auto** — 1PL-IRT on the dataset with `datasets.automatic_threshold=true`, averaged across 20 seeds.

    Run [seed_sweep.sh](seed_sweep.sh).
    """)
    return


@app.cell
def _(PROJECT_ROOT, RankingResult, np, pd, yaml):
    MULTIRUN_DIR_1PL_AUTO = (
        PROJECT_ROOT / "outputs/experiments/01_1pl_prototype/auto_threshold/seed_sweep"
    )
    job_dirs = sorted(
        [
            _d
            for _d in MULTIRUN_DIR_1PL_AUTO.iterdir()
            if _d.is_dir() and (_d / "ranking.csv").exists()
        ],
        key=lambda p: int(p.name),
    )
    canonical = RankingResult.load(
        job_dirs[0]
    )  # ← 1PL auto-threshold sweep, seed=range(0,20)
    subject_ids = sorted(canonical.subject_ids)
    item_ids = sorted(canonical.item_ids)
    skill_rows = []
    diff_rows = []
    skill_std_rows = []
    diff_std_rows = []
    losses = []
    seeds = []
    for _d in job_dirs:
        run_cfg = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())
        # Canonical orderings so per-seed series align.
        seed = int(run_cfg["ranking_algorithms"]["seed"])
        seeds.append(seed)
        _result = RankingResult.load(_d)
        skill_rows.append(
            pd.Series(_result.scores, index=_result.subject_ids, name=seed).reindex(
                subject_ids
            )
        )
        skill_std_rows.append(
            pd.Series(
                _result.score_uncertainty, index=_result.subject_ids, name=seed
            ).reindex(subject_ids)
        )
        diff_rows.append(
            pd.Series(_result.difficulties, index=_result.item_ids, name=seed).reindex(
                item_ids
            )
        )
        diff_std_rows.append(
            pd.Series(
                _result.difficulty_uncertainty, index=_result.item_ids, name=seed
            ).reindex(item_ids)
        )
        losses.append(float((_d / "loss.txt").read_text().strip()))
    skill_auto = pd.concat(skill_rows, axis=1)
    difficulty_auto = pd.concat(diff_rows, axis=1)
    skill_std_auto = pd.concat(skill_std_rows, axis=1)
    diff_std_auto = pd.concat(diff_std_rows, axis=1)
    N_SEEDS = len(seeds)
    rank_auto = skill_auto.rank(axis=0, ascending=False, method="min").astype(int)
    route_ranks_auto = difficulty_auto.rank(
        axis=0, ascending=False, method="min"
    ).astype(int)
    print(f"loaded {N_SEEDS} seeds from {MULTIRUN_DIR_1PL_AUTO}")
    print(f"skill {skill_auto.shape}, difficulty {difficulty_auto.shape}")
    print(
        f"loss across seeds: mean={np.mean(losses):.3f}  std={np.std(losses):.3f}  min={np.min(losses):.3f}  max={np.max(losses):.3f}"
    )
    return (
        N_SEEDS,
        diff_std_auto,
        difficulty_auto,
        item_ids,
        rank_auto,
        route_ranks_auto,
        skill_auto,
        skill_std_auto,
        subject_ids,
    )


@app.cell
def _(Path, dataset, display, pd, rank_auto, sortable_html):
    sub_by_eval_dir = {s.eval_dir: s for s in dataset.metas_dict["submissions"]}
    baseline_score = pd.Series(
        dataset.response_matrix.mean(axis=1), index=dataset.subject_ids
    )
    baseline_rank = baseline_score.rank(ascending=False, method="min").astype(int)
    active = rank_auto.index
    per_seed_delta = rank_auto.rsub(baseline_rank, axis=0).loc[active]
    shuffle_df = (
        pd.DataFrame(
            {
                "team": [sub_by_eval_dir[sid].team_name for sid in active],
                "baseline_rank": baseline_rank.loc[active].values,
                "1pl_rank": rank_auto.mean(axis=1).loc[active].values,
                "rank_delta": per_seed_delta.mean(axis=1).values,
                "rank_delta_std": per_seed_delta.std(axis=1).values,
            },
            index=active,
        )
        .sort_values("rank_delta", ascending=True)
        .reset_index(drop=True)
    )
    shuffle_df.index = shuffle_df.index + 1
    shuffle_df.index.name = "#"
    vmax = shuffle_df["rank_delta"].abs().max() or 1.0
    styled = shuffle_df.style.format(
        {
            "baseline_rank": "{:.0f}",
            "1pl_rank": "{:.1f}",
            "rank_delta": "{:+.1f}",
            "rank_delta_std": "{:.2f}",
        }
    ).background_gradient(subset=["rank_delta"], cmap="RdYlGn", vmin=-vmax, vmax=vmax)
    _DOCS_DIR = Path("docs/experiments/02_auto_1pl_prototype")
    _DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (_DOCS_DIR / "rank_delta_table.html").write_text(sortable_html(styled))
    with pd.option_context("display.max_rows", None):
        display(styled)
    return (sub_by_eval_dir,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Rank Spread Across Seeds

    How stable are the 1PL ranks on the auto-thresholded leaderboard when only the random seed varies? Compute per-unit rank spread (max rank minus min rank across seeds) for models (subjects) and routes (tasks), then visualise the distribution.
    """)
    return


@app.cell
def _(pd, rank_auto, route_ranks_auto):
    model_rank_spread = (rank_auto.max(axis=1) - rank_auto.min(axis=1)).rename(
        "model_rank_spread"
    )
    route_rank_spread = (
        route_ranks_auto.max(axis=1) - route_ranks_auto.min(axis=1)
    ).rename("route_rank_spread")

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
def _(colors, model_rank_spread, pd, plt, route_rank_spread, sns):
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
        _stats_text = f"mean   {values.mean():.3f}\nmedian {values.median():.3f}\nmax    {values.max():.3f}\nn      {len(values)}"
        _ax.text(
            0.015,
            0.95,
            _stats_text,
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
    ## Parameter Correlation Across Seeds

    Spread tells us how much absolute values wobble. Correlation tells us whether the *pattern* is preserved: whether two seeds agree on which models are strong vs weak and which routes are hard vs easy, even if absolute numbers differ. Pearson captures linear agreement on raw values, Spearman captures rank agreement.
    """)
    return


@app.cell
def _(difficulty_auto, np, pd, skill_auto):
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
        "skill (per model)": _pairwise_stats(skill_auto),
        "difficulty (per route)": _pairwise_stats(difficulty_auto),
    }
    corr_summary = pd.DataFrame(stats).T
    corr_summary.style.format("{:.4f}").background_gradient(
        cmap="RdYlGn", vmin=0, vmax=1
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Posterior Uncertainty vs Cross-Seed Instability

    Each run writes the 1PL posterior std (`score_std`, `difficulty_std`) alongside the point estimates. Sanity check: does the model's self-reported uncertainty line up with what we actually observe when we re-fit under different seeds?

    Two questions per unit (model / route):

    1. **Where does uncertainty concentrate?** Correlate uncertainty with the point estimate itself (skill, difficulty) and with the unit's rank.
    2. **Does uncertainty predict instability?** Correlate uncertainty with cross-seed spread (max minus min of the point estimate). If high-uncertainty units are the same ones that wobble most across seeds, the posterior std is a trustworthy signal.

    Uncertainty is aggregated by taking the mean `score_std` / `difficulty_std` across the seed sweep.
    """)
    return


@app.cell
def _(
    colors,
    diff_std_auto,
    difficulty_auto,
    display,
    pd,
    pearsonr,
    plt,
    rank_auto,
    route_ranks_auto,
    skill_auto,
    skill_std_auto,
    spearmanr,
):
    model_frame = pd.DataFrame(
        {
            "uncertainty": skill_std_auto.mean(axis=1),
            "skill": skill_auto.mean(axis=1),
            "rank": rank_auto.mean(axis=1),
        }
    )
    route_frame = pd.DataFrame(
        {
            "uncertainty": diff_std_auto.mean(axis=1),
            "difficulty": difficulty_auto.mean(axis=1),
            "rank": route_ranks_auto.mean(axis=1),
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
    ]:
        corr_rows.append(
            {"pair": label, **_corr_row(frame["uncertainty"], frame[value_col])}
        )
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
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1PL Leaderboard with Posterior Uncertainty

    Per-team mean skill with posterior-std error bars and Gaussian density strips, sorted best-first.
    """)
    return


@app.cell
def _(display, pd, skill_auto, skill_std_auto, sub_by_eval_dir, subject_ids):
    ranking_df = (
        pd.DataFrame(
            {
                "team": [sub_by_eval_dir[sid].team_name for sid in subject_ids],
                "skill": skill_auto.mean(axis=1).values,
                "uncertainty": skill_std_auto.mean(axis=1).values,
            }
        )
        .sort_values("skill", ascending=False)
        .reset_index(drop=True)
    )
    ranking_df.index = ranking_df.index + 1
    ranking_df.index.name = "rank"
    with pd.option_context("display.max_rows", None):
        display(ranking_df.style.format({"skill": "{:+.3f}", "uncertainty": "{:.3f}"}))
    return (ranking_df,)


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
def _(N_SEEDS, colors, np, pd, plt, rank_auto, sub_by_eval_dir, subject_ids):
    rank_df = (
        pd.DataFrame(
            {
                "team": [sub_by_eval_dir[sid].team_name for sid in subject_ids],
                "mean_rank": rank_auto.mean(axis=1).values,
                "min_rank": rank_auto.min(axis=1).values,
                "max_rank": rank_auto.max(axis=1).values,
            }
        )
        .sort_values("mean_rank")
        .reset_index(drop=True)
    )
    _y = np.arange(1, len(rank_df) + 1)
    xerr = np.vstack(
        [
            rank_df["mean_rank"] - rank_df["min_rank"],
            rank_df["max_rank"] - rank_df["mean_rank"],
        ]
    )
    (_fig, _ax) = plt.subplots(figsize=(9, max(4, 0.28 * len(rank_df))))
    _ax.errorbar(
        rank_df["mean_rank"],
        _y,
        xerr=xerr,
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
def _(colors, model_rank_spread, np, pearsonr, plt, skill_std_auto, spearmanr):
    mean_uncertainty = skill_std_auto.mean(axis=1)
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
    CFG_PATH,
    OmegaConf,
    diff_std_auto,
    difficulty_auto,
    display,
    instantiate,
    item_ids,
    pd,
    skill_auto,
    skill_std_auto,
    sub_by_eval_dir,
    subject_ids,
):
    # Load the auto-thresholded dataset to get the binary response matrix the 1PL was trained on.
    cfg_pf = OmegaConf.load(CFG_PATH)
    cfg_pf.exclude_no_timestamp = True
    cfg_pf.automatic_threshold = True
    dataset_pf = instantiate(cfg_pf)
    dataset_pf.load()

    X_df = pd.DataFrame(
        dataset_pf.response_matrix,
        index=dataset_pf.subject_ids,
        columns=dataset_pf.item_ids,
    ).reindex(index=subject_ids, columns=item_ids)
    X = X_df.to_numpy()  # (S, N)

    theta_mean = skill_auto.mean(axis=1).to_numpy()  # (S,)
    beta_mean = difficulty_auto.mean(axis=1).to_numpy()  # (N,)
    theta_std = skill_std_auto.mean(axis=1).to_numpy()  # (S,)
    beta_std = diff_std_auto.mean(axis=1).to_numpy()  # (N,)

    Z = 1.96

    theta_hi = (theta_mean + Z * theta_std)[:, None]  # (S, 1)
    theta_lo = (theta_mean - Z * theta_std)[:, None]  # (S, 1)
    beta_hi = (beta_mean + Z * beta_std)[None, :]  # (1, N)
    beta_lo = (beta_mean - Z * beta_std)[None, :]  # (1, N)

    g_easy = ((theta_lo > beta_hi) * (X < 0.7)).astype(float)
    g_hard = ((theta_hi < beta_lo) * (X > 0.7)).astype(float)
    g = g_easy + g_hard

    global_frac = float(g.mean())
    per_subject_easy = pd.Series(g_easy.sum(axis=1), index=subject_ids)
    per_subject_hard = pd.Series(g_hard.sum(axis=1), index=subject_ids)
    per_subject = per_subject_easy + per_subject_hard

    pf_df = (
        pd.DataFrame(
            {
                "team": [sub_by_eval_dir[sid].team_name for sid in subject_ids],
                "violations": per_subject.values,
                "easy_violations": per_subject_easy.values,
                "hard_violations": per_subject_hard.values,
                "violation_rate": (per_subject / len(item_ids)).values,
            },
            index=subject_ids,
        )
        .sort_values("violations", ascending=False)
        .reset_index(drop=True)
    )

    print(
        f"Global violation fraction: {global_frac:.4f}  ({g.sum():.0f} / {g.size} cells)"
    )
    print(f"  easy violations (strong fails easy): {g_easy.sum():.0f}")
    print(f"  hard violations (weak passes hard):  {g_hard.sum():.0f}")
    display(
        pf_df.style.format(
            {
                "violations": "{:.0f}",
                "easy_violations": "{:.0f}",
                "hard_violations": "{:.0f}",
                "violation_rate": "{:.3f}",
            }
        ).background_gradient(subset=["violation_rate"], cmap="YlOrRd")
    )
    return X, beta_mean, g_easy, g_hard, theta_mean


@app.cell
def _(display, g_easy, g_hard, item_ids, pd, subject_ids):
    per_item_easy = pd.Series(g_easy.sum(axis=0), index=item_ids)
    per_item_hard = pd.Series(g_hard.sum(axis=0), index=item_ids)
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
def _(X, beta_mean, colors, display, item_ids, pd, plt, theta_mean):
    from scipy.special import expit

    P_hat = expit(theta_mean[:, None] - beta_mean[None, :])
    R_1 = X - P_hat
    item_outfit = (R_1**2).mean(axis=0)
    W = P_hat * (1 - P_hat)
    item_infit = (W * R_1**2).sum(axis=0) / W.sum(axis=0)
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
    return (R_1,)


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
def _(R_1, display, item_ids, np, pd, subject_ids):
    Q3_DELTA = 0.7
    S_n = len(subject_ids)
    Q3_baseline = -1.0 / (S_n - 1)
    Q3_threshold = Q3_baseline + Q3_DELTA
    R_df = pd.DataFrame(R_1, index=subject_ids, columns=item_ids)
    Q3_mat = R_df.corr(method="pearson")
    n_items = len(item_ids)
    flag_count: dict[str, int] = {}
    max_q3: dict[str, float] = {}
    worst_partner: dict[str, str] = {}
    for i in range(n_items):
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
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Temporal Development of the Baseline vs 1PL Table

    How does the auto-threshold 1PL leaderboard diverge from the `avg_epdms` baseline as submissions arrive chronologically? Same methodology as notebook 02, but on the auto-thresholded response matrix.

    Two Hydra multiruns keyed on the same temporal cutoff $k$:

    1. **1PL auto sweep**: `1pl_irt` × `seed=range(0,20)` × `n_first_by_time=range(5,48)` with `datasets.automatic_threshold=true`. `43 × 20 = 860` jobs.
    2. **Baseline sweep**: `avg_epdms` (deterministic) × `n_first_by_time=range(5,48)`. Continuous response matrix, so reusable from notebook 02.

    At each cutoff we build one table in the same schema as cell 10 above but now per-step. Two distinct deltas live on the table:

    - **`Δ rank`** (RdYlGn-tinted): `baseline_rank − mean_1pl_rank` at this cutoff. The cross-estimator gap at fixed time.
    - **`Δ step`** (colored by direction): `mean_1pl_rank[prev] − mean_1pl_rank[curr]`. How the team moved on the 1PL leaderboard between this cutoff and the previous one.

    ### Sweep commands

    Run [temporal_1pl.sh](temporal_1pl.sh) and [temporal_baseline.sh](temporal_baseline.sh) (the baseline sweep is identical to the one in `seed_stability/` and can be reused).
    """)
    return


@app.cell
def _(PROJECT_ROOT, RankingResult, pd, yaml):
    MULTIRUN_DIR_1PL_TEMPORAL = (
        PROJECT_ROOT
        / "outputs/experiments/01_1pl_prototype/auto_threshold/temporal_1pl"
    )
    _records: list[dict] = []
    for _d in MULTIRUN_DIR_1PL_TEMPORAL.iterdir():
        if not _d.is_dir() or not (_d / "ranking.csv").exists():
            continue
        _cfg_d = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())
        _records.append(
            {
                "step": int(_cfg_d["datasets"]["n_first_by_time"]),
                "seed": int(_cfg_d["ranking_algorithms"]["seed"]),
                "dir": _d,
            }
        )
    jobs_1pl = (
        pd.DataFrame(_records).sort_values(["step", "seed"]).reset_index(drop=True)
    )
    steps = sorted(jobs_1pl["step"].unique().tolist())
    rank_by_step_1pl: dict[int, pd.DataFrame] = {}
    for step, grp in jobs_1pl.groupby("step"):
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
        f"1pl: {len(jobs_1pl)} jobs over {len(steps)} cutoffs × {jobs_1pl['seed'].nunique()} seeds"
    )
    print(f"step range: {steps[0]} … {steps[-1]}")
    return rank_by_step_1pl, steps


@app.cell
def _(PROJECT_ROOT, RankingResult, pd, steps, yaml):
    MULTIRUN_DIR_BASELINE_TEMPORAL = (
        PROJECT_ROOT
        / "outputs/experiments/01_1pl_prototype/auto_threshold/temporal_baseline"
    )
    _records = []
    for _d in MULTIRUN_DIR_BASELINE_TEMPORAL.iterdir():
        if not _d.is_dir() or not (_d / "ranking.csv").exists():
            continue
        _cfg_d = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())
        _records.append({"step": int(_cfg_d["datasets"]["n_first_by_time"]), "dir": _d})
    jobs_baseline = pd.DataFrame(_records).sort_values("step").reset_index(drop=True)
    assert sorted(jobs_baseline["step"].unique().tolist()) == steps, (
        "baseline sweep cutoffs do not match the 1PL sweep"
    )
    baseline_rank_by_step: dict[int, pd.Series] = {}
    for _, _row in jobs_baseline.iterrows():
        _result = RankingResult.load(_row["dir"])
        _scores = pd.Series(_result.scores, index=_result.subject_ids)
        baseline_rank_by_step[int(_row["step"])] = _scores.rank(
            ascending=False, method="min"
        ).astype(int)
    print(f"baseline: {len(jobs_baseline)} jobs across {len(steps)} cutoffs")
    return (baseline_rank_by_step,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-Submission Labels and Temporal Deltas

    For each submission: its team name, its 1-based submission index within that team (chronological across all 47 submissions), and the temporal-delta marker encoding its 1PL-rank movement since the previous cutoff.

    Marker convention:

    - `▲ +N`: team moved up `N` 1PL positions since the previous cutoff
    - `▼ −N`: team moved down `N` 1PL positions
    - `★`: submission is new at this cutoff
    - `=`: no change
    """)
    return


@app.cell
def _(dataset, pd, rank_by_step_1pl: "dict[int, pd.DataFrame]", steps):
    ordered_subs = sorted(
        dataset.metas_dict["submissions"], key=lambda s: s.submitted_at
    )
    assert len(ordered_subs) >= steps[-1], (
        "sweep covers more submissions than are in the dataset"
    )
    team_counter: dict[str, int] = {}
    label_by_sid: dict[str, str] = {}
    for s in ordered_subs:
        team_counter[s.team_name] = team_counter.get(s.team_name, 0) + 1
        label_by_sid[s.eval_dir] = f"{s.team_name}-{team_counter[s.team_name]}"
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
    ### Per-Step Table

    One `Styler` per cutoff. Schema:

    | column | definition |
    |---|---|
    | `Δ step` | 1PL-rank movement since previous cutoff: `▲ +N`, `▼ −N`, `★` (new), `=` (unchanged). Colored navy / burgundy / green to distinguish winners, losers, and new entries |
    | `team` | `<team>-<n>`, where `n` is the submission's 1-based index within its team |
    | `baseline_rank` | rank under `avg_epdms` at this cutoff |
    | `1pl_rank` | mean rank across seeds under 1PL at this cutoff |
    | `Δ rank` | `baseline_rank − 1pl_rank`, averaged across seeds (positive = promoted by 1PL). RdYlGn gradient, symmetric around zero |
    | `Δ rank std` | seed-std of `baseline_rank − 1pl_rank` at this cutoff |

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
        baseline_rank_s = baseline_rank_by_step[step]
        ranks_1pl = rank_by_step_1pl[step]
        active = baseline_rank_s.index
        per_seed_delta = ranks_1pl.rsub(baseline_rank_s, axis=0)
        df = (
            pd.DataFrame(
                {
                    "Δ step": [_temporal_marker(sid, step) for sid in active],
                    "team": [label_by_sid[sid] for sid in active],
                    "baseline_rank": baseline_rank_s.values,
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
    ### Inline-Table Slider

    Render every cutoff's table once via `Styler.to_html()`, inline all of them into a single `slider.html`, then let a short JS block show only the panel whose `data-step` matches the slider value. No network round-trips on drag, so scrubbing is instant.
    """)
    return


@app.cell
def _(Path, build_table, steps):
    _DOCS_DIR = Path("docs/experiments/02_auto_1pl_prototype")
    _DOCS_DIR.mkdir(parents=True, exist_ok=True)
    tables_html = {step: build_table(step).to_html() for step in steps}
    ROW_PX = 28
    HEADER_PX = 48
    # Reserve vertical space equal to the largest table so the page height is
    # constant as the slider moves and the browser never scroll-jumps.
    panel_min_height = steps[-1] * ROW_PX + HEADER_PX
    panels = "\n".join(
        f'''<div class="ts-panel" data-step="{step}" style="display: {("block" if step == steps[0] else "none")}; min-height: {panel_min_height}px;">{html}</div>'''
        for (step, html) in tables_html.items()
    )
    slider_html = f'<style>\n.temporal-slider table {{\n  margin: 0 auto;\n  font-variant-numeric: tabular-nums;\n}}\n</style>\n<div class="temporal-slider" style="max-width: 900px; margin: 1em auto;">\n  <div style="display: flex; gap: 0.75em; align-items: center; margin-bottom: 0.75em;">\n    <span style="font-family: monospace;">step</span>\n    <input type="range" id="ts-step" min="{steps[0]}" max="{steps[-1]}"\n           value="{steps[0]}" style="flex: 1;">\n    <span id="ts-step-label" style="font-family: monospace; min-width: 2.5em; text-align: right;">{steps[0]}</span>\n  </div>\n  {panels}\n</div>\n<script>\n(function() {{\n  const slider = document.getElementById("ts-step");\n  const label = document.getElementById("ts-step-label");\n  const panels = document.querySelectorAll(".temporal-slider .ts-panel");\n  function update() {{\n    panels.forEach(p => {{\n      p.style.display = p.dataset.step === slider.value ? "block" : "none";\n    }});\n    label.textContent = slider.value;\n  }}\n  slider.addEventListener("input", update);\n}})();\n</script>\n'
    (_DOCS_DIR / "slider.html").write_text(slider_html)
    print(f"wrote {len(steps)} tables + slider to {_DOCS_DIR / 'slider.html'}")
    print(f"panel min-height: {panel_min_height}px")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Interactive Slider (Notebook)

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
    step_slider  # noqa: B018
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
