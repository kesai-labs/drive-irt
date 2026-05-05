import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1PL MCMC Hyperparameter Search

    **Goal:** Pick `num_samples` and `warmup_steps` for the NUTS path in [one_pl_irt.py](../../../alpasim_metric/ranking_algorithms/one_pl_irt.py). Unlike the SVI sweep, the figure of merit here is jointly the negative log-likelihood under the posterior mean and walltime: more draws and longer warmup buy lower NLL but at linear cost.

    ## Step 1. Run the sweep

    Run [mcmc_hp_sweep.sh](mcmc_hp_sweep.sh). Hydra multirun fans out over the `num_samples` x `warmup_steps` grid; each cell is a numbered subdirectory containing `loss.txt` and `walltime.txt`.

    ## Step 2. Pick the config

    Scan the joined table below for the lowest `loss` cell whose walltime you can afford, then update [1pl_irt.yaml](../../../alpasim_metric/configs/ranking_algorithms/1pl_irt.yaml).
    """)
    return


@app.cell
def _():
    from pathlib import Path

    import pandas as pd
    import yaml

    from alpasim_metric.common.help import setup_plot_style
    import tempfile

    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import numpy as np
    from scipy.stats import spearmanr
    import matplotlib.pyplot as plt


    setup_plot_style()

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return (
        OmegaConf,
        PROJECT_ROOT,
        Path,
        instantiate,
        np,
        pd,
        plt,
        spearmanr,
        tempfile,
        yaml,
    )


@app.cell
def _(PROJECT_ROOT, pd, yaml):
    SWEEP_DIR = (
        PROJECT_ROOT / "outputs/experiments/01_1pl_prototype/mcmc_hp/mcmc_sweep"
    )

    # Each numbered subdir is one cell of the multirun. Read both
    # alpasim_metric outputs (loss.txt, walltime.txt) and the resolved
    # Hydra config so the (num_samples, warmup_steps) keys are exact.
    records = []
    for _d in sorted(
        [
            _d
            for _d in SWEEP_DIR.iterdir()
            if _d.is_dir() and (_d / "loss.txt").exists() and (_d / "walltime.txt").exists()
        ],
        key=lambda p: int(p.name),
    ):
        _cfg = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())[
            "ranking_algorithms"
        ]
        records.append(
            {
                "job": int(_d.name),
                "num_samples": _cfg["num_samples"],
                "warmup_steps": _cfg["warmup_steps"],
                "loss": float((_d / "loss.txt").read_text().strip()),
                "walltime_s": float((_d / "walltime.txt").read_text().strip()),
            }
        )

    mcmc_df = pd.DataFrame(records).sort_values("loss").reset_index(drop=True)
    print(f"scanned {len(mcmc_df)} configs from {SWEEP_DIR}")
    print("best config:", mcmc_df.iloc[0].to_dict())
    return (mcmc_df,)


@app.cell
def _(mcmc_df):
    mcmc_df  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Loss vs walltime grid

    Pivoted views: rows = `warmup_steps`, columns = `num_samples`. Reading the two side by side shows where the NLL stops moving while walltime keeps growing.
    """)
    return


@app.cell
def _(mcmc_df):
    loss_grid = mcmc_df.pivot(
        index="warmup_steps", columns="num_samples", values="loss"
    )
    walltime_grid = mcmc_df.pivot(
        index="warmup_steps", columns="num_samples", values="walltime_s"
    )
    return loss_grid, walltime_grid


@app.cell
def _(loss_grid):
    loss_grid  # noqa: B018
    return


@app.cell
def _(walltime_grid):
    walltime_grid  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Parameter and Uncertainty Agreement

    Equal loss does not imply equal posterior. Each cell is compared against the lowest-loss cell and we report RMSE plus Spearman correlation on the per-subject scores, the per-item difficulties, and the matching posterior stds.

    The 1PL likelihood is invariant under a common shift `theta -> theta + c`, `b -> b + c`, so different fits land on different anchors. RMSE columns subtract each fit's own mean before differencing (theta over all subjects, b over the finite mask), so the location indeterminacy cannot dominate.

    Item difficulties are summarized twice. Globally, the `Normal(0, 1e3)` prior on `b` lets all-pass / all-fail items wander anywhere inside the prior, which inflates RMSE without telling us anything about the fit. The "finite" columns restrict to items the data actually identifies, defined as `|b| < 10` and `b_std < 10` in the reference cell. `b_rmse_all_uncentered` keeps the unmasked, unshifted view to make the wandering visible.
    """)
    return


@app.cell
def _(PROJECT_ROOT, pd):
    # Cache the lowest-loss MCMC reference and the finite-item mask so both the
    # MCMC self-comparison and the SVI cross-comparison can re-use them.
    _ref_dir = (
        PROJECT_ROOT
        / "outputs/experiments/01_1pl_prototype/mcmc_hp/mcmc_sweep"
    )
    # Pick the lowest-loss cell. We re-scan instead of indexing into mcmc_df
    # so this cell does not depend on mcmc_df's column layout.
    _candidates = [
        p for p in _ref_dir.iterdir() if p.is_dir() and (p / "loss.txt").exists()
    ]
    ref_job = min(
        _candidates,
        key=lambda p: float((p / "loss.txt").read_text().strip()),
    )
    ref_rk = (
        pd.read_csv(ref_job / "ranking.csv")
        .sort_values("subject_id")
        .reset_index(drop=True)
    )
    ref_it = (
        pd.read_csv(ref_job / "item_params.csv")
        .sort_values("item_id")
        .reset_index(drop=True)
    )
    finite_mask = (ref_it["difficulty"].abs() < 10).to_numpy() & (
        ref_it["difficulty_std"] < 10
    ).to_numpy()
    print(f"reference: {ref_job.name} (lowest MCMC loss)")
    print(f"finite items: {int(finite_mask.sum())} of {len(finite_mask)}")
    return finite_mask, ref_it, ref_job, ref_rk


@app.cell
def _(PROJECT_ROOT, finite_mask, mcmc_df, np, pd, ref_it, ref_rk, spearmanr):
    _sweep_dir = (
        PROJECT_ROOT / "outputs/experiments/01_1pl_prototype/mcmc_hp/mcmc_sweep"
    )

    _ref_theta = ref_rk["score"].to_numpy()
    _ref_theta_c = _ref_theta - _ref_theta.mean()
    _ref_b_fin = ref_it["difficulty"].to_numpy()[finite_mask]
    _ref_b_c_fin = _ref_b_fin - _ref_b_fin.mean()
    _ref_theta_std = ref_rk["score_std"].to_numpy()
    _ref_b_std_fin = ref_it["difficulty_std"].to_numpy()[finite_mask]

    _rows = []
    for _, _r in mcmc_df.iterrows():
        _d = _sweep_dir / str(int(_r["job"]))
        _rk = (
            pd.read_csv(_d / "ranking.csv")
            .sort_values("subject_id")
            .reset_index(drop=True)
        )
        _it = (
            pd.read_csv(_d / "item_params.csv")
            .sort_values("item_id")
            .reset_index(drop=True)
        )
        _theta = _rk["score"].to_numpy()
        _theta_c = _theta - _theta.mean()
        _b_fin = _it["difficulty"].to_numpy()[finite_mask]
        _b_c_fin = _b_fin - _b_fin.mean()
        _b_d_all = _it["difficulty"].to_numpy() - ref_it["difficulty"].to_numpy()
        _rows.append(
            {
                "job": int(_r["job"]),
                "num_samples": int(_r["num_samples"]),
                "warmup_steps": int(_r["warmup_steps"]),
                "loss": float(_r["loss"]),
                "theta_rmse_c": float(
                    np.sqrt(((_theta_c - _ref_theta_c) ** 2).mean())
                ),
                "theta_std_rmse": float(
                    np.sqrt(
                        ((_rk["score_std"].to_numpy() - _ref_theta_std) ** 2).mean()
                    )
                ),
                "theta_spearman": float(spearmanr(_ref_theta, _theta).statistic),
                "b_rmse_c_finite": float(
                    np.sqrt(((_b_c_fin - _ref_b_c_fin) ** 2).mean())
                ),
                "b_std_rmse_finite": float(
                    np.sqrt(
                        (
                            (
                                _it["difficulty_std"].to_numpy()[finite_mask]
                                - _ref_b_std_fin
                            )
                            ** 2
                        ).mean()
                    )
                ),
                "b_spearman_finite": float(spearmanr(_ref_b_fin, _b_fin).statistic),
                "b_rmse_all_uncentered": float(np.sqrt((_b_d_all**2).mean())),
            }
        )
    agreement_df = pd.DataFrame(_rows)
    return (agreement_df,)


@app.cell
def _(agreement_df):
    agreement_df  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Comparison with SVI (§1.10 Seed Sweep)

    The 30 SVI seeds from [seed_sweep](../leaderboard/seed_sweep) are paired against the same lowest-loss MCMC cell. The columns repeat the agreement metrics above, plus `theta_std_ratio` and `b_std_ratio_finite` (SVI mean std / MCMC mean std), so the variational underestimation of posterior width is legible.

    Caveats this comparison absorbs:

    - **Different priors.** SVI runs use `priors: hierarchical`; MCMC uses `priors: vague`. Hierarchical pools degenerate items toward the population mean; vague leaves them inside `Normal(0, 1e3)`. We keep the same `|b| < 10`, `b_std < 10` mask defined on the MCMC ref so the comparison stays apples-to-apples on data-identified items.
    - **Different anchors.** Same shift invariance as above; theta is centered over all subjects, b over the finite mask.
    """)
    return


@app.cell
def _(PROJECT_ROOT, finite_mask, np, pd, ref_it, ref_rk, spearmanr):

    _svi_dir = (
        PROJECT_ROOT / "outputs/experiments/01_1pl_prototype/leaderboard/seed_sweep"
    )

    _ref_theta = ref_rk["score"].to_numpy()
    _ref_theta_c = _ref_theta - _ref_theta.mean()
    _ref_theta_std = ref_rk["score_std"].to_numpy()
    _ref_b_fin = ref_it["difficulty"].to_numpy()[finite_mask]
    _ref_b_c_fin = _ref_b_fin - _ref_b_fin.mean()
    _ref_b_std_fin = ref_it["difficulty_std"].to_numpy()[finite_mask]

    _seed_dirs = sorted(
        [p for p in _svi_dir.iterdir() if p.is_dir() and (p / "ranking.csv").exists()],
        key=lambda p: int(p.name),
    )
    _rows = []
    for _d in _seed_dirs:
        _rk = (
            pd.read_csv(_d / "ranking.csv")
            .sort_values("subject_id")
            .reset_index(drop=True)
        )
        _it = (
            pd.read_csv(_d / "item_params.csv")
            .sort_values("item_id")
            .reset_index(drop=True)
        )
        _theta = _rk["score"].to_numpy()
        _theta_c = _theta - _theta.mean()
        _b_fin = _it["difficulty"].to_numpy()[finite_mask]
        _b_c_fin = _b_fin - _b_fin.mean()
        _theta_std = _rk["score_std"].to_numpy()
        _b_std_fin = _it["difficulty_std"].to_numpy()[finite_mask]
        _rows.append(
            {
                "seed": int(_d.name),
                "theta_rmse_c": float(
                    np.sqrt(((_theta_c - _ref_theta_c) ** 2).mean())
                ),
                "theta_std_ratio": float(_theta_std.mean() / _ref_theta_std.mean()),
                "theta_spearman": float(spearmanr(_ref_theta, _theta).statistic),
                "b_rmse_c_finite": float(
                    np.sqrt(((_b_c_fin - _ref_b_c_fin) ** 2).mean())
                ),
                "b_std_ratio_finite": float(
                    _b_std_fin.mean() / _ref_b_std_fin.mean()
                ),
                "b_spearman_finite": float(spearmanr(_ref_b_fin, _b_fin).statistic),
            }
        )
    svi_vs_mcmc_df = pd.DataFrame(_rows)
    return (svi_vs_mcmc_df,)


@app.cell
def _(svi_vs_mcmc_df):
    svi_vs_mcmc_df  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Mean and std across the 30 SVI seeds. Look at the `std_ratio` rows: SVI compresses theta std by ~8% and item std by ~14% relative to MCMC, the well-known variational underestimation of posterior width.
    """)
    return


@app.cell
def _(svi_vs_mcmc_df):
    svi_summary = svi_vs_mcmc_df.drop(columns=["seed"]).agg(["mean", "std"])
    svi_summary  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Single-Seed Leaderboard: SVI vs MCMC

    The latent-scale agreement above tells us SVI and MCMC fit nearly the same posterior on data-identified parameters; the question now is whether that translates to the chess-Elo leaderboard the user actually reads.

    Both boards are built through [`alpasim_metric.leaderboard.Leaderboard`](../../../alpasim_metric/leaderboard/leaderboard.py) on a one-seed directory: SVI seed 0 (the §1.10 anchor seed) and the lowest-loss MCMC cell. Anchors `Baseline: CV-1 -> 1000` and `RAP-2 -> 1600` are shared, so both Elo scales are pinned identically and `score` differences across the two boards are physical Elo points. `uncertainty: posterior` so the std column reports the IRT fit's data-side uncertainty (with one seed, the seed-variance term is zero).
    """)
    return


@app.cell
def _(OmegaConf, PROJECT_ROOT, Path, instantiate, ref_job, tempfile):
    SVI_SEED = 0
    svi_seed_dir = (
        PROJECT_ROOT
        / f"outputs/experiments/01_1pl_prototype/leaderboard/seed_sweep/{SVI_SEED}"
    )

    # Pull the dataset off either fit's hydra config; the team_name <->
    # eval_dir map is shared since both fit the same data.
    _full_cfg = OmegaConf.load(svi_seed_dir / ".hydra" / "config.yaml")
    _dataset = instantiate(_full_cfg.datasets)
    _dataset.load()
    team_name_to_eval_dir = {
        s.team_name: s.eval_dir for s in _dataset.metas_dict["submissions"]
    }
    eval_dir_to_team_name = {v: k for k, v in team_name_to_eval_dir.items()}
    anchor_low_id = team_name_to_eval_dir["Baseline: CV-1"]
    anchor_high_id = team_name_to_eval_dir["RAP-2"]

    _cfg_template = OmegaConf.load(
        PROJECT_ROOT / "alpasim_metric/configs/leaderboard.yaml"
    )

    # Leaderboard scans subdirectories of `directory` for ranking.csv +
    # item_params.csv pairs. We want a one-seed board, so symlink the
    # source run as the only subdir of a fresh temp parent.
    def _build_one_seed_board(source: Path):
        _scratch = Path(tempfile.mkdtemp(prefix="alpasim_one_seed_"))
        _sub = _scratch / "0"
        _sub.mkdir()
        for _name in ("ranking.csv", "item_params.csv"):
            (_sub / _name).symlink_to(source / _name)
        _cfg = OmegaConf.merge(
            _cfg_template,
            OmegaConf.create(
                {
                    "directory": str(_scratch),
                    "anchor_low": anchor_low_id,
                    "anchor_high": anchor_high_id,
                    "uncertainty": "posterior",
                }
            ),
        )
        return instantiate(_cfg)

    svi_board = _build_one_seed_board(svi_seed_dir)
    mcmc_board = _build_one_seed_board(ref_job)
    print(
        f"SVI seed {SVI_SEED}: {len(svi_board.subjects)} subjects, "
        f"{len(svi_board.items)} items"
    )
    print(
        f"MCMC ref ({ref_job.name}): {len(mcmc_board.subjects)} subjects, "
        f"{len(mcmc_board.items)} items"
    )
    return SVI_SEED, eval_dir_to_team_name, mcmc_board, svi_board


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Subject Leaderboard Comparison

    One row per team, sorted by SVI Elo. `elo_diff` is `svi - mcmc` on the shared Elo scale; `std_ratio` is `svi_std / mcmc_std` (values < 1 mean SVI underestimates the posterior width); `rank_diff` is `svi_rank - mcmc_rank`.
    """)
    return


@app.cell
def _(eval_dir_to_team_name, mcmc_board, svi_board):
    def _label(df):
        out = df.copy()
        out["team"] = out["subject_id"].map(
            lambda eid: eval_dir_to_team_name.get(eid, eid)
        )
        return out

    _svi_s = _label(svi_board.subjects)
    _mcmc_s = _label(mcmc_board.subjects)
    subject_compare = (
        _svi_s.set_index("subject_id")[["team", "score", "score_std", "rank"]]
        .rename(
            columns={
                "score": "svi_elo",
                "score_std": "svi_std",
                "rank": "svi_rank",
            }
        )
        .join(
            _mcmc_s.set_index("subject_id")[["score", "score_std", "rank"]].rename(
                columns={
                    "score": "mcmc_elo",
                    "score_std": "mcmc_std",
                    "rank": "mcmc_rank",
                }
            )
        )
    )
    subject_compare["elo_diff"] = subject_compare["svi_elo"] - subject_compare["mcmc_elo"]
    subject_compare["std_ratio"] = subject_compare["svi_std"] / subject_compare["mcmc_std"]
    subject_compare["rank_diff"] = (
        subject_compare["svi_rank"] - subject_compare["mcmc_rank"]
    )
    subject_compare = subject_compare.sort_values("svi_rank").reset_index()[
        [
            "team",
            "svi_rank",
            "mcmc_rank",
            "rank_diff",
            "svi_elo",
            "mcmc_elo",
            "elo_diff",
            "svi_std",
            "mcmc_std",
            "std_ratio",
        ]
    ]
    return (subject_compare,)


@app.cell
def _(subject_compare):
    subject_compare  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Headline numbers across all subjects: mean elo_diff and rank_diff (closer to zero is better agreement), and the median std_ratio (SVI vs MCMC posterior std on the Elo scale).
    """)
    return


@app.cell
def _(np, pd, subject_compare):
    # Build the summary explicitly: pandas .agg() refuses to mix named
    # aggregations with a lambda in this version, so compute per-column.
    _cols = ["elo_diff", "rank_diff", "std_ratio"]
    subject_summary = pd.DataFrame(
        {
            c: {
                "mean": float(subject_compare[c].mean()),
                "std": float(subject_compare[c].std()),
                "median": float(subject_compare[c].median()),
                "abs_max": float(np.abs(subject_compare[c]).max()),
            }
            for c in _cols
        }
    )
    subject_summary  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Subject Leaderboard Plot

    Both boards on a single axis: SVI in C0 (blue), MCMC in C1 (orange), errorbars are `score_std` (posterior). Subjects ordered by SVI rank (best at top). The visible gap between the SVI bars and the MCMC bars at each row is `elo_diff`; the visible width difference is the SVI vs MCMC posterior std compression.
    """)
    return


@app.cell
def _(SVI_SEED, np, plt, ref_job, subject_compare):
    _df = subject_compare
    _n = len(_df)
    _y = np.arange(_n)
    _fig, _ax = plt.subplots(1, 1, figsize=(9, max(4.0, 0.18 * _n)))
    _ax.errorbar(
        _df["svi_elo"], _y - 0.18,
        xerr=_df["svi_std"],
        fmt="o", markersize=3, capsize=2, elinewidth=1,
        color="C0", label=f"SVI (seed {SVI_SEED})",
    )
    _ax.errorbar(
        _df["mcmc_elo"], _y + 0.18,
        xerr=_df["mcmc_std"],
        fmt="o", markersize=3, capsize=2, elinewidth=1,
        color="C1", label=f"MCMC (job {ref_job.name})",
    )
    _ax.axvline(1000.0, color="#cccccc", linewidth=0.7, linestyle="--")
    _ax.axvline(1600.0, color="#cccccc", linewidth=0.7, linestyle="--")
    _ax.set_yticks(_y)
    _ax.set_yticklabels(
        [f"{r}. {t}" for r, t in zip(_df["svi_rank"], _df["team"])],
        fontsize=7,
    )
    _ax.invert_yaxis()
    _ax.set_xlabel("Elo (Mean +/- Posterior Std)")
    _ax.set_ylabel("Rank Position (SVI Order)")
    _ax.set_title("SVI vs MCMC Single-Seed Leaderboard")
    _ax.legend(loc="lower right", fontsize=8)
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
