import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1PL Chess-Elo Leaderboard (Best per Team)

    **Question:** what does the 1PL leaderboard look like once each team
    is collapsed to its single best submission, the per-seed scores are
    pinned to a chess-Elo scale, and the posterior + between-seed
    uncertainty is folded together?

    Same construction as [leaderboard.py](../leaderboard/leaderboard.py),
    except the dataset is loaded with `best_per_team=true` and
    `number_submissions=false`, so each team contributes exactly one row
    (its best-scoring submission, named by the raw team name with no `-N`
    suffix). This eliminates within-team redundancy and gives a cleaner
    picture of team-level ability estimates.

    The first sorted seed pins two anchor subjects to (`elo_low`,
    `elo_high`); every other seed is LSQ-aligned to that anchor seed (see
    [Leaderboard](../../../alpasim_metric/leaderboard/leaderboard.py)).
    Per-seed ranks feed a 95% rank CI. The `score_std` column reports
    posterior, seed, or total variance depending on the `uncertainty`
    setting in [leaderboard.yaml](../../../alpasim_metric/configs/leaderboard.yaml).

    Config defaults: `Baseline: CV` to 1000 (rock-bottom team) and `RAP`
    to 1600 (a mid-pack team). Subjects above RAP land above 1600 by
    construction; this is intended.

    ## Step 1. Run the sweep

    Run [seed_sweep.sh](seed_sweep.sh).

    ## Step 2. Build the leaderboard
    """)
    return


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from alpasim_metric.common.help import setup_plot_style

    setup_plot_style()
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return OmegaConf, PROJECT_ROOT, instantiate, np, plt


@app.cell
def _(OmegaConf, PROJECT_ROOT, instantiate):
    MULTIRUN_DIR = (
        PROJECT_ROOT
        / "outputs/experiments/01_1pl_prototype/leaderboard_best_per_team/seed_sweep"
    )

    # Pull the dataset from the first job's hydra config to recover the
    # team_name <-> eval_dir mapping. eval_dir is the subject_id stored in
    # ranking.csv; team_name is what we want on the leaderboard rows.
    _job_dirs = sorted(
        d
        for d in MULTIRUN_DIR.iterdir()
        if d.is_dir() and (d / "ranking.csv").exists()
    )
    assert _job_dirs, f"no ranking jobs found in {MULTIRUN_DIR}"
    _full_cfg = OmegaConf.load(_job_dirs[0] / ".hydra" / "config.yaml")
    dataset = instantiate(_full_cfg.datasets)
    dataset.load()
    team_name_to_eval_dir = {
        s.team_name: s.eval_dir for s in dataset.metas_dict["submissions"]
    }
    eval_dir_to_team_name = {v: k for k, v in team_name_to_eval_dir.items()}
    return MULTIRUN_DIR, eval_dir_to_team_name, team_name_to_eval_dir


@app.cell
def _(
    MULTIRUN_DIR,
    OmegaConf,
    PROJECT_ROOT,
    instantiate,
    team_name_to_eval_dir,
):
    # The yaml requires anchor_low / anchor_high as the raw subject_ids
    # (eval_dir hashes for NavHard). Pick anchors by friendly team name
    # here and resolve to eval_dirs before letting Hydra build the
    # Leaderboard via _target_. With number_submissions=false the names
    # carry no `-N` suffix.
    anchor_low_name = "Baseline: CV"
    anchor_high_name = "RAP"
    cfg = OmegaConf.load(
        PROJECT_ROOT / "alpasim_metric/configs/leaderboard.yaml"
    )
    cfg.directory = str(MULTIRUN_DIR)
    cfg.anchor_low = team_name_to_eval_dir[anchor_low_name]
    cfg.anchor_high = team_name_to_eval_dir[anchor_high_name]
    board = instantiate(cfg)
    uncertainty_mode = cfg.uncertainty
    print(
        f"n_seeds={board.n_seeds}, subjects={len(board.subjects)}, "
        f"items={len(board.items)}, uncertainty={uncertainty_mode}"
    )
    return anchor_high_name, anchor_low_name, board, uncertainty_mode


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Subject Leaderboard

    Subjects best-first, one row per team. `score` is the Elo on the
    pinned scale; `score_std` is determined by the `uncertainty` setting
    in the yaml (posterior, seed, or total). `rank_lo` / `rank_hi` are
    the best and worst plausible position for the team, derived from
    `score_std` via the `rank_spread_method` selected in the yaml.
    """)
    return


@app.cell
def _(board, eval_dir_to_team_name):
    subjects = board.subjects.copy()
    subjects["subject_id"] = subjects["subject_id"].map(
        lambda eid: eval_dir_to_team_name.get(eid, eid)
    )
    subjects = subjects.set_index("subject_id")
    subjects[["score", "score_std", "rank", "rank_lo", "rank_hi"]]
    return (subjects,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Item Leaderboard

    Items hardest-first. The anchor seed's difficulty scale is the
    reference (no chess pinning); other seeds are LSQ-aligned to it.
    `rank_lo` / `rank_hi` are the hardest and easiest plausible position
    for the route, derived from `difficulty_std` via the same
    `rank_spread_method` as subjects.
    """)
    return


@app.cell
def _(board):
    items = board.items.set_index("item_id")
    items[["difficulty", "difficulty_std", "rank", "rank_lo", "rank_hi"]]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Subject Leaderboard Plot

    Lollipop chart sorted by Elo (best at top). Marker is the mean Elo;
    horizontal bar spans `score_std` (whichever uncertainty mode the yaml
    selected). The right-margin `[rank_lo, rank_hi]` is the rank band
    derived from `score_std` via the configured `rank_spread_method`.
    """)
    return


@app.cell
def _(
    anchor_high_name,
    anchor_low_name,
    board,
    np,
    plt,
    subjects,
    uncertainty_mode,
):
    _df = subjects
    _names = list(_df.index)
    _n = len(_names)
    _y = np.arange(_n)
    _scores = _df["score"].values
    _stds = _df["score_std"].values
    _rlo = _df["rank_lo"].values
    _rhi = _df["rank_hi"].values
    _labels = [f"{i + 1}. {name}" for i, name in enumerate(_names)]

    _fig, _ax = plt.subplots(1, 1, figsize=(9, max(4.0, 0.18 * _n)))
    _ax.errorbar(
        _scores, _y,
        xerr=_stds,
        fmt="o",
        markersize=4,
        capsize=3,
        elinewidth=1,
        color="C0",
    )
    for _yi, _lo, _hi in zip(_y, _rlo, _rhi):
        _ax.text(
            _scores.max() + 0.04 * (_scores.max() - _scores.min()),
            _yi,
            f"[{int(_lo)}, {int(_hi)}]",
            va="center",
            ha="left",
            fontsize=7,
            color="#555555",
        )
    _ax.axvline(1000.0, color="#cccccc", linewidth=0.7, linestyle="--")
    _ax.axvline(1600.0, color="#cccccc", linewidth=0.7, linestyle="--")
    _ax.set_yticks(_y)
    _ax.set_yticklabels(_labels, fontsize=8)
    _ax.invert_yaxis()
    _ax.set_xlabel(f"Elo (Mean +/- {uncertainty_mode.capitalize()} Std)")
    _ax.set_ylabel("Rank Position")
    _ax.set_title("NavHard Leaderboard")
    _ax.text(
        0.98, 0.02,
        f"n teams {_n}\nn seeds {board.n_seeds}\n"
        f"anchors: {anchor_low_name} -> 1000, {anchor_high_name} -> 1600\n"
        f"uncertainty: {uncertainty_mode}",
        transform=_ax.transAxes,
        ha="right", va="bottom",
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


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
