"""Per-method chess-Elo leaderboard, best submission per team.

For each of {1PL, 2PL, Beta, Beta3, ZOIB, ZOIB3} reads the 20-seed sweep
under outputs/experiments/08_leaderboard_best_per_team/<method>/sweep/,
hands the per-seed run directories to alpasim_metric.leaderboard.Leaderboard,
and emits:

  - subjects_<method>.csv: subject_id, team_name, score, score_std, rank,
    rank_lo, rank_hi (chess-Elo, sorted best-first).
  - items_<method>.csv: item_id, difficulty, difficulty_std, rank,
    rank_lo, rank_hi (sorted hardest-first).
  - leaderboard_<method>.png: horizontal errorbar plot of chess-Elo
    score per team, sorted best-first, with score_std as the error bar.
  - table_<method>.png: tabular render of the leaderboard with columns
    rank, team, rank spread ([rank_lo, rank_hi]), score (score +/-
    score_std), baseline rank (avg_epdms), delta rank (= baseline
    rank minus IRT rank; positive means IRT places the team better
    than the baseline).

The chess-Elo scale is pinned by two fixed anchor teams:
"Baseline: CV only" -> elo_low=1000 and "RAP" -> elo_high=1600. Their
eval_dirs are looked up from the dataset metadata before each
Leaderboard call.
"""

from __future__ import annotations

from pathlib import Path

import jaxtyping as jt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from beartype import beartype
from hydra.utils import instantiate
from omegaconf import OmegaConf

from alpasim_metric.common import colors
from alpasim_metric.common.help import setup_plot_style
from alpasim_metric.leaderboard import Leaderboard

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = PROJECT_ROOT / "outputs/experiments/08_leaderboard_best_per_team"
BASELINE_DIR = EXP_ROOT / "baseline"
OUT_DIR = Path(__file__).resolve().parent

ANCHOR_LOW_TEAM = "Baseline: CV"
ANCHOR_HIGH_TEAM = "RAP"
ELO_LOW = 1000.0
ELO_HIGH = 1600.0
RANK_LO_QUANTILE = 0.025
RANK_HI_QUANTILE = 0.975
UNCERTAINTY = "total"
RANK_SPREAD_METHOD = "monte_carlo"
RANK_SPREAD_N_SAMPLES = 10000

METHODS: tuple[tuple[str, str], ...] = (
    ("1pl", "1PL"),
    ("2pl", "2PL"),
    ("beta", "Beta"),
    ("beta3", "Beta3"),
    ("zoi_beta", "ZOIB"),
    ("zoi_beta3", "ZOIB3"),
)


@beartype
def _load_team_to_subject(method: str) -> dict[str, str]:
    """Map team_name to subject_id (eval_dir) from the dataset metadata.

    Reads the Hydra config of any fit so the mapping reflects the same
    filters the algorithm saw (best_per_team=true, number_submissions=false).
    """
    sweep_dir = EXP_ROOT / method / "sweep"
    any_job = next(
        d for d in sweep_dir.iterdir()
        if d.is_dir() and (d / ".hydra" / "config.yaml").exists()
    )
    cfg = OmegaConf.load(any_job / ".hydra" / "config.yaml")
    ds = instantiate(cfg.datasets)
    ds.load()
    submissions = ds.metas_dict["submissions"]
    return {s.team_name: s.eval_dir for s in submissions}


@beartype
def _resolve_anchor(team_to_sid: dict[str, str], team: str) -> str:
    """Look up a team's eval_dir, with a clear error if it is missing."""
    if team not in team_to_sid:
        available = ", ".join(sorted(team_to_sid)[:10])
        raise KeyError(
            f"anchor team {team!r} not in dataset; first 10 available: {available}"
        )
    return team_to_sid[team]


@beartype
def _build_leaderboard(method: str) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Run alpasim_metric.leaderboard.Leaderboard for one method.

    Returns the subjects table (with team_name attached), the items
    table, and the number of seeds aggregated.
    """
    sweep_dir = EXP_ROOT / method / "sweep"
    team_to_sid = _load_team_to_subject(method)
    sid_to_team = {sid: team for team, sid in team_to_sid.items()}
    board = Leaderboard(
        directory=sweep_dir,
        anchor_low=_resolve_anchor(team_to_sid, ANCHOR_LOW_TEAM),
        anchor_high=_resolve_anchor(team_to_sid, ANCHOR_HIGH_TEAM),
        elo_low=ELO_LOW,
        elo_high=ELO_HIGH,
        rank_lo_quantile=RANK_LO_QUANTILE,
        rank_hi_quantile=RANK_HI_QUANTILE,
        uncertainty=UNCERTAINTY,
        rank_spread_method=RANK_SPREAD_METHOD,
        rank_spread_n_samples=RANK_SPREAD_N_SAMPLES,
    )
    subjects = board.subjects.copy()
    subjects.insert(
        1,
        "team_name",
        subjects["subject_id"].map(lambda sid: sid_to_team.get(sid, sid[:8])),
    )
    return subjects, board.items, board.n_seeds


@jt.jaxtyped(typechecker=beartype)
def _plot_leaderboard(
    method: str, label: str, subjects: pd.DataFrame, n_seeds: int
) -> None:
    """Save a horizontal errorbar PNG: chess-Elo score per team."""
    n_subjects = len(subjects)
    fig_h = max(6.0, 0.18 * n_subjects + 1.2)
    fig, ax = plt.subplots(figsize=(8.0, fig_h))

    y = np.arange(n_subjects)
    score = subjects["score"].to_numpy()
    score_std = subjects["score_std"].to_numpy()

    ax.errorbar(
        score,
        y,
        xerr=score_std,
        fmt="o",
        markersize=4,
        capsize=2,
        elinewidth=0.9,
        color=colors.SUBJECT_COLOR,
        markeredgecolor="black",
        markeredgewidth=0.5,
    )
    labels = [
        f"{r}. {name}"
        for r, name in zip(subjects["rank"].to_numpy(), subjects["team_name"])
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Chess-Elo Score  (Mean +/- Std)")
    ax.set_ylabel("Position  (Sorted by Elo)")
    ax.set_axisbelow(True)
    ax.set_title(f"{label} Leaderboard, Best Per Team", loc="center")

    stats_text = f"n teams {n_subjects}\nn seeds {n_seeds}"
    ax.text(
        0.985,
        0.015,
        stats_text,
        transform=ax.transAxes,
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
    fig.tight_layout()
    out = OUT_DIR / f"leaderboard_{method}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


@jt.jaxtyped(typechecker=beartype)
def _plot_table(
    method: str,
    label: str,
    subjects: pd.DataFrame,
    n_seeds: int,
    baseline_ranks: dict[str, int],
) -> None:
    """Render the leaderboard as a standalone PNG table.

    Columns: Rank, Team, Rank Spread ([rank_lo, rank_hi]), Score
    (score +/- score_std on the chess-Elo scale), Baseline Rank
    (avg_epdms), Delta Rank (= Baseline Rank minus IRT Rank;
    positive means IRT places the team better than the baseline).
    """
    sorted_sub = subjects.sort_values("rank").reset_index(drop=True)
    n_subjects = len(sorted_sub)
    score = sorted_sub["score"].to_numpy()
    score_std = sorted_sub["score_std"].to_numpy()
    irt_ranks = sorted_sub["rank"].astype(int).to_numpy()
    base_ranks = np.array(
        [baseline_ranks[sid] for sid in sorted_sub["subject_id"].astype(str)],
        dtype=int,
    )
    deltas = base_ranks - irt_ranks

    columns = [
        "Rank", "Team", "Rank Spread", "Score", "Baseline Rank", "Delta Rank",
    ]
    cell_text = [
        [
            f"{ir}",
            t,
            f"[{int(round(rl))}, {int(round(rh))}]",
            f"{s:.0f} +/- {sd:.0f}",
            f"{br}",
            f"{d:+d}",
        ]
        for ir, t, rl, rh, s, sd, br, d in zip(
            irt_ranks,
            sorted_sub["team_name"].to_numpy(),
            sorted_sub["rank_lo"].to_numpy(),
            sorted_sub["rank_hi"].to_numpy(),
            score,
            score_std,
            base_ranks,
            deltas,
        )
    ]

    row_height = 0.32
    fig_h = max(3.5, row_height * (n_subjects + 1) + 1.0)
    fig, ax = plt.subplots(figsize=(9.5, fig_h))
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        colLabels=columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.4)
    for j, _ in enumerate(columns):
        cell = table[(0, j)]
        cell.set_facecolor("#1F4E79")
        cell.set_text_props(color="white", weight="bold")
        cell.set_edgecolor("#dddddd")
    for i, d in enumerate(deltas, start=1):
        for j in range(len(columns)):
            cell = table[(i, j)]
            cell.set_edgecolor("#dddddd")
            if i % 2 == 0:
                cell.set_facecolor("#f5f7fa")
        if d != 0:
            delta_cell = table[(i, len(columns) - 1)]
            delta_cell.set_text_props(
                color=("#1F4E79" if d > 0 else "#A83E3A"),
                weight="bold",
            )

    ax.set_title(
        f"{label} Leaderboard, Best Per Team  (n_seeds={n_seeds})",
        loc="center",
        pad=12,
    )
    fig.tight_layout()
    out = OUT_DIR / f"table_{method}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


@beartype
def _load_baseline_ranks() -> dict[str, int]:
    """Map subject_id (eval_dir) to its avg_epdms rank, 1 = best.

    Reads outputs/.../baseline/ranking.csv, which is sorted best-first
    by RankingResult.save, so the row index is the rank minus one.
    """
    csv_path = BASELINE_DIR / "ranking.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"baseline ranking missing at {csv_path}; run baseline/script.sh first"
        )
    df = pd.read_csv(csv_path)
    return {str(sid): i + 1 for i, sid in enumerate(df["subject_id"].astype(str))}


@beartype
def _print_table(label: str, subjects: pd.DataFrame, n_seeds: int) -> None:
    """Print the chess-Elo leaderboard for one method to stdout."""
    print(f"\n=== {label} (n_seeds={n_seeds}, n_teams={len(subjects)}) ===")
    show = subjects[
        ["rank", "team_name", "score", "score_std", "rank_lo", "rank_hi"]
    ].copy()
    show["score"] = show["score"].round(1)
    show["score_std"] = show["score_std"].round(1)
    show["rank_lo"] = show["rank_lo"].round(1)
    show["rank_hi"] = show["rank_hi"].round(1)
    with pd.option_context(
        "display.max_rows", None,
        "display.width", 200,
        "display.float_format", "{:.3f}".format,
    ):
        print(show.to_string(index=False))


@beartype
def main() -> None:
    setup_plot_style()
    baseline_ranks = _load_baseline_ranks()
    for method, label in METHODS:
        subjects, items, n_seeds = _build_leaderboard(method)
        subjects.to_csv(OUT_DIR / f"subjects_{method}.csv", index=False)
        items.to_csv(OUT_DIR / f"items_{method}.csv", index=False)
        _print_table(label, subjects, n_seeds)
        _plot_leaderboard(method, label, subjects, n_seeds)
        _plot_table(method, label, subjects, n_seeds, baseline_ranks)


if __name__ == "__main__":
    main()
