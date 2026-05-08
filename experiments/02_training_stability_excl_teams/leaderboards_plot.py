"""Per-algorithm leaderboard plot: rank range across seeds, teams excluded.

For each of {1PL, 2PL, Beta, Beta3, ZOIB, ZOIB3} reads the
num_particles=16 cell of the seed sweep (the YAML default; matches what
a single out-of-the-box fit produces), forms the (S, n_seeds) ability
matrix, ranks subjects per seed (1 = best, ties at the better rank),
and plots a horizontal errorbar per subject: mean dot, [min, max]
whiskers across the seeds.

This experiment drops {DriveFuture, Coda, IRL-VLA} from the dataset,
so the matrix is smaller than the live leaderboard. Otherwise mirrors
experiments/05_training_stability_default_yaml/leaderboards_plot.py.

One PNG per algorithm under
experiments/02_training_stability_excl_teams/leaderboard_<method>.png.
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
from alpasim_metric.ranking_algorithms import RankingResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = PROJECT_ROOT / "outputs/experiments/02_training_stability_excl_teams"
OUT_DIR = Path(__file__).resolve().parent
# YAML default for every algorithm in alpasim_metric/configs/ranking_algorithms/.
DEFAULT_NUM_PARTICLES = 16

METHODS: tuple[tuple[str, str], ...] = (
    ("1pl", "1PL"),
    ("2pl", "2PL"),
    ("beta", "Beta"),
    ("beta3", "Beta3"),
    ("zoi_beta", "ZOIB"),
    ("zoi_beta3", "ZOIB3"),
)


@beartype
def _load_default_seeds(method: str) -> pd.DataFrame:
    """Stack every seed's ability vector at the YAML default num_particles.

    Returns an (S, n_seeds) DataFrame with subject_ids on the rows and
    seed integers as columns, sorted by seed.
    """
    sweep_dir = EXP_ROOT / method / "sweep"
    job_dirs = sorted(d for d in sweep_dir.iterdir() if d.is_dir() and (d / "ranking.csv").exists())
    assert job_dirs, f"no jobs in {sweep_dir}"
    cols: list[pd.Series] = []
    for d in job_dirs:
        cfg = OmegaConf.load(d / ".hydra" / "config.yaml")
        if int(cfg.ranking_algorithms.num_particles) != DEFAULT_NUM_PARTICLES:
            continue
        seed = int(cfg.ranking_algorithms.seed)
        r = RankingResult.load(d)
        cols.append(pd.Series(r.scores, index=r.subject_ids, name=seed))
    assert cols, (
        f"no num_particles={DEFAULT_NUM_PARTICLES} jobs in {sweep_dir}; "
        f"sweep was incomplete"
    )
    return pd.concat(cols, axis=1).sort_index(axis=1)


@beartype
def _load_subject_label_map() -> dict[str, str]:
    """Map subject_id (eval_dir hash) to the friendly team-N team_name.

    Reads the dataset config from one of the existing fits so the
    mapping matches the data the algorithms saw (deduplication, team
    exclusion, renames, number_submissions=true etc. all already applied).
    """
    any_job = next(
        d for d in (EXP_ROOT / METHODS[0][0] / "sweep").iterdir()
        if d.is_dir() and (d / ".hydra" / "config.yaml").exists()
    )
    cfg = OmegaConf.load(any_job / ".hydra" / "config.yaml")
    ds = instantiate(cfg.datasets)
    ds.load()
    submissions = ds.metas_dict["submissions"]
    return {s.eval_dir: s.team_name for s in submissions}


@jt.jaxtyped(typechecker=beartype)
def _rank_summary(
    scores: pd.DataFrame,
) -> pd.DataFrame:
    """Per-subject mean / min / max rank across the seeds, sorted best-first.

    Ranks are computed per seed with 1 = best ability and ties getting
    the better rank (`method='min'`). Sorting by mean rank puts the
    consistently-top subjects on top of the figure.
    """
    ranks = scores.rank(axis=0, method="min", ascending=False)
    return (
        pd.DataFrame(
            {
                "min": ranks.min(axis=1),
                "mean": ranks.mean(axis=1),
                "max": ranks.max(axis=1),
            }
        )
        .sort_values("mean")
    )


@beartype
def _plot_one(method: str, scores: pd.DataFrame, name_map: dict[str, str]) -> None:
    """Save a single horizontal-errorbar leaderboard PNG for one method."""
    summary = _rank_summary(scores)
    n_subjects = len(summary)
    n_seeds = scores.shape[1]

    # Figure height scales with the row count so labels stay legible.
    # ~0.18 inches per row matches the user-supplied reference at 51
    # rows (~9 inches tall) and stays readable at any S we run here.
    fig_h = max(6.0, 0.18 * n_subjects + 1.2)
    fig, ax = plt.subplots(figsize=(8.0, fig_h))

    y = np.arange(n_subjects)
    means = summary["mean"].to_numpy()
    lo = means - summary["min"].to_numpy()
    hi = summary["max"].to_numpy() - means

    ax.errorbar(
        means,
        y,
        xerr=[lo, hi],
        fmt="o",
        markersize=4,
        capsize=2,
        elinewidth=0.9,
        color=colors.SUBJECT_COLOR,
        markeredgecolor="black",
        markeredgewidth=0.5,
    )
    # Row labels: "<position>. <team-N>" so the figure stands alone
    # without needing a separate position column. Position is the
    # 1-based mean-rank order, so it is always 1..n top-to-bottom.
    labels = [
        f"{i + 1}. {name_map.get(sid, sid[:8])}"
        for i, sid in enumerate(summary.index)
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Rank Across Seeds  (Mean, Min to Max)")
    ax.set_ylabel("Position  (Sorted by Mean Rank)")
    ax.set_axisbelow(True)

    stats_text = (
        f"n teams {n_subjects}\n"
        f"n seeds {n_seeds}"
    )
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
    # Single-panel figure: no title (plotting.md). The method label
    # is in the filename and could be added by the caller.
    fig.tight_layout()
    out = OUT_DIR / f"leaderboard_{method}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


@beartype
def main() -> None:
    setup_plot_style()
    name_map = _load_subject_label_map()
    for method, _ in METHODS:
        scores = _load_default_seeds(method)
        _plot_one(method, scores, name_map)


if __name__ == "__main__":
    main()
