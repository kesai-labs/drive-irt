"""Fit the 3x3 toy leaderboard and render assets/toy_leaderboard_{light,dark}.gif."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, FancyBboxPatch

import drive_irt as di

subject_ids = ["Model A", "Model B", "Model C"]
item_ids = ["Empty highway", "Unprotected left", "Night jaywalker"]
scores = pd.DataFrame(
    [
        [1.0, np.nan, np.nan],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    index=subject_ids,
    columns=item_ids,
)
response_matrix = scores.to_numpy()

average_scores = np.nanmean(response_matrix, axis=1)
fit = di.BinaryIRT("1pl", epochs=1000, num_particles=32, device="cpu").fit(scores)
abilities = fit.subjects["score"].loc[subject_ids].to_numpy()
difficulties = fit.items["difficulty"].loc[item_ids].to_numpy()
print(fit.subjects.round(2))
print(fit.items.round(2))

THEMES = {
    "light": {
        "background": "#ffffff",
        "card": "#f6f8fa",
        "track": "#e3e8ee",
        "ink": "#212529",
        "muted": "#6c757d",
        "faint": "#ced4da",
        "bar": "#5b93dd",
        "winner": "#e8890c",
    },
    "dark": {
        "background": "#0d1117",
        "card": "#161b22",
        "track": "#262d37",
        "ink": "#e6edf3",
        "muted": "#8b949e",
        "faint": "#3d444d",
        "bar": "#3e6fb8",
        "winner": "#f2a93b",
    },
}
PASS_FILL, PASS_TEXT, FAIL_FILL, FAIL_TEXT = "#a9c8f2", "#152a4d", "#2f4f85", "#ffffff"
DIFFICULTY_NAMES = ["easy", "medium", "hard"]
FPS, HOLD, MOVE = 20, 50, 18
ABILITY_AXIS_MIN, ABILITY_AXIS_MAX = -1.5, 1.5
WIDTH, HEIGHT = 9.0, 4.6
CELL_X, CELL_STEP, CELL_W, CELL_H = 1.75, 1.38, 1.22, 0.58
BAR_X, BAR_W, BAR_H = 6.15, 1.75, 0.3
ROW_TOP, ROW_STEP = 2.62, 0.78

ability_lengths = (abilities - ABILITY_AXIS_MIN) / (ABILITY_AXIS_MAX - ABILITY_AXIS_MIN)
average_rows = np.argsort(np.argsort(-average_scores)).astype(float)
ability_rows = np.argsort(np.argsort(-abilities)).astype(float)

# (title, subtitle, show difficulty, blend from average to IRT) per held scene.
scenes = [
    ("Average score: Model A wins", "100% beats 67% beats 33%", False, 0.0),
    (
        "But scenarios are not equally hard",
        "IRT learns a difficulty for each one",
        True,
        0.0,
    ),
    (
        "IRT ability: Model B wins",
        "Model A only passed what everyone passes",
        True,
        1.0,
    ),
]
frames: list[tuple[int, float]] = []
for scene_index, scene in enumerate(scenes):
    if scene_index > 0 and scene[3] != scenes[scene_index - 1][3]:
        frames += [(scene_index, (step + 1) / MOVE) for step in range(MOVE)]
    frames += [(scene_index, 1.0)] * HOLD


def rounded_box(
    x: float, y: float, width: float, height: float, radius: float, **style: object
) -> FancyBboxPatch:
    """Rounded rectangle with its lower-left corner at (x, y)."""
    return FancyBboxPatch(
        (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}", **style
    )


def draw(frame: tuple[int, float], ax: plt.Axes, theme: dict[str, str]) -> None:
    """Draw one animation frame: the scene index and its transition progress."""
    scene_index, progress = frame
    title, subtitle, show_difficulty, target_blend = scenes[scene_index]
    previous_blend = scenes[scene_index - 1][3] if scene_index > 0 else target_blend
    eased = progress * progress * (3 - 2 * progress)
    blend = previous_blend + (target_blend - previous_blend) * eased
    lengths = (1 - blend) * average_scores + blend * ability_lengths
    rows = (1 - blend) * average_rows + blend * ability_rows
    show_ability = blend > 0.5
    winner = int(np.argmax(abilities if show_ability else average_scores))

    ax.clear()
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")
    ax.add_patch(
        rounded_box(
            0.25, 0.25, WIDTH - 0.5, 3.2, 0.14, linewidth=0, facecolor=theme["card"]
        )
    )
    ax.text(
        0.5,
        4.14,
        title,
        fontsize=19,
        fontweight="bold",
        color=theme["ink"],
        va="center",
    )
    ax.text(0.5, 3.74, subtitle, fontsize=11.5, color=theme["muted"], va="center")
    for dot_index in range(len(scenes)):
        ax.add_patch(
            Circle(
                (WIDTH - 0.95 + 0.22 * dot_index, 4.14),
                0.055,
                color=theme["bar"] if dot_index == scene_index else theme["faint"],
            )
        )

    for item_index, item_id in enumerate(item_ids):
        x_center = CELL_X + CELL_STEP * item_index + CELL_W / 2
        ax.text(
            x_center,
            3.16,
            item_id,
            fontsize=9.5,
            color=theme["muted"],
            ha="center",
            va="center",
        )
        if show_difficulty:
            ax.text(
                x_center,
                0.52,
                f"{DIFFICULTY_NAMES[item_index]}  {difficulties[item_index]:+.1f}",
                fontsize=9.5,
                color=theme["ink"],
                ha="center",
                va="center",
                fontweight="bold",
            )
    ax.text(
        BAR_X,
        3.16,
        "IRT ability" if show_ability else "average score",
        fontsize=9.5,
        color=theme["ink"] if show_ability else theme["muted"],
        ha="left",
        va="center",
        fontweight="bold",
    )

    for subject_index, subject_id in enumerate(subject_ids):
        y_center = ROW_TOP - ROW_STEP * rows[subject_index]
        is_winner = subject_index == winner
        accent = theme["winner"] if is_winner else theme["ink"]
        ax.text(
            0.5,
            y_center,
            subject_id,
            fontsize=11.5,
            va="center",
            fontweight="bold",
            color=accent,
        )
        for item_index in range(len(item_ids)):
            response = response_matrix[subject_index, item_index]
            x_left = CELL_X + CELL_STEP * item_index
            if np.isnan(response):
                ax.add_patch(
                    rounded_box(
                        x_left,
                        y_center - CELL_H / 2,
                        CELL_W,
                        CELL_H,
                        0.1,
                        linewidth=1.2,
                        linestyle=(0, (3, 3)),
                        edgecolor=theme["faint"],
                        facecolor=theme["card"],
                    )
                )
                ax.text(
                    x_left + CELL_W / 2,
                    y_center,
                    "not run",
                    fontsize=9.5,
                    color=theme["muted"],
                    ha="center",
                    va="center",
                )
                continue
            passed = response == 1.0
            ax.add_patch(
                rounded_box(
                    x_left,
                    y_center - CELL_H / 2,
                    CELL_W,
                    CELL_H,
                    0.1,
                    linewidth=0,
                    facecolor=PASS_FILL if passed else FAIL_FILL,
                )
            )
            ax.text(
                x_left + CELL_W / 2,
                y_center,
                "✓ pass" if passed else "✗ fail",
                fontsize=10.5,
                color=PASS_TEXT if passed else FAIL_TEXT,
                ha="center",
                va="center",
                fontweight="bold",
            )
        ax.add_patch(
            rounded_box(
                BAR_X,
                y_center - BAR_H / 2,
                BAR_W,
                BAR_H,
                0.15,
                linewidth=0,
                facecolor=theme["track"],
            )
        )
        ax.add_patch(
            rounded_box(
                BAR_X,
                y_center - BAR_H / 2,
                max(BAR_W * lengths[subject_index], 0.3),
                BAR_H,
                0.15,
                linewidth=0,
                facecolor=theme["winner"] if is_winner else theme["bar"],
            )
        )
        ax.text(
            BAR_X + BAR_W + 0.12,
            y_center,
            f"{abilities[subject_index]:+.2f}"
            if show_ability
            else f"{average_scores[subject_index]:.0%}",
            fontsize=11.5,
            va="center",
            fontweight="bold",
            color=accent,
        )


for theme_name, theme in THEMES.items():
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=140, facecolor=theme["background"])
    ax = fig.add_axes((0, 0, 1, 1))
    FuncAnimation(fig, draw, frames=frames, fargs=(ax, theme)).save(
        f"assets/toy_leaderboard_{theme_name}.gif", writer=PillowWriter(fps=FPS)
    )
