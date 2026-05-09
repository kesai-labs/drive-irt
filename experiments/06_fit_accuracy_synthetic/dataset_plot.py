"""Visualize the zero-one-inflated synthetic dataset used by exp06.

Loads the same dataset config the six fits saw (read from any job's
.hydra/config.yaml under outputs/experiments/06_fit_accuracy_synthetic/),
then renders a 1x2 panel showing:

  - Response matrix heatmap, rows sorted by subject mean and columns
    by item mean so the strong / weak structure is visible at a glance.
  - Marginal histogram of every cell in the response matrix; the zero-
    and one-inflation spikes show up as bars at the extremes.

Output: experiments/06_fit_accuracy_synthetic/dataset.png.
"""

from __future__ import annotations

from pathlib import Path

import jaxtyping as jt
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from beartype import beartype
from hydra.utils import instantiate
from omegaconf import OmegaConf
from alpasim_metric.common import colors
from alpasim_metric.common.help import setup_plot_style

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXP_OUT = PROJECT_ROOT / "outputs/experiments/06_fit_accuracy_synthetic"
OUT_DIR = Path(__file__).resolve().parent


@beartype
def _load_response_matrix() -> jt.Float[npt.NDArray, "S N"]:
    """Instantiate the dataset from any fit's Hydra config snapshot.

    Reading from a job dir (rather than the package config) keeps this
    visualization in lockstep with the data the algorithms actually saw,
    even if the package default later changes.
    """
    any_job = next(
        d for d in EXP_OUT.iterdir()
        if d.is_dir() and (d / ".hydra" / "config.yaml").exists()
    )
    cfg = OmegaConf.load(any_job / ".hydra" / "config.yaml")
    ds = instantiate(cfg.datasets)
    ds.load()
    return np.asarray(ds.response_matrix, dtype=np.float64)


@jt.jaxtyped(typechecker=beartype)
def _plot_heatmap(
    ax: plt.Axes,
    rm: jt.Float[npt.NDArray, "S N"],
) -> None:
    """Heatmap of the response matrix sorted by row mean and column mean."""
    row_order = np.argsort(-rm.mean(axis=1))
    col_order = np.argsort(-rm.mean(axis=0))
    sorted_rm = rm[np.ix_(row_order, col_order)]
    im = ax.imshow(
        sorted_rm,
        aspect="auto",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax.set_title("Response Matrix (Sorted)", loc="center")
    ax.set_xlabel("Item  (Sorted by Mean)")
    ax.set_ylabel("Subject  (Sorted by Mean)")
    ax.set_axisbelow(True)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("X")


@jt.jaxtyped(typechecker=beartype)
def _plot_marginal(
    ax: plt.Axes,
    rm: jt.Float[npt.NDArray, "S N"],
) -> None:
    """Histogram of every cell in the response matrix.

    Bin edges include 0 and 1 so the zero- and one-inflation spikes
    show up as tall bars at the extremes.
    """
    flat = rm.ravel()
    ax.hist(
        flat,
        bins=40,
        range=(0.0, 1.0),
        color=colors.SUBJECT_COLOR,
        edgecolor="black",
        linewidth=0.9,
        alpha=1.0,
    )
    ax.set_title("Marginal Distribution of Cells", loc="center")
    ax.set_xlabel("X")
    ax.set_ylabel("Count")
    ax.set_xlim(-0.02, 1.02)
    ax.set_axisbelow(True)
    stats_text = (
        f"mean    {flat.mean():.3f}\n"
        f"median  {np.median(flat):.3f}\n"
        f"min     {flat.min():.3f}\n"
        f"max     {flat.max():.3f}\n"
        f"n cells {flat.size}"
    )
    ax.text(
        0.5,
        0.95,
        stats_text,
        transform=ax.transAxes,
        ha="center",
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


@beartype
def main() -> None:
    setup_plot_style()
    rm = _load_response_matrix()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))
    _plot_heatmap(axes[0], rm)
    _plot_marginal(axes[1], rm)
    fig.suptitle(
        "Zero-One-Inflated Synthetic Dataset",
        fontsize=13,
        fontweight="medium",
        y=1.02,
    )
    fig.tight_layout()
    out = OUT_DIR / "dataset.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
