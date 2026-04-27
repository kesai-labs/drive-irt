"""BEV visualization helpers for notebook exploration."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from beartype import beartype

REPO_ROOT = Path(__file__).resolve().parents[2]
BEV_DIR = REPO_ROOT / "outputs/gt_visualizations_bev"


def _bev(ax: plt.Axes, token: str, bev_dir: Path) -> None:
    img_path = bev_dir / f"{token}.png"
    if img_path.exists():
        ax.imshow(plt.imread(img_path))
    else:
        ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
    ax.axis("off")


@beartype
def show_token(token: str, bev_dir: Path = BEV_DIR) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    _bev(ax, token, bev_dir)
    fig.tight_layout()
    plt.show()
