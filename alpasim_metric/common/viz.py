"""BEV visualization helpers for notebook exploration."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from beartype import beartype

BEV_DIR = Path("report/outputs/gt_visualizations_bev")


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


@beartype
def show_worst_partners(
    token: str, q3_mat: pd.DataFrame, bev_dir: Path = BEV_DIR, n: int = 10
) -> None:
    """Show a token once at the top, then its n worst (highest Q3) partners below."""
    partners = q3_mat[token].drop(token).nlargest(n)
    n_actual = len(partners)
    fig, axes = plt.subplots(n_actual + 1, 1, figsize=(5, 4 * (n_actual + 1)))
    _bev(axes[0], token, bev_dir)
    for row, (partner, _) in enumerate(partners.items(), start=1):
        _bev(axes[row], partner, bev_dir)
    fig.tight_layout()
    plt.show()
