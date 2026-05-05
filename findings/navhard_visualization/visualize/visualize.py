import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # NavHard Response Matrix Visualization

    **Question:** how is NavHard's empirical response distribution structured?
    Specifically, are the zero and one masses spread uniformly across routes
    and planners, or do they concentrate on a few of each?

    Loads the NavHard leaderboard, then walks through summary statistics,
    the full-matrix heatmap, per-item / per-subject boundary rates, and
    boundary-only heatmaps that show where the spike mass actually lives.

    No sweep needed; just run this notebook.
    """)
    return


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    import alpasim_metric
    from alpasim_metric.common.help import setup_plot_style

    setup_plot_style()
    DATASET_CFG_DIR = Path(alpasim_metric.__file__).parent / "configs" / "datasets"
    return DATASET_CFG_DIR, OmegaConf, instantiate, np, pd, plt


@app.cell
def _(DATASET_CFG_DIR, OmegaConf, instantiate, np):
    nav = instantiate(OmegaConf.load(DATASET_CFG_DIR / "navhard_leaderboard.yaml"))
    nav.load()
    X = nav.response_matrix.astype(np.float64)
    print(f"NavHard: shape={X.shape}, mean={X.mean():.3f}, std={X.std():.3f}")
    return (X,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Summary Statistics

    `zero_rate` and `one_rate` are the fraction of cells at exactly 0
    and 1; `interior_rate` is everything else. The per-item and
    per-subject standard deviations of these rates flag whether the
    boundary mass is uniform or concentrated.
    """)
    return


@app.cell
def _(X, pd):
    is_zero = X == 0.0
    is_one = X == 1.0
    per_item_zero = is_zero.mean(axis=0)
    per_item_one = is_one.mean(axis=0)
    per_subj_zero = is_zero.mean(axis=1)
    per_subj_one = is_one.mean(axis=1)
    summary = {
        "n_subjects": X.shape[0],
        "n_items": X.shape[1],
        "n_cells": X.size,
        "mean": float(X.mean()),
        "std": float(X.std()),
        "zero_rate_overall": float(is_zero.mean()),
        "one_rate_overall": float(is_one.mean()),
        "interior_rate_overall": float(((X > 0) & (X < 1)).mean()),
        "per_item_zero_std": float(per_item_zero.std()),
        "per_item_one_std": float(per_item_one.std()),
        "per_subject_zero_std": float(per_subj_zero.std()),
        "per_subject_one_std": float(per_subj_one.std()),
        "n_items_with_zero": int((per_item_zero > 0).sum()),
        "n_items_with_one": int((per_item_one > 0).sum()),
        "n_subjects_with_zero": int((per_subj_zero > 0).sum()),
        "n_subjects_with_one": int((per_subj_one > 0).sum()),
    }
    pd.Series(summary)
    return (
        is_one,
        is_zero,
        per_item_one,
        per_item_zero,
        per_subj_one,
        per_subj_zero,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Overall Response Histogram

    Distribution of all cell values. The bars at exactly 0 and 1 are
    the spike mass; the interior shape is what the Beta likelihood
    needs to capture.
    """)
    return


@app.cell
def _(X, plt):
    _fig, _ax = plt.subplots(1, 1, figsize=(9, 5))
    _ax.hist(X.flatten(), bins=50, color="steelblue", edgecolor="white")
    _ax.set_xlim(0, 1)
    _ax.set_xlabel("Response Value X")
    _ax.set_ylabel("Cell Count")
    _ax.set_title("NavHard Response Distribution (All Cells)")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Response Matrix Heatmap (Sorted)

    Rows are subjects sorted by row mean (best planners on top); columns
    are items sorted by column mean (easiest routes on left). Patterns
    of dark cells (zeros) and bright cells (ones) reveal whether the
    boundary mass is row-driven, column-driven, or scattered.
    """)
    return


@app.cell
def _(X, np, plt):
    _row_order = np.argsort(-X.mean(axis=1))
    _col_order = np.argsort(-X.mean(axis=0))
    _Xs = X[_row_order][:, _col_order]
    _fig, _ax = plt.subplots(1, 1, figsize=(11, 6))
    _im = _ax.imshow(_Xs, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    _ax.set_xlabel("Items (Sorted by Column Mean, Easy to Hard)")
    _ax.set_ylabel("Subjects (Sorted by Row Mean, Strong to Weak)")
    _ax.set_title("NavHard Response Matrix (Sorted)")
    _fig.colorbar(_im, ax=_ax, label="Response Value")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Zero-Mass Heatmap

    Binary indicator of cells at exactly 0, on the same sorted axes.
    A horizontal stripe means zeros pile on a few weak planners
    (subject-driven); a vertical stripe means zeros pile on a few hard
    routes (item-driven); a uniform speckle means zeros are scattered.
    """)
    return


@app.cell
def _(X, is_zero, np, plt):
    _row_order = np.argsort(-X.mean(axis=1))
    _col_order = np.argsort(-X.mean(axis=0))
    _Z = is_zero[_row_order][:, _col_order].astype(np.float32)
    _fig, _ax = plt.subplots(1, 1, figsize=(11, 6))
    _ax.imshow(_Z, aspect="auto", cmap="Greys", vmin=0, vmax=1)
    _ax.set_xlabel("Items (Sorted by Column Mean, Easy to Hard)")
    _ax.set_ylabel("Subjects (Sorted by Row Mean, Strong to Weak)")
    _ax.set_title("Cells at Exactly 0 (Black) on Sorted Axes")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## One-Mass Heatmap

    Same view, for cells at exactly 1. If ones cluster on the
    upper-left (strong planners on easy routes), the spike has the
    structure you'd expect from competence. If they cluster
    differently, route topology drives the upper boundary.
    """)
    return


@app.cell
def _(X, is_one, np, plt):
    _row_order = np.argsort(-X.mean(axis=1))
    _col_order = np.argsort(-X.mean(axis=0))
    _O = is_one[_row_order][:, _col_order].astype(np.float32)
    _fig, _ax = plt.subplots(1, 1, figsize=(11, 6))
    _ax.imshow(_O, aspect="auto", cmap="Greys", vmin=0, vmax=1)
    _ax.set_xlabel("Items (Sorted by Column Mean, Easy to Hard)")
    _ax.set_ylabel("Subjects (Sorted by Row Mean, Strong to Weak)")
    _ax.set_title("Cells at Exactly 1 (Black) on Sorted Axes")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Per-Item Boundary Rates

    Histogram of per-item zero rate and per-item one rate. If the
    histogram has most mass near 0 with a long right tail, a few
    routes carry the entire spike. If it's a tight bell, the rate is
    uniform across routes.
    """)
    return


@app.cell
def _(per_item_one, per_item_zero, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4.5))
    _axes[0].hist(per_item_zero, bins=30, color="C0", edgecolor="white")
    _axes[0].set_xlabel("Per-Item Zero Rate")
    _axes[0].set_ylabel("Item Count")
    _axes[0].set_title(
        f"Per-Item Zero Rate (Mean={per_item_zero.mean():.3f}, Std={per_item_zero.std():.3f})"
    )
    _axes[1].hist(per_item_one, bins=30, color="C1", edgecolor="white")
    _axes[1].set_xlabel("Per-Item One Rate")
    _axes[1].set_ylabel("Item Count")
    _axes[1].set_title(
        f"Per-Item One Rate (Mean={per_item_one.mean():.3f}, Std={per_item_one.std():.3f})"
    )
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell
def _(np, per_item_one, per_item_zero, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4.5))
    _z_sorted = np.sort(per_item_zero)[::-1]
    _o_sorted = np.sort(per_item_one)[::-1]
    _axes[0].plot(_z_sorted, lw=1.5, color="C0")
    _axes[0].fill_between(np.arange(len(_z_sorted)), _z_sorted, alpha=0.3, color="C0")
    _axes[0].set_xlabel("Item Rank (By Zero Rate, Highest First)")
    _axes[0].set_ylabel("Per-Item Zero Rate")
    _axes[0].set_title("Per-Item Zero Rate, Sorted")
    _axes[1].plot(_o_sorted, lw=1.5, color="C1")
    _axes[1].fill_between(np.arange(len(_o_sorted)), _o_sorted, alpha=0.3, color="C1")
    _axes[1].set_xlabel("Item Rank (By One Rate, Highest First)")
    _axes[1].set_ylabel("Per-Item One Rate")
    _axes[1].set_title("Per-Item One Rate, Sorted")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell
def _(per_item_one, per_item_zero, plt):
    _fig, _ax = plt.subplots(1, 1, figsize=(7, 6))
    _ax.scatter(per_item_zero, per_item_one, alpha=0.5, s=20, color="purple")
    _ax.set_xlabel("Per-Item Zero Rate")
    _ax.set_ylabel("Per-Item One Rate")
    _ax.set_title("Per-Item Zero vs One Rate")
    _ax.set_xlim(left=-0.02)
    _ax.set_ylim(bottom=-0.02)
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Per-Subject Boundary Rates

    Same view rotated to subjects. If a subject has a high zero rate,
    that planner crashes more often than the rest of the field; if a
    high one rate, that planner perfects more routes than the field.
    """)
    return


@app.cell
def _(per_subj_one, per_subj_zero, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4.5))
    _axes[0].hist(per_subj_zero, bins=30, color="C0", edgecolor="white")
    _axes[0].set_xlabel("Per-Subject Zero Rate")
    _axes[0].set_ylabel("Subject Count")
    _axes[0].set_title(
        f"Per-Subject Zero Rate (Mean={per_subj_zero.mean():.3f}, Std={per_subj_zero.std():.3f})"
    )
    _axes[1].hist(per_subj_one, bins=30, color="C1", edgecolor="white")
    _axes[1].set_xlabel("Per-Subject One Rate")
    _axes[1].set_ylabel("Subject Count")
    _axes[1].set_title(
        f"Per-Subject One Rate (Mean={per_subj_one.mean():.3f}, Std={per_subj_one.std():.3f})"
    )
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell
def _(np, per_subj_one, per_subj_zero, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4.5))
    _z_sorted = np.sort(per_subj_zero)[::-1]
    _o_sorted = np.sort(per_subj_one)[::-1]
    _axes[0].plot(_z_sorted, lw=1.5, color="C0")
    _axes[0].fill_between(np.arange(len(_z_sorted)), _z_sorted, alpha=0.3, color="C0")
    _axes[0].set_xlabel("Subject Rank (By Zero Rate, Highest First)")
    _axes[0].set_ylabel("Per-Subject Zero Rate")
    _axes[0].set_title("Per-Subject Zero Rate, Sorted")
    _axes[1].plot(_o_sorted, lw=1.5, color="C1")
    _axes[1].fill_between(np.arange(len(_o_sorted)), _o_sorted, alpha=0.3, color="C1")
    _axes[1].set_xlabel("Subject Rank (By One Rate, Highest First)")
    _axes[1].set_ylabel("Per-Subject One Rate")
    _axes[1].set_title("Per-Subject One Rate, Sorted")
    _fig.tight_layout()
    return


@app.cell
def _(per_subj_one, per_subj_zero, plt):
    _fig, _ax = plt.subplots(1, 1, figsize=(7, 6))
    _ax.scatter(per_subj_zero, per_subj_one, alpha=0.5, s=20, color="purple")
    _ax.set_xlabel("Per-Subject Zero Rate")
    _ax.set_ylabel("Per-Subject One Rate")
    _ax.set_title("Per-Subject Zero vs One Rate")
    _ax.set_xlim(left=-0.02)
    _ax.set_ylim(bottom=-0.02)
    _fig.tight_layout()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Concentration Diagnostic

    Lorenz-style cumulative-mass curves: how fast does the cumulative
    share of total zero (or one) cells reach saturation as we add the
    items / subjects in sorted order? A curve that hugs the diagonal
    means uniform spread. A curve that bends hard toward the top-left
    means the boundary mass concentrates on a small fraction of items
    or subjects.
    """)
    return


@app.cell
def _(np, per_item_one, per_item_zero, per_subj_one, per_subj_zero, plt):
    def _lorenz(rates):
        sorted_rates = np.sort(rates)[::-1]
        total = sorted_rates.sum()
        if total == 0:
            return np.linspace(0, 0, len(rates) + 1)
        cum = np.concatenate([[0.0], np.cumsum(sorted_rates) / total])
        return cum

    _fig, _axes = plt.subplots(1, 2, figsize=(12, 5))

    for axis_label, axis in (("zero", _axes[0]), ("one", _axes[1])):
        item_curve = _lorenz(per_item_zero if axis_label == "zero" else per_item_one)
        subj_curve = _lorenz(per_subj_zero if axis_label == "zero" else per_subj_one)
        _x_item = np.linspace(0, 1, len(item_curve))
        _x_subj = np.linspace(0, 1, len(subj_curve))
        axis.plot(_x_item, item_curve, lw=2, label="Items", color="C0")
        axis.plot(_x_subj, subj_curve, lw=2, label="Subjects", color="C2")
        axis.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Uniform")
        axis.set_xlabel(
            f"Cumulative Fraction of {'Items' if axis_label else 'Subjects'} (Sorted)"
        )
        axis.set_ylabel(f"Cumulative Share of Total {axis_label.capitalize()}-Cells")
        axis.set_title(f"Concentration of {axis_label.capitalize()}-Cells")
        axis.legend(loc="lower right")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1.02)
    _fig.tight_layout()
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
