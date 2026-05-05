import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Distribution Comparison: NavHard vs Synthetic Zero-Inflated

    **Question:** how close is the synthetic NavHard-like dataset
    used in `03_zero_one_inflated` to NavHard's empirical response distribution?

    Loads both response matrices, plots overlaid + side-by-side
    histograms, and reports per-dataset summary statistics (zero rate,
    one rate, mean, std, exact-fraction breakdown).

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
    DATASET_CFG_DIR = (
        Path(alpasim_metric.__file__).parent / "configs" / "datasets"
    )
    return DATASET_CFG_DIR, OmegaConf, instantiate, np, pd, plt


@app.cell
def _(DATASET_CFG_DIR, OmegaConf, instantiate, np):
    # Both datasets are instantiated from their on-disk Hydra configs so
    # the comparison uses exactly the same defaults the rest of the repo
    # uses; no reproduction of constructor args here.
    nav = instantiate(OmegaConf.load(DATASET_CFG_DIR / "navhard_leaderboard.yaml"))
    nav.load()
    X_nav = nav.response_matrix.astype(np.float64)

    syn = instantiate(OmegaConf.load(DATASET_CFG_DIR / "synthetic_zero_one_inflated.yaml"))
    syn.load()
    X_syn = syn.response_matrix.astype(np.float64)

    print(
        f"NavHard:   shape={X_nav.shape}, "
        f"mean={X_nav.mean():.3f}, std={X_nav.std():.3f}"
    )
    print(
        f"Synthetic: shape={X_syn.shape}, "
        f"mean={X_syn.mean():.3f}, std={X_syn.std():.3f}"
    )
    return X_nav, X_syn


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Summary Statistics

    Side-by-side numeric summaries of the two response matrices.
    `zero_rate` and `one_rate` are the fraction of cells at exactly 0
    and 1 respectively; `interior_rate` is everything else.
    """)
    return


@app.cell
def _(X_nav, X_syn, pd):
    def _summary(X, name):
        return {
            "dataset": name,
            "n_cells": X.size,
            "mean": float(X.mean()),
            "std": float(X.std()),
            "zero_rate": float((X == 0).mean()),
            "one_rate": float((X == 1).mean()),
            "interior_rate": float(((X > 0) & (X < 1)).mean()),
        }

    pd.DataFrame([_summary(X_nav, "NavHard"), _summary(X_syn, "Synthetic")]).set_index(
        "dataset"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Histograms (Overlaid)

    Density-normalized so the two datasets are comparable despite
    different cell counts.
    """)
    return


@app.cell
def _(X_nav, X_syn, plt):
    _fig, _ax = plt.subplots(1, 1, figsize=(8, 4.5))
    _bins = 40
    _ax.hist(
        X_nav.flatten(), bins=_bins, alpha=0.55, density=True,
        label=f"NavHard (n={X_nav.size:,})", color="C0", edgecolor="white",
    )
    _ax.hist(
        X_syn.flatten(), bins=_bins, alpha=0.55, density=True,
        label=f"Synthetic (n={X_syn.size:,})", color="C2", edgecolor="white",
    )
    _ax.set_xlim(0, 1)
    _ax.set_xlabel("Response Value X")
    _ax.set_ylabel("Density")
    _ax.set_title("Response Distribution: NavHard Versus Synthetic")
    _ax.legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Histograms (Side by Side)

    Same histograms but separated, so each distribution's shape (and
    its boundary spike) is visible without occlusion.
    """)
    return


@app.cell
def _(X_nav, X_syn, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    _bins = 40
    _axes[0].hist(
        X_nav.flatten(), bins=_bins, color="C0", edgecolor="white",
    )
    _axes[0].set_title(f"NavHard ({X_nav.size:,} Cells)")
    _axes[0].set_xlabel("Response Value X")
    _axes[0].set_ylabel("Cell Count")
    _axes[0].set_xlim(0, 1)

    _axes[1].hist(
        X_syn.flatten(), bins=_bins, color="C2", edgecolor="white",
    )
    _axes[1].set_title(f"Synthetic ({X_syn.size:,} Cells)")
    _axes[1].set_xlabel("Response Value X")
    _axes[1].set_xlim(0, 1)

    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Boundary Mass Breakdown

    Same fractions but bucketed into boundary bins to highlight how
    each dataset distributes its mass at and near the corners.
    """)
    return


@app.cell
def _(X_nav, X_syn, pd):
    _buckets = [
        ("[0]", 0.0, 0.0),
        ("(0, 0.05)", 0.0, 0.05),
        ("[0.05, 0.2)", 0.05, 0.2),
        ("[0.2, 0.5)", 0.2, 0.5),
        ("[0.5, 0.8)", 0.5, 0.8),
        ("[0.8, 0.95)", 0.8, 0.95),
        ("[0.95, 1)", 0.95, 1.0),
        ("[1]", 1.0, 1.0),
    ]

    def _frac(X, lo, hi):
        if lo == hi:
            return float((X == lo).mean())
        return float(((X > lo) & (X < hi)).mean())

    rows = []
    for label, lo, hi in _buckets:
        rows.append(
            {"bucket": label, "NavHard": _frac(X_nav, lo, hi),
             "Synthetic": _frac(X_syn, lo, hi)}
        )
    pd.DataFrame(rows).set_index("bucket")
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
