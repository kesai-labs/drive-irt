import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # NavHard Log-Response Histogram

    Histogram of `np.log(X)` over NavHard's response matrix. Zero
    cells (catastrophic failures) are dropped before the log since
    `log(0) = -inf`; the dropped fraction is reported in the stats
    box. Use this view to see the shape of the interior mass on a
    log scale.
    """)
    return


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    import alpasim_metric
    from alpasim_metric.common import colors
    from alpasim_metric.common.help import setup_plot_style

    setup_plot_style()
    DATASET_CFG_DIR = (
        Path(alpasim_metric.__file__).parent / "configs" / "datasets"
    )
    return DATASET_CFG_DIR, OmegaConf, colors, instantiate, np, plt


@app.cell
def _(DATASET_CFG_DIR, OmegaConf, instantiate, np):
    nav = instantiate(OmegaConf.load(DATASET_CFG_DIR / "navhard_leaderboard.yaml"))
    nav.load()
    X_nav = nav.response_matrix.astype(np.float64)
    return (X_nav,)


@app.cell
def _(X_nav, colors, np, plt):
    _flat = X_nav.flatten()
    _log_values = np.exp(_flat)

    _fig, _ax = plt.subplots(1, 1, figsize=(8, 4.5))
    _ax.hist(
        _log_values,
        bins=40,
        color=colors.SUBJECT_COLOR,
        edgecolor="black",
        linewidth=0.9,
    )
    _ax.set_xlabel("Log Response Value, log(X)")
    _ax.set_ylabel("Cell Count")
    _ax.set_title("NavHard Log-Response Distribution")
    _ax.set_axisbelow(True)

    _stats_text = (
        f"mean   {_log_values.mean():.3f}\n"
        f"std    {_log_values.std():.3f}\n"
        f"min    {_log_values.min():.3f}\n"
        f"max    {_log_values.max():.3f}\n"
        f"zeros  {(_flat == 0).mean():.3f}\n"
        f"n      {_log_values.size}"
    )
    _ax.text(
        0.015, 0.95, _stats_text,
        transform=_ax.transAxes, ha="left", va="top",
        family="monospace", fontsize=9, color="#333333",
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor="white", edgecolor="#dddddd", linewidth=0.6),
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
