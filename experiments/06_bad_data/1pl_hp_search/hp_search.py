import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1PL Hyperparameter Search on 15% Zero-Inflated Synthetic Data

    **Goal:** Find the lowest-loss `1pl_irt` config (epochs, lr,
    lr_decay, priors, threshold) on the synthetic dataset with 15%
    catastrophic-failure noise.

    `loss` is the negative Bernoulli log-likelihood at the fitted
    `(theta, b)` posterior means after the response matrix is binarized
    at `threshold`. Lower is better, but losses are only comparable
    *within* a fixed threshold (a different threshold defines a
    different binary target).

    ## Step 1. Run the sweep

    Run [hp_sweep.sh](hp_sweep.sh).

    ## Step 2. Pick the best config
    """)
    return


@app.cell
def _():
    from pathlib import Path

    import pandas as pd
    import yaml

    from alpasim_metric.common.help import setup_plot_style

    setup_plot_style()
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    return PROJECT_ROOT, pd, yaml


@app.cell
def _(PROJECT_ROOT, pd, yaml):
    HP_MULTIRUN_DIR = (
        PROJECT_ROOT / "outputs/experiments/06_bad_data/1pl_hp_search/hp_sweep"
    )

    records = []
    for _d in sorted(
        [
            _d
            for _d in HP_MULTIRUN_DIR.iterdir()
            if _d.is_dir() and (_d / "loss.txt").exists()
        ],
        key=lambda p: int(p.name),
    ):
        _cfg = yaml.safe_load((_d / ".hydra" / "config.yaml").read_text())[
            "ranking_algorithms"
        ]
        records.append(
            {
                "job": int(_d.name),
                "epochs": _cfg["epochs"],
                "lr": _cfg["lr"],
                "lr_decay": _cfg["lr_decay"],
                "priors": _cfg["priors"],
                "threshold": _cfg["threshold"],
                "loss": float((_d / "loss.txt").read_text().strip()),
            }
        )

    hp_df = pd.DataFrame(records).sort_values("loss").reset_index(drop=True)
    print(f"scanned {len(hp_df)} configs from {HP_MULTIRUN_DIR}")
    print()
    print("best config overall:", hp_df.iloc[0].to_dict())
    return (hp_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Top 30 Configs (Overall)

    Mixes thresholds; remember loss is only comparable within a
    threshold.
    """)
    return


@app.cell
def _(hp_df):
    hp_df.head(30)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Best Config Per Threshold

    The fair within-threshold comparison: which (epochs, lr, lr_decay,
    priors) wins for each binarization threshold separately.
    """)
    return


@app.cell
def _(hp_df):
    best_by_threshold = (
        hp_df.sort_values("loss")
        .groupby("threshold", as_index=False)
        .first()
    )
    best_by_threshold
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
