import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1PL Hyperparameter Search

    **Goal:** Find the lowest-loss `1pl_irt` config (epochs, lr, lr_decay, priors) on the NavHard leaderboard. The chosen config feeds the seed-stability analysis in [seed_stability.py](../seed_stability/seed_stability.py).

    ## Step 1. Run the sweep

    Run [hp_sweep.sh](hp_sweep.sh).

    ## Step 2. Pick the best config

    Scan `HP_MULTIRUN_DIR` for the lowest-loss row, then update [1pl_irt.yaml](../../../alpasim_metric/configs/ranking_algorithms/1pl_irt.yaml) before running the seed sweep.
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
        PROJECT_ROOT / "outputs/experiments/01_1pl_prototype/hp_search/hp_sweep"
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
                "loss": float((_d / "loss.txt").read_text().strip()),
            }
        )

    hp_df = pd.DataFrame(records).sort_values("loss").reset_index(drop=True)
    print(f"scanned {len(hp_df)} configs from {HP_MULTIRUN_DIR}")
    print("best config:", hp_df.iloc[0].to_dict())
    return (hp_df,)


@app.cell
def _(hp_df, pd):
    with pd.option_context("display.max_rows", 30):
        hp_df.head(30)
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
