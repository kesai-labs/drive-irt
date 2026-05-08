"""Cross-method synthesis for the synthetic seed-stability sweep.

Companion to experiments/05_training_stability_default_yaml/aggregate.py.
Same protocol, but reads from the synthetic sweep that fits each
algorithm on the zero-one-inflated synthetic dataset (Beta-IRT base +
15% zero / 1% one inflation, 30 subjects x 120 items) at YAML defaults.

Reads every fit under outputs/experiments/07_training_stability_synthetic/<method>/sweep
and emits:
  - summary_subjects.csv, summary_items.csv: pairwise cross-seed stability
    (Pearson and Spearman, on values and ranks, min and mean over the
    20*19 off-diagonal seed pairs) per (method, num_particles).
  - knee.csv: cheapest num_particles whose worst-pair Spearman on subject
    ability is within 0.005 of the best cell, per method.
  - synthesis.png: 2x6 grid of stability vs num_particles, abilities top
    row, difficulties bottom row, one column per method.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from alpasim_metric.common.help import setup_plot_style
from alpasim_metric.ranking_algorithms import RankingResult

setup_plot_style()
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = PROJECT_ROOT / "outputs/experiments/07_training_stability_synthetic"
OUT_DIR = Path(__file__).resolve().parent

METHODS: list[tuple[str, str]] = [
    ("1pl", "1PL"),
    ("2pl", "2PL"),
    ("beta", "Beta"),
    ("beta3", "Beta3"),
    ("zoi_beta", "ZOIB"),
    ("zoi_beta3", "ZOIB3"),
]


def _load_method(method: str) -> tuple[list[int], dict[int, pd.DataFrame], dict[int, pd.DataFrame]]:
    sweep_dir = EXP_ROOT / method / "sweep"
    job_dirs = sorted(d for d in sweep_dir.iterdir() if d.is_dir() and (d / "ranking.csv").exists())
    assert job_dirs, f"no jobs in {sweep_dir}"
    r0 = RankingResult.load(job_dirs[0])
    subject_ids = sorted(r0.subject_ids)
    item_ids = list(r0.item_ids)
    ab_cols: dict[int, list[pd.Series]] = defaultdict(list)
    df_cols: dict[int, list[pd.Series]] = defaultdict(list)
    for d in job_dirs:
        cfg = OmegaConf.load(d / ".hydra" / "config.yaml")
        np_ = int(cfg.ranking_algorithms.num_particles)
        seed = int(cfg.ranking_algorithms.seed)
        r = RankingResult.load(d)
        ab_cols[np_].append(pd.Series(r.scores, index=r.subject_ids, name=seed).reindex(subject_ids))
        df_cols[np_].append(pd.Series(r.difficulties, index=r.item_ids, name=seed).reindex(item_ids))
    abilities = {k: pd.concat(v, axis=1).sort_index(axis=1) for k, v in ab_cols.items()}
    difficulties = {k: pd.concat(v, axis=1).sort_index(axis=1) for k, v in df_cols.items()}
    return sorted(abilities.keys()), abilities, difficulties


def _pairwise_stats(df: pd.DataFrame) -> dict[str, float]:
    k = df.shape[1]
    mask = ~np.eye(k, dtype=bool)
    ranks = df.rank(axis=0)
    p_val = df.corr(method="pearson").values[mask]
    s_val = df.corr(method="spearman").values[mask]
    p_rk = ranks.corr(method="pearson").values[mask]
    s_rk = ranks.corr(method="spearman").values[mask]
    return {
        "pearson_value_min": float(p_val.min()),
        "pearson_value_mean": float(p_val.mean()),
        "spearman_value_min": float(s_val.min()),
        "spearman_value_mean": float(s_val.mean()),
        "pearson_rank_min": float(p_rk.min()),
        "pearson_rank_mean": float(p_rk.mean()),
        "spearman_rank_min": float(s_rk.min()),
        "spearman_rank_mean": float(s_rk.mean()),
    }


def main() -> None:
    rows_subj: list[dict] = []
    rows_item: list[dict] = []
    knee_rows: list[dict] = []
    summaries: dict[str, dict[str, pd.DataFrame]] = {}
    nps_by_method: dict[str, list[int]] = {}
    for method, label in METHODS:
        nps, abilities, difficulties = _load_method(method)
        s_ab = pd.DataFrame({k: _pairwise_stats(abilities[k]) for k in nps}).T
        s_df = pd.DataFrame({k: _pairwise_stats(difficulties[k]) for k in nps}).T
        s_ab.index.name = s_df.index.name = "num_particles"
        for np_, row in s_ab.iterrows():
            rows_subj.append({"method": label, "num_particles": int(np_), **row.to_dict()})
        for np_, row in s_df.iterrows():
            rows_item.append({"method": label, "num_particles": int(np_), **row.to_dict()})
        best = float(s_ab["spearman_value_min"].max())
        ok = s_ab[s_ab["spearman_value_min"] >= best - 0.005]
        knee = int(ok.index.min())
        knee_rows.append({
            "method": label,
            "best_min_spearman_subject": best,
            "knee_num_particles": knee,
            "knee_min_spearman_subject": float(s_ab.loc[knee, "spearman_value_min"]),
            "knee_mean_spearman_subject": float(s_ab.loc[knee, "spearman_value_mean"]),
            "knee_min_spearman_item": float(s_df.loc[knee, "spearman_value_min"]),
            "knee_mean_spearman_item": float(s_df.loc[knee, "spearman_value_mean"]),
            "S": int(abilities[knee].shape[0]),
            "N": int(difficulties[knee].shape[0]),
        })
        summaries[method] = {"ab": s_ab, "df": s_df}
        nps_by_method[method] = nps
        print(f"{label}: knee={knee}, best min Spearman (subjects)={best:.4f}")

    pd.DataFrame(rows_subj).to_csv(OUT_DIR / "summary_subjects.csv", index=False)
    pd.DataFrame(rows_item).to_csv(OUT_DIR / "summary_items.csv", index=False)
    pd.DataFrame(knee_rows).to_csv(OUT_DIR / "knee.csv", index=False)

    fig, axes = plt.subplots(2, len(METHODS), figsize=(3.0 * len(METHODS), 6.4), sharex=True)
    for col, (method, label) in enumerate(METHODS):
        nps = nps_by_method[method]
        for row, (key, ylabel) in enumerate([("ab", "Subject Ability"), ("df", "Item Difficulty")]):
            ax = axes[row, col]
            s = summaries[method][key]
            ax.plot(nps, s["spearman_value_mean"], "o-", label="Spearman Mean", color="C0")
            ax.plot(nps, s["spearman_value_min"], "o--", label="Spearman Min", color="C0")
            ax.plot(nps, s["pearson_value_mean"], "s-", label="Pearson Mean", color="C1")
            ax.plot(nps, s["pearson_value_min"], "s--", label="Pearson Min", color="C1")
            ax.set_xscale("log", base=2)
            ax.set_xticks(nps)
            ax.set_xticklabels([str(v) for v in nps])
            ax.set_ylim(top=1.005)
            if row == 0:
                ax.set_title(label)
            if row == 1:
                ax.set_xlabel("Num Particles")
            if col == 0:
                ax.set_ylabel(f"{ylabel}\nPairwise Cross-Seed Correlation")
    axes[0, -1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Seed Stability vs Num Particles, Synthetic")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "synthesis.png", dpi=150, bbox_inches="tight")
    print(f"Saved {OUT_DIR / 'synthesis.png'}")


if __name__ == "__main__":
    main()
