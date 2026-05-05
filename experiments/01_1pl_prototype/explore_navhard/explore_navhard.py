import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Explore NavHard

    First-look at the NavHard leaderboard dataset before any IRT fitting. Each cell instantiates `NavHardLeaderboard` from [navhard_leaderboard.yaml](../../../alpasim_metric/configs/datasets/navhard_leaderboard.yaml) with one option flipped, so you can see how each constructor knob reshapes the response matrix and the subject set.

    Knobs covered:

    - `deduplicate_submissions`
    - `exclude_no_timestamp`
    - `best_per_team`
    - `n_first_by_time`
    - `threshold` (manual)
    - `automatic_threshold`
    """)
    return


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from hydra.utils import instantiate
    from IPython.display import display
    from omegaconf import OmegaConf

    from alpasim_metric.common import colors
    from alpasim_metric.common.help import setup_plot_style

    setup_plot_style()

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    CFG_PATH = str(
        PROJECT_ROOT / "alpasim_metric/configs/datasets/navhard_leaderboard.yaml"
    )

    def make_dataset(**overrides):
        """Instantiate NavHardLeaderboard from the YAML, with override-by-key.

        Each override is applied via OmegaConf.update on a fresh copy of
        the config, so per-cell changes don't leak between cells.
        """
        cfg = OmegaConf.load(CFG_PATH)
        for k, v in overrides.items():
            OmegaConf.update(cfg, k, v, merge=False)
        ds = instantiate(cfg)
        ds.load()
        return ds

    return colors, make_dataset, np, pd, plt, sns


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Default Config

    Load with the YAML defaults. Inspect the shape, value range, dtype, and a slice of the response matrix.
    """)
    return


@app.cell
def _(make_dataset, pd):
    dataset = make_dataset()
    R = dataset.response_matrix
    subject_ids = dataset.subject_ids
    item_ids = dataset.item_ids
    submissions = dataset.metas_dict["submissions"]

    print(f"response_matrix: shape={R.shape}  dtype={R.dtype}")
    print(f"value range:     [{R.min():.3f}, {R.max():.3f}]")
    print(f"global mean:     {R.mean():.4f}")
    print(f"chosen_threshold: {dataset.metas_dict['chosen_threshold']}")
    print(f"n_subjects:      {len(subject_ids)}")
    print(f"n_items:         {len(item_ids)}")
    print(f"n_submissions:   {len(submissions)}")
    print()
    print("first 3 subject_ids:")
    for sid in subject_ids[:3]:
        print(f"  {sid}")
    print("first 3 item_ids:")
    for iid in item_ids[:3]:
        print(f"  {iid}")
    R_df = pd.DataFrame(R, index=subject_ids, columns=item_ids)
    return R, R_df, submissions


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Subject Table

    One row per submission, sorted by `submitted_at`. Shows team name, timestamp, mean per-route score, fraction of routes with a score, and the eval_dir prefix.
    """)
    return


@app.cell
def _(R, np, pd, submissions):
    subject_df = pd.DataFrame(
        {
            "team_name": [s.team_name for s in submissions],
            "submitted_at": [s.submitted_at for s in submissions],
            "mean_score": R.mean(axis=1),
            "coverage": np.isfinite(R).mean(axis=1),
            "selected": [s.selected for s in submissions],
            "eval_dir_prefix": [s.eval_dir[:24] for s in submissions],
        }
    ).sort_values("submitted_at", na_position="last").reset_index(drop=True)
    subject_df.index = subject_df.index + 1
    subject_df.index.name = "#"
    subject_df  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Submissions Per Team

    How concentrated is the leaderboard? If a few teams submit dozens of times, treating each submission as an independent subject inflates their weight in any latent-variable fit.
    """)
    return


@app.cell
def _(colors, plt, submissions):
    from collections import Counter

    counts = Counter(s.team_name.rsplit("-", 1)[0] for s in submissions)
    counts_sorted = sorted(counts.items(), key=lambda kv: -kv[1])
    teams = [t for t, _ in counts_sorted]
    n_subs = [n for _, n in counts_sorted]

    (_fig, _ax) = plt.subplots(figsize=(8, max(3, 0.28 * len(teams))))
    _ax.barh(
        range(len(teams)),
        n_subs,
        color=colors.SUBJECT_COLOR,
        edgecolor="black",
        linewidth=0.5,
    )
    _ax.set_yticks(range(len(teams)))
    _ax.set_yticklabels(teams)
    _ax.invert_yaxis()
    _ax.set_xlabel("Submissions")
    _ax.set_title("Submissions per Team")
    _ax.set_axisbelow(True)
    _fig.tight_layout()
    plt.show()

    print(f"n teams:                {len(teams)}")
    print(f"n submissions:          {sum(n_subs)}")
    print(f"max per team:           {max(n_subs)}  ({teams[0]})")
    print(f"median per team:        {sorted(n_subs)[len(n_subs) // 2]}")
    print(f"teams with 1 submission {sum(1 for n in n_subs if n == 1)}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Score Distribution

    Per-cell score histogram across the entire matrix. NavHard scores live in [0, 1]; the shape tells us how lopsided the pass/fail split would be at any candidate threshold.
    """)
    return


@app.cell
def _(R, colors, np, plt):
    flat = R.ravel()
    flat = flat[np.isfinite(flat)]

    (_fig, _ax) = plt.subplots(figsize=(7, 4))
    _ax.hist(
        flat,
        bins=40,
        color=colors.SUBJECT_COLOR,
        edgecolor="black",
        linewidth=0.5,
    )
    _ax.set_xlabel("Score")
    _ax.set_ylabel("Count")
    _ax.set_title("Per-Cell Score Distribution (Full Matrix)")
    _ax.set_axisbelow(True)
    _ax.text(
        0.985,
        0.95,
        f"mean   {flat.mean():.3f}\nmedian {np.median(flat):.3f}\nmin    {flat.min():.3f}\nmax    {flat.max():.3f}\nn      {flat.size}",
        transform=_ax.transAxes,
        ha="right",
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
    _fig.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Response Matrix Heatmap

    Rows sorted by mean score (best submission top), columns sorted by route mean (easiest route left). The diagonal-ish shading is the leaderboard's coarse difficulty/skill structure; bands and outliers hint at submissions or routes with anomalous behavior.
    """)
    return


@app.cell
def _(R_df, plt, sns):
    row_order = R_df.mean(axis=1).sort_values(ascending=False).index
    col_order = R_df.mean(axis=0).sort_values(ascending=False).index
    sorted_df = R_df.loc[row_order, col_order]

    (_fig, _ax) = plt.subplots(figsize=(11, max(4, 0.22 * len(row_order))))
    sns.heatmap(
        sorted_df,
        cmap="RdYlGn",
        vmin=0,
        vmax=1,
        cbar_kws={"label": "Score"},
        xticklabels=False,
        yticklabels=False,
        ax=_ax,
    )
    _ax.set_xlabel(f"Routes  (Sorted by Mean Score, n = {sorted_df.shape[1]})")
    _ax.set_ylabel(f"Submissions  (Sorted by Mean Score, n = {sorted_df.shape[0]})")
    _ax.set_title("Response Matrix")
    _fig.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Per-Route Pass Rate

    Fraction of submissions scoring `>= 0.7` on each route, sorted descending. Routes near 0 or 1 carry no information for IRT (everyone fails or everyone passes); the auto-threshold cell below picks the threshold that maximizes mean per-route Bernoulli entropy.
    """)
    return


@app.cell
def _(R, colors, np, plt):
    pass_rate = (R >= 0.7).mean(axis=0)
    order = np.argsort(-pass_rate)

    (_fig, _ax) = plt.subplots(figsize=(10, 4))
    _ax.bar(
        range(len(pass_rate)),
        pass_rate[order],
        color=colors.TASK_COLOR,
        edgecolor="black",
        linewidth=0.3,
    )
    _ax.axhline(0.0, color="#666666", linewidth=0.6)
    _ax.axhline(1.0, color="#666666", linewidth=0.6)
    _ax.set_xlabel(f"Route  (Sorted by Pass Rate, n = {len(pass_rate)})")
    _ax.set_ylabel("Pass Rate at $\\tau = 0.7$")
    _ax.set_title("Per-Route Pass Rate")
    _ax.set_axisbelow(True)
    _ax.text(
        0.985,
        0.95,
        f"all-pass   {(pass_rate == 1).sum()}\nall-fail   {(pass_rate == 0).sum()}\nin (0,1)   {((pass_rate > 0) & (pass_rate < 1)).sum()}",
        transform=_ax.transAxes,
        ha="right",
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
    _fig.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Knob: `deduplicate_submissions`

    Collapse same-team submissions whose per-scene score vectors are byte-identical (same code, re-uploaded). Compare row counts; the diff is pure duplicates.
    """)
    return


@app.cell
def _(make_dataset):
    dedup_on = make_dataset(deduplicate_submissions=True)
    dedup_off = make_dataset(deduplicate_submissions=False)
    print(f"deduplicate_submissions=True   {dedup_on.response_matrix.shape}")
    print(f"deduplicate_submissions=False  {dedup_off.response_matrix.shape}")
    print(
        f"duplicates removed             "
        f"{len(dedup_off.subject_ids) - len(dedup_on.subject_ids)}"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Knob: `exclude_no_timestamp`

    Drop eval dirs that have no matching `submission_info` entry (orphans with `submitted_at = None`). Required for any temporal study.
    """)
    return


@app.cell
def _(make_dataset):
    keep_orphans = make_dataset(exclude_no_timestamp=False)
    drop_orphans = make_dataset(exclude_no_timestamp=True)
    n_orphan = sum(
        1
        for s in keep_orphans.metas_dict["submissions"]
        if s.submitted_at is None
    )
    print(f"exclude_no_timestamp=False  {keep_orphans.response_matrix.shape}")
    print(f"exclude_no_timestamp=True   {drop_orphans.response_matrix.shape}")
    print(f"orphans (no timestamp)      {n_orphan}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Knob: `best_per_team`

    Keep only the highest-mean-score submission per team. Removes the per-team submission-count imbalance shown above.
    """)
    return


@app.cell
def _(make_dataset):
    bp_off = make_dataset(best_per_team=False)
    bp_on = make_dataset(best_per_team=True)
    print(f"best_per_team=False  {bp_off.response_matrix.shape}")
    print(f"best_per_team=True   {bp_on.response_matrix.shape}")
    print()
    print("kept (top 10 by mean score):")
    bp_top = sorted(
        bp_on.metas_dict["submissions"], key=lambda s: -s.scores.mean()
    )[:10]
    for _s in bp_top:
        print(f"  {_s.scores.mean():.3f}  {_s.team_name}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Knob: `n_first_by_time`

    Truncate to the first $k$ submissions in `submitted_at` order. Used by the temporal sweeps to replay how the leaderboard grew.
    """)
    return


@app.cell
def _(make_dataset, pd):
    nfbt_rows = []
    for _k in [10, 20, 30, 40, None]:
        _ds = make_dataset(exclude_no_timestamp=True, n_first_by_time=_k)
        nfbt_rows.append(
            {
                "n_first_by_time": "all" if _k is None else _k,
                "n_subjects": _ds.response_matrix.shape[0],
                "n_items": _ds.response_matrix.shape[1],
                "mean_score": float(_ds.response_matrix.mean()),
            }
        )
    pd.DataFrame(nfbt_rows)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Knob: `threshold` (Manual Binarization)

    Apply a fixed pass/fail threshold. Default for the 1PL prototype is `0.7`. Lower thresholds increase the pass rate; higher thresholds shrink it.
    """)
    return


@app.cell
def _(make_dataset, pd):
    thr_rows = []
    for _tau in [None, 0.3, 0.5, 0.7, 0.9]:
        _ds = make_dataset(threshold=_tau)
        _R = _ds.response_matrix
        thr_rows.append(
            {
                "threshold": "raw" if _tau is None else f"{_tau:.2f}",
                "shape": str(_R.shape),
                "mean_pass": float(_R.mean()),
                "all_pass_items": int((_R == 1).all(axis=0).sum())
                if _tau is not None
                else 0,
                "all_fail_items": int((_R == 0).all(axis=0).sum())
                if _tau is not None
                else 0,
            }
        )
    pd.DataFrame(thr_rows)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Knob: `automatic_threshold`

    Pick the threshold that maximizes the mean per-item Bernoulli entropy. Compare to the hand-picked `0.7` above.
    """)
    return


@app.cell
def _(make_dataset):
    auto_dataset = make_dataset(automatic_threshold=True)
    auto_threshold = auto_dataset.metas_dict["chosen_threshold"]
    R_auto = auto_dataset.response_matrix
    print(f"chosen threshold       {auto_threshold:.4f}")
    print(f"shape                  {R_auto.shape}")
    print(f"global pass rate       {R_auto.mean():.4f}")
    print(f"all-pass items         {(R_auto == 1).all(axis=0).sum()}")
    print(f"all-fail items         {(R_auto == 0).all(axis=0).sum()}")
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
