import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Fit Accuracy Diagnostics: How Well Does Each Algorithm Fit Synthetic?

    **Question.** For a single seed at YAML defaults, how close is each
    fitted model's expected response $\hat p_{s,n}$ to the observed
    $X_{s,n}$ on the zero-one-inflated synthetic dataset, how well does
    each method recover the ground-truth latents $\theta^\star$ /
    $\beta^\star$, and where does each family disagree confidently with
    the data?

    Companion to
    [04_fit_accuracy_navhard](../04_fit_accuracy_navhard/notebook.py):
    same six methods, same diagnostics, plus the ground-truth recovery
    row that NavHard cannot supply.

    Diagnostics from
    [docs/preliminary/07_goodness_of_fit.md](../../docs/preliminary/07_goodness_of_fit.md):

    - **Synthetic data recovery (new):** scatter of $\hat\theta$ vs
      $\theta^\star$ and $\hat\beta$ vs $\beta^\star$, Pearson and
      Spearman per method.
    - **Mean fit:** scatter of $\hat p$ vs $X$, residual hexbin
      ($X - \hat p$ vs $\hat p$), reliability curve.
    - **Confident-violation count $g_{s,n}$:** binary 1PL / 2PL.
      Disjoint-CI gate at 95% per-factor CIs.
    - **Classification metrics:** binary 1PL / 2PL, against the
      thresholded outcome matrix.
    - **Continuous violation magnitude $\tilde g_{s,n}$:** Beta, Beta3,
      ZOIB, ZOIB3.

    The four families fit on different latent scales (1PL / 2PL / Beta
    on the real line, Beta3 / ZOIB3 on $(0, 1)$, ZOIB inner Beta on the
    real line) so Pearson on raw fitted vs raw GT values is not directly
    comparable across columns. Spearman is the cross-method headline.

    ## Step 1. Run the fits

    Run [script.sh](script.sh).

    ## Step 2. Inspect

    The cells below load the six fits, compute predictions and
    diagnostics, and offer per-subject / per-item drilldowns.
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
    from scipy.special import expit, logit

    from alpasim_metric.common import colors
    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import (
        Beta3Irt,
        BetaIrt,
        OnePLIrt,
        TwoPLIrt,
        ZoiBeta3Irt,
        ZoiBetaIrt,
    )

    setup_plot_style()
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    return (
        Beta3Irt,
        BetaIrt,
        OmegaConf,
        OnePLIrt,
        PROJECT_ROOT,
        TwoPLIrt,
        ZoiBeta3Irt,
        ZoiBetaIrt,
        colors,
        expit,
        instantiate,
        logit,
        np,
        pd,
        plt,
    )


@app.cell
def _(Beta3Irt, BetaIrt, OnePLIrt, TwoPLIrt, ZoiBeta3Irt, ZoiBetaIrt):
    METHODS = (
        ("1pl", "1PL", OnePLIrt.RESULT_CLS, "binary"),
        ("2pl", "2PL", TwoPLIrt.RESULT_CLS, "binary"),
        ("beta", "Beta", BetaIrt.RESULT_CLS, "continuous"),
        ("beta3", "Beta3", Beta3Irt.RESULT_CLS, "continuous"),
        ("zoi_beta", "ZOIB", ZoiBetaIrt.RESULT_CLS, "continuous"),
        ("zoi_beta3", "ZOIB3", ZoiBeta3Irt.RESULT_CLS, "continuous"),
    )
    Z95 = 1.959963984540054
    EPS = 1e-6
    return EPS, METHODS, Z95


@app.cell
def _(METHODS, OmegaConf, PROJECT_ROOT, instantiate, np):
    EXP_OUT = PROJECT_ROOT / "outputs/experiments/06_fit_accuracy_synthetic"

    fits: dict[str, dict] = {}
    for _key, _label, _cls, _family in METHODS:
        _job = EXP_OUT / _key
        assert (_job / "ranking.csv").exists(), (
            f"missing fit at {_job}; run script.sh first"
        )
        _r = _cls.load(_job)
        _cfg = OmegaConf.load(_job / ".hydra" / "config.yaml")
        _ds = instantiate(_cfg.datasets)
        _ds.load()
        _gt = _ds.metas_dict["ground_truth"]
        _sub_idx = {sid: i for i, sid in enumerate(_r.subject_ids)}
        _theta = np.asarray(
            [_r.scores[_sub_idx[sid]] for sid in _ds.subject_ids],
            dtype=np.float64,
        )
        _theta_std = np.asarray(
            [_r.score_uncertainty[_sub_idx[sid]] for sid in _ds.subject_ids],
            dtype=np.float64,
        )
        fits[_key] = {
            "label": _label,
            "family": _family,
            "subject_ids": list(_ds.subject_ids),
            "item_ids": list(_ds.item_ids),
            "X": np.asarray(_ds.response_matrix, dtype=np.float64),
            "theta": _theta,
            "theta_std": _theta_std,
            "b": _r.difficulties.astype(np.float64),
            "b_std": _r.difficulty_uncertainty.astype(np.float64),
            "a": (
                _r.discriminations.astype(np.float64)
                if _r.discriminations is not None
                else None
            ),
            "threshold": (
                float(_cfg.ranking_algorithms.threshold)
                if "threshold" in _cfg.ranking_algorithms
                else None
            ),
            "pi0": (
                getattr(_r, "pi0_loc", None).astype(np.float64)
                if getattr(_r, "pi0_loc", None) is not None
                else None
            ),
            "pi1": (
                getattr(_r, "pi1_loc", None).astype(np.float64)
                if getattr(_r, "pi1_loc", None) is not None
                else None
            ),
            "theta_true": np.asarray(_gt["theta"], dtype=np.float64),
            "b_true": np.asarray(_gt["beta"], dtype=np.float64),
        }
        print(
            f"loaded {_label}: S={fits[_key]['X'].shape[0]}, "
            f"N={fits[_key]['X'].shape[1]}, "
            f"threshold={fits[_key]['threshold']}"
        )
    return (fits,)


@app.cell
def _(EPS, expit, logit, np):
    def _predicted(method: str, fit: dict):
        if method in ("1pl", "2pl", "beta"):
            a = fit["a"] if fit["a"] is not None else np.ones_like(fit["b"])
            return expit(a[None, :] * (fit["theta"][:, None] - fit["b"][None, :]))
        if method == "beta3":
            a = fit["a"]
            tl = logit(np.clip(fit["theta"], EPS, 1 - EPS))
            bl = logit(np.clip(fit["b"], EPS, 1 - EPS))
            return expit(a[None, :] * (tl[:, None] - bl[None, :]))
        if method == "zoi_beta":
            mu = expit(fit["theta"][:, None] - fit["b"][None, :])
            return (1.0 - fit["pi0"][None, :]) * (
                fit["pi1"][None, :] + (1.0 - fit["pi1"][None, :]) * mu
            )
        if method == "zoi_beta3":
            a = fit["a"]
            tl = logit(np.clip(fit["theta"], EPS, 1 - EPS))
            bl = logit(np.clip(fit["b"], EPS, 1 - EPS))
            mu = expit(a[None, :] * (tl[:, None] - bl[None, :]))
            return (1.0 - fit["pi0"][None, :]) * (
                fit["pi1"][None, :] + (1.0 - fit["pi1"][None, :]) * mu
            )
        raise ValueError(f"unknown method {method!r}")

    return


@app.cell
def _(METHODS, Z95, fits: dict[str, dict], np):
    def _gates(fit: dict):
        theta_lo = fit["theta"] - Z95 * fit["theta_std"]
        theta_hi = fit["theta"] + Z95 * fit["theta_std"]
        b_lo = fit["b"] - Z95 * fit["b_std"]
        b_hi = fit["b"] + Z95 * fit["b_std"]
        if fit["family"] == "continuous" and fit["threshold"] is None and (
            np.all((fit["theta"] >= 0.0) & (fit["theta"] <= 1.0))
        ):
            theta_lo = np.clip(theta_lo, 0.0, 1.0)
            theta_hi = np.clip(theta_hi, 0.0, 1.0)
            b_lo = np.clip(b_lo, 0.0, 1.0)
            b_hi = np.clip(b_hi, 0.0, 1.0)
        above = theta_lo[:, None] > b_hi[None, :]
        below = theta_hi[:, None] < b_lo[None, :]
        return above, below

    p_hats: dict[str, np.ndarray] = {}
    g_values: dict[str, np.ndarray] = {}
    disjoint: dict[str, np.ndarray] = {}
    for _key, _label, _cls, _family in METHODS:
        _fit = fits[_key]
        _p = _predicted(_key, _fit)
        _above, _below = _gates(_fit)
        if _family == "binary":
            _x_bin = (_fit["X"] >= _fit["threshold"]).astype(np.float64)
            _g = _below.astype(np.float64) * _x_bin + _above.astype(np.float64) * (
                1.0 - _x_bin
            )
        else:
            _over = np.maximum(_fit["X"] - _p, 0.0)
            _under = np.maximum(_p - _fit["X"], 0.0)
            _g = _below.astype(np.float64) * _over + _above.astype(np.float64) * _under
        p_hats[_key] = _p
        g_values[_key] = _g
        disjoint[_key] = _above | _below
    return disjoint, g_values, p_hats


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Headline

    Per-method headline numbers. `theta_spearman_gt` and `b_spearman_gt`
    summarise ground-truth recovery on rank-order; `theta_pearson_gt`
    and `b_pearson_gt` are reported alongside but only the within-family
    differences are meaningful (different families fit on different
    latent scales). `disjoint_frac` is the fraction of cells with
    disjoint 95% CIs on $\theta$ and $\beta$. `g` is the global
    confident-violation count for binary methods; `g_tilde` is its
    continuous analog.
    """)
    return


@app.cell
def _(
    METHODS,
    disjoint: "dict[str, np.ndarray]",
    fits: dict[str, dict],
    g_values: "dict[str, np.ndarray]",
    pd,
):
    rows = []
    for _key, _label, _cls, _family in METHODS:
        _fit = fits[_key]
        _x = _fit["X"]
        _g = g_values[_key]
        _disj = disjoint[_key]
        _theta_rho = float(
            pd.Series(_fit["theta"]).corr(
                pd.Series(_fit["theta_true"]), method="spearman"
            )
        )
        _theta_r = float(
            pd.Series(_fit["theta"]).corr(
                pd.Series(_fit["theta_true"]), method="pearson"
            )
        )
        _b_rho = float(
            pd.Series(_fit["b"]).corr(
                pd.Series(_fit["b_true"]), method="spearman"
            )
        )
        _b_r = float(
            pd.Series(_fit["b"]).corr(
                pd.Series(_fit["b_true"]), method="pearson"
            )
        )
        rows.append({
            "method": _label,
            "family": _family,
            "S": _x.shape[0],
            "N": _x.shape[1],
            "theta_spearman_gt": _theta_rho,
            "theta_pearson_gt": _theta_r,
            "b_spearman_gt": _b_rho,
            "b_pearson_gt": _b_r,
            "disjoint_frac": float(_disj.mean()),
            "g_global" if _family == "binary" else "g_tilde_global": float(_g.mean()),
            "g_total" if _family == "binary" else "g_tilde_total": float(_g.sum()),
        })
    pd.DataFrame(rows)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Ground-Truth Recovery

    Per method, scatter of fitted vs true $\theta$ (subjects, blue
    circles) and fitted vs true $b$ (items, red triangles) on shared
    axes. The dashed line is the identity. Different families fit on
    different latent scales so the dashed line is only literal for
    methods whose latent scale matches the synthetic generator's
    $(-1, 1)$. Spearman ($\rho$) is the cross-family comparable
    summary.
    """)
    return


@app.cell
def _(METHODS, colors, fits: dict[str, dict], pd, plt):
    _fig, _axes = plt.subplots(
        1, len(METHODS), figsize=(2.7 * len(METHODS), 3.2), squeeze=False
    )
    for _col, (_key, _label, _cls, _family) in enumerate(METHODS):
        _fit = fits[_key]
        _ax = _axes[0, _col]
        _ax.scatter(
            _fit["theta"],
            _fit["theta_true"],
            s=18,
            color=colors.SUBJECT_COLOR,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.4,
            label="theta",
        )
        _ax.scatter(
            _fit["b"],
            _fit["b_true"],
            s=18,
            color="#A83E3A",
            alpha=0.7,
            edgecolors="black",
            linewidths=0.4,
            marker="^",
            label="b",
        )
        _lo = float(min(_fit["theta"].min(), _fit["b"].min(), _fit["theta_true"].min(), _fit["b_true"].min()))
        _hi = float(max(_fit["theta"].max(), _fit["b"].max(), _fit["theta_true"].max(), _fit["b_true"].max()))
        _pad = 0.05 * (_hi - _lo) if _hi > _lo else 0.05
        _ax.plot([_lo - _pad, _hi + _pad], [_lo - _pad, _hi + _pad], color="#888888", linewidth=0.7, linestyle="--")
        _ax.set_xlim(_lo - _pad, _hi + _pad)
        _ax.set_ylim(_lo - _pad, _hi + _pad)
        _ax.set_axisbelow(True)
        _ax.set_title(_label)
        if _col == 0:
            _ax.set_ylabel("True")
        _ax.set_xlabel("Fitted")
        _theta_rho = pd.Series(_fit["theta"]).corr(pd.Series(_fit["theta_true"]), method="spearman")
        _b_rho = pd.Series(_fit["b"]).corr(pd.Series(_fit["b_true"]), method="spearman")
        _ax.text(
            0.025,
            0.97,
            f"theta_rho {_theta_rho:+.3f}\nb_rho     {_b_rho:+.3f}",
            transform=_ax.transAxes,
            ha="left",
            va="top",
            family="monospace",
            fontsize=8,
            color="#333333",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor="#dddddd",
                linewidth=0.6,
            ),
        )
    _axes[0, -1].legend(fontsize=7, loc="lower right")
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Per-Cell Mean Fit, Residual, Reliability

    Each row of three panels per method: scatter of $\hat p$ vs $X$,
    residual hexbin ($X - \hat p$ vs $\hat p$), and a reliability
    curve binned into ten equal-mass deciles of $\hat p$.
    """)
    return


@app.cell
def _(
    METHODS,
    colors,
    fits: dict[str, dict],
    np,
    p_hats: "dict[str, np.ndarray]",
    plt,
):
    _n_methods = len(METHODS)
    _fig, _axes = plt.subplots(
        3, _n_methods, figsize=(2.6 * _n_methods, 8.0), squeeze=False
    )
    for _col, (_key, _label, _cls, _family) in enumerate(METHODS):
        _fit = fits[_key]
        _x = _fit["X"]
        _p = p_hats[_key]
        _r = _x - _p

        _ax = _axes[0, _col]
        _ax.scatter(
            _p.ravel(), _x.ravel(),
            s=4, alpha=0.18,
            color=colors.SUBJECT_COLOR, edgecolors="none",
        )
        _ax.plot([0, 1], [0, 1], color="#888888", linewidth=0.7, linestyle="--")
        _ax.set_xlim(0, 1)
        _ax.set_ylim(0, 1)
        _ax.set_axisbelow(True)
        _ax.set_title(_label)
        if _col == 0:
            _ax.set_ylabel("Observed X")

        _ax = _axes[1, _col]
        _ax.hexbin(
            _p.ravel(), _r.ravel(),
            gridsize=30, cmap="Blues", mincnt=1,
        )
        _ax.axhline(0.0, color="#888888", linewidth=0.7, linestyle="--")
        _ax.set_xlim(0, 1)
        _ax.set_ylim(-1, 1)
        _ax.set_axisbelow(True)
        if _col == 0:
            _ax.set_ylabel("X - p_hat")

        _ax = _axes[2, _col]
        _edges = np.quantile(_p.ravel(), np.linspace(0, 1, 11))
        _edges[-1] += 1e-9
        _bin = np.digitize(_p.ravel(), _edges[1:-1])
        _pmean = np.array([_p.ravel()[_bin == _b].mean() if (_bin == _b).any() else np.nan for _b in range(10)])
        _xmean = np.array([_x.ravel()[_bin == _b].mean() if (_bin == _b).any() else np.nan for _b in range(10)])
        _ax.plot([0, 1], [0, 1], color="#888888", linewidth=0.7, linestyle="--")
        _ax.plot(
            _pmean, _xmean, "o-",
            color=colors.SUBJECT_COLOR,
            markersize=4, markeredgecolor="black", markeredgewidth=0.4,
            linewidth=1.2,
        )
        _ax.set_xlim(0, 1)
        _ax.set_ylim(0, 1)
        _ax.set_axisbelow(True)
        _ax.set_xlabel("p_hat")
        if _col == 0:
            _ax.set_ylabel("Mean X")

    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Top Misfitting Subjects

    Per method, the 15 subjects with the largest row sum of $g$ (or
    $\tilde g$ for continuous methods).
    """)
    return


@app.cell
def _(
    METHODS,
    fits: dict[str, dict],
    g_values: "dict[str, np.ndarray]",
    np,
    plt,
):
    _fig, _axes = plt.subplots(
        1, len(METHODS), figsize=(2.7 * len(METHODS), 5.5), sharex=False
    )
    for _ax, (_key, _label, _cls, _family) in zip(_axes, METHODS):
        _fit = fits[_key]
        _g = g_values[_key]
        _row = _g.sum(axis=1)
        _idx = np.argsort(-_row)[:15]
        _names = [_fit["subject_ids"][i] for i in _idx]
        _y = np.arange(len(_idx))
        _ax.barh(_y, _row[_idx], color="#1F4E79", edgecolor="black", linewidth=0.6)
        _ax.set_yticks(_y)
        _ax.set_yticklabels(_names, fontsize=7)
        _ax.invert_yaxis()
        _ax.set_xlabel("g (binary)" if _family == "binary" else "g_tilde (continuous)")
        _ax.set_title(_label)
        _ax.set_axisbelow(True)
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Top Misfitting Items

    Per method, the 15 items with the largest column sum of $g$ /
    $\tilde g$.
    """)
    return


@app.cell
def _(
    METHODS,
    fits: dict[str, dict],
    g_values: "dict[str, np.ndarray]",
    np,
    plt,
):
    _fig, _axes = plt.subplots(
        1, len(METHODS), figsize=(2.7 * len(METHODS), 5.5), sharex=False
    )
    for _ax, (_key, _label, _cls, _family) in zip(_axes, METHODS):
        _fit = fits[_key]
        _g = g_values[_key]
        _col = _g.sum(axis=0)
        _idx = np.argsort(-_col)[:15]
        _names = [_fit["item_ids"][i] for i in _idx]
        _y = np.arange(len(_idx))
        _ax.barh(_y, _col[_idx], color="#A83E3A", edgecolor="black", linewidth=0.6)
        _ax.set_yticks(_y)
        _ax.set_yticklabels(_names, fontsize=7)
        _ax.invert_yaxis()
        _ax.set_xlabel("g (binary)" if _family == "binary" else "g_tilde (continuous)")
        _ax.set_title(_label)
        _ax.set_axisbelow(True)
    _fig.tight_layout()
    _fig  # noqa: B018
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
