"""Aggregate fit-accuracy diagnostics across the six IRT-family fits on synthetic.

Companion to experiments/04_fit_accuracy_navhard/aggregate.py. Same
diagnostics on the same six methods, but the dataset under each fit is
the zero-one-inflated synthetic draw (Beta-IRT base + 15% zero / 1% one
inflation, 30 subjects x 120 items, ground-truth theta and beta in
(-1, 1)). Synthetic exposes ground-truth latents, so the doc 07 first
row (synthetic data recovery) is added on top of the NavHard-applicable
diagnostics:

  - Ground-truth recovery: Pearson and Spearman of fitted theta vs
    theta_true and fitted b vs b_true. Spearman is the cross-method
    headline because the four families fit on different latent scales
    (1PL / 2PL / Beta on the real line, Beta3 / ZOIB3 on (0, 1), ZOIB
    inner Beta on the real line) so Pearson is not directly comparable.
  - Per-cell predicted mean p_hat_{s,n} and residual X - p_hat.
  - Confident-violation indicator g_{s,n} (binary 1PL, 2PL).
  - Classification metrics (binary 1PL, 2PL): accuracy, precision,
    recall, F1.
  - Continuous violation magnitude g_tilde_{s,n} (Beta, Beta3, ZOIB,
    ZOIB3).

Writes:
  - summary_global.csv:    per method global headline numbers, including
                           theta / b ground-truth Spearman and Pearson.
  - summary_subjects.csv:  per (method, subject) row sums and metrics.
  - summary_items.csv:     per (method, item) column sums and metrics.
  - synthesis.png:         4 x 6 grid: ground-truth scatter,
                           per-cell scatter, residual hexbin, reliability
                           curve, one column per method.
"""

from __future__ import annotations

from pathlib import Path

import jaxtyping as jt
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from beartype import beartype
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXP_OUT = PROJECT_ROOT / "outputs/experiments/06_fit_accuracy_synthetic"
REPORT_DIR = Path(__file__).resolve().parent

# (key, label, RESULT_CLS, family). family in {"binary", "continuous"}
# selects the diagnostic recipe: binary methods get the disjoint-CI g,
# the binarised classification metrics; continuous methods get
# g_tilde and skip classification.
METHODS: tuple[tuple[str, str, type, str], ...] = (
    ("1pl", "1PL", OnePLIrt.RESULT_CLS, "binary"),
    ("2pl", "2PL", TwoPLIrt.RESULT_CLS, "binary"),
    ("beta", "Beta", BetaIrt.RESULT_CLS, "continuous"),
    ("beta3", "Beta3", Beta3Irt.RESULT_CLS, "continuous"),
    ("zoi_beta", "ZOIB", ZoiBetaIrt.RESULT_CLS, "continuous"),
    ("zoi_beta3", "ZOIB3", ZoiBeta3Irt.RESULT_CLS, "continuous"),
)
# 95% Gaussian quantile half-width on the variational posterior
# (mean-field SVI: every guide factor is Normal or push-forward of
# Normal, so 1.96 sigma matches docs/preliminary/06_parameter_uncertainty_quantification.md).
_Z95 = 1.959963984540054
# Beta3 / ZOIB3 latents live on (0, 1); clip CI bounds to that range
# before the disjoint-CI gate so a 1.96-sigma band that runs negative
# under the delta-method does not leak past 0.
_EPS = 1e-6


@beartype
def _load_fit(method: str, result_cls: type) -> dict:
    """Read fit, dataset, and ground-truth latents into a single dict.

    Aligns the RankingResult (best-first) back to dataset row order so
    theta_s and X_{s,n} share an index, pulls threshold, discriminations,
    pi0 / pi1 fields when available, and reads the synthetic
    ground-truth theta / beta out of metas_dict["ground_truth"].
    """
    job_dir = EXP_OUT / method
    r = result_cls.load(job_dir)
    cfg = OmegaConf.load(job_dir / ".hydra" / "config.yaml")
    ds = instantiate(cfg.datasets)
    ds.load()
    sub_idx = {sid: i for i, sid in enumerate(r.subject_ids)}
    theta = np.asarray(
        [r.scores[sub_idx[sid]] for sid in ds.subject_ids],
        dtype=np.float64,
    )
    theta_std = np.asarray(
        [r.score_uncertainty[sub_idx[sid]] for sid in ds.subject_ids],
        dtype=np.float64,
    )
    gt = ds.metas_dict["ground_truth"]
    out: dict = {
        "subject_ids": list(ds.subject_ids),
        "item_ids": list(ds.item_ids),
        "X": np.asarray(ds.response_matrix, dtype=np.float64),
        "theta": theta,
        "theta_std": theta_std,
        "b": r.difficulties.astype(np.float64),
        "b_std": r.difficulty_uncertainty.astype(np.float64),
        "a": (
            r.discriminations.astype(np.float64)
            if r.discriminations is not None
            else None
        ),
        "threshold": (
            float(cfg.ranking_algorithms.threshold)
            if "threshold" in cfg.ranking_algorithms
            else None
        ),
        "pi0": getattr(r, "pi0_loc", None),
        "pi1": getattr(r, "pi1_loc", None),
        "theta_true": np.asarray(gt["theta"], dtype=np.float64),
        "b_true": np.asarray(gt["beta"], dtype=np.float64),
    }
    if out["pi0"] is not None:
        out["pi0"] = out["pi0"].astype(np.float64)
    if out["pi1"] is not None:
        out["pi1"] = out["pi1"].astype(np.float64)
    return out


@beartype
def _predicted_mean(method: str, fit: dict) -> jt.Float[npt.NDArray, "S N"]:
    """Marginal expected response E[X_{s,n}] under the fitted model.

    For 1PL, 2PL, Beta this is sigmoid((a_n) (theta_s - b_n)) with
    a_n = 1 when no discrimination is fitted. For Beta3 the same
    sigmoid wraps alpha_n (logit(theta_s) - logit(b_n)). For ZOIB
    methods the marginal collapses the two boundary spikes:
        E[X] = (1 - pi0) (pi1 + (1 - pi1) mu_inner)
    where mu_inner is the inner Beta-likelihood mean.
    """
    if method in ("1pl", "2pl", "beta"):
        a = fit["a"] if fit["a"] is not None else np.ones_like(fit["b"])
        return expit(a[None, :] * (fit["theta"][:, None] - fit["b"][None, :]))
    if method == "beta3":
        a = fit["a"]
        theta_logit = logit(np.clip(fit["theta"], _EPS, 1 - _EPS))
        b_logit = logit(np.clip(fit["b"], _EPS, 1 - _EPS))
        return expit(a[None, :] * (theta_logit[:, None] - b_logit[None, :]))
    if method == "zoi_beta":
        mu_inner = expit(fit["theta"][:, None] - fit["b"][None, :])
        pi0 = fit["pi0"][None, :]
        pi1 = fit["pi1"][None, :]
        return (1.0 - pi0) * (pi1 + (1.0 - pi1) * mu_inner)
    if method == "zoi_beta3":
        a = fit["a"]
        theta_logit = logit(np.clip(fit["theta"], _EPS, 1 - _EPS))
        b_logit = logit(np.clip(fit["b"], _EPS, 1 - _EPS))
        mu_inner = expit(a[None, :] * (theta_logit[:, None] - b_logit[None, :]))
        pi0 = fit["pi0"][None, :]
        pi1 = fit["pi1"][None, :]
        return (1.0 - pi0) * (pi1 + (1.0 - pi1) * mu_inner)
    raise ValueError(f"unknown method {method!r}")


@beartype
def _disjoint_ci_gates(
    fit: dict, family: str
) -> tuple[
    jt.Bool[npt.NDArray, "S N"],
    jt.Bool[npt.NDArray, "S N"],
]:
    """Return (theta_lo > b_hi, theta_hi < b_lo) at 95% per-factor CIs.

    The two gates implement the disjoint-CI predicate from doc 07
    g_{s,n}: the (s, n) cell qualifies for a confident violation only
    when the 95% CIs on theta_s and beta_n do not overlap. For Beta3
    and ZOIB3 the latents live in (0, 1), so the per-factor stds are
    delta-method propagations into that scale; CI bounds are clipped to
    [0, 1] before the comparison.
    """
    theta_lo = fit["theta"] - _Z95 * fit["theta_std"]
    theta_hi = fit["theta"] + _Z95 * fit["theta_std"]
    b_lo = fit["b"] - _Z95 * fit["b_std"]
    b_hi = fit["b"] + _Z95 * fit["b_std"]
    if family == "continuous" and fit.get("threshold") is None and (
        np.all((fit["theta"] >= 0.0) & (fit["theta"] <= 1.0))
    ):
        theta_lo = np.clip(theta_lo, 0.0, 1.0)
        theta_hi = np.clip(theta_hi, 0.0, 1.0)
        b_lo = np.clip(b_lo, 0.0, 1.0)
        b_hi = np.clip(b_hi, 0.0, 1.0)
    above = theta_lo[:, None] > b_hi[None, :]  # subject confidently above item
    below = theta_hi[:, None] < b_lo[None, :]  # subject confidently below item
    return above, below


@beartype
def _g_binary(
    fit: dict,
    above: jt.Bool[npt.NDArray, "S N"],
    below: jt.Bool[npt.NDArray, "S N"],
) -> jt.Float[npt.NDArray, "S N"]:
    """Confident violation indicator g for the binary 1PL / 2PL case.

    g = 1[theta_hi < b_lo] * 1[X_bin = 1]
      + 1[theta_lo > b_hi] * 1[X_bin = 0],
    i.e. the model said one thing confidently and the binary outcome
    said the other. X_bin is the dataset binarisation X >= threshold.
    """
    threshold = fit["threshold"]
    assert threshold is not None, "binary g requires a binarisation threshold"
    x_bin = (fit["X"] >= threshold).astype(np.float64)
    g = (below.astype(np.float64) * x_bin) + (above.astype(np.float64) * (1.0 - x_bin))
    return g


@beartype
def _g_tilde_continuous(
    fit: dict,
    p_hat: jt.Float[npt.NDArray, "S N"],
    above: jt.Bool[npt.NDArray, "S N"],
    below: jt.Bool[npt.NDArray, "S N"],
) -> jt.Float[npt.NDArray, "S N"]:
    """Continuous violation magnitude g_tilde from doc 07.

    g_tilde = 1[theta_hi < b_lo] * max(X - p_hat, 0)
            + 1[theta_lo > b_hi] * max(p_hat - X, 0).
    Replaces the binary indicator on X with the signed gap to the
    model's expected response, so a confidently-low subject that
    nonetheless scores well contributes proportionally.
    """
    overshoot = np.maximum(fit["X"] - p_hat, 0.0)
    undershoot = np.maximum(p_hat - fit["X"], 0.0)
    return below.astype(np.float64) * overshoot + above.astype(np.float64) * undershoot


@beartype
def _classification_metrics(
    fit: dict, p_hat: jt.Float[npt.NDArray, "S N"]
) -> dict[str, float]:
    """Accuracy, precision, recall, F1 for 1PL / 2PL.

    Treats X_bin = (X >= threshold) as the ground-truth label and
    1[p_hat > 0.5] as the model's binary prediction. NaN-safe when the
    positive class is empty (vacuous precision / recall return 0).
    """
    threshold = fit["threshold"]
    assert threshold is not None, "classification metrics need a binarisation threshold"
    y = (fit["X"] >= threshold).astype(np.float64)
    yhat = (p_hat > 0.5).astype(np.float64)
    tp = float((y * yhat).sum())
    fp = float(((1 - y) * yhat).sum())
    fn = float((y * (1 - yhat)).sum())
    tn = float(((1 - y) * (1 - yhat)).sum())
    n = tp + fp + fn + tn
    accuracy = (tp + tn) / n if n > 0 else float("nan")
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


@beartype
def _per_axis_classification(
    y: jt.Float[npt.NDArray, "S N"],
    yhat: jt.Float[npt.NDArray, "S N"],
    axis: int,
) -> dict[str, jt.Float[npt.NDArray, " T"]]:
    """Per-row (axis=1) or per-column (axis=0) accuracy and recall.

    Returns dict with `accuracy` (correct / cells along the axis),
    `recall` (TP / positives along the axis), and `support` (positive
    cells along the axis), each a 1-D array of length S (axis=1) or
    N (axis=0).
    """
    correct = (y == yhat).astype(np.float64).sum(axis=axis)
    n = y.shape[axis]
    tp = (y * yhat).sum(axis=axis)
    pos = y.sum(axis=axis)
    return {
        "accuracy": (correct / n).astype(np.float64),
        "recall": np.where(pos > 0, tp / np.maximum(pos, 1e-12), np.nan),
        "support": pos.astype(np.float64),
    }


@beartype
def _calibration_curve(
    p_hat: jt.Float[npt.NDArray, "S N"],
    x: jt.Float[npt.NDArray, "S N"],
    n_bins: int = 10,
) -> tuple[jt.Float[npt.NDArray, " B"], jt.Float[npt.NDArray, " B"]]:
    """Reliability curve binned by p_hat into n_bins equal-quantile bins.

    Returns (p_hat_mean, x_mean) per bin. Bin edges come from
    quantiles of p_hat so each bin holds the same number of cells. A
    perfectly-calibrated fit puts the curve on y = x.
    """
    pf = p_hat.ravel()
    xf = x.ravel()
    edges = np.quantile(pf, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9  # right-open final bin includes max
    bin_idx = np.digitize(pf, edges[1:-1])
    p_means = np.empty(n_bins, dtype=np.float64)
    x_means = np.empty(n_bins, dtype=np.float64)
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.any():
            p_means[b] = pf[mask].mean()
            x_means[b] = xf[mask].mean()
        else:
            p_means[b] = np.nan
            x_means[b] = np.nan
    return p_means, x_means


@beartype
def _gt_recovery(
    fit: dict,
) -> dict[str, float]:
    """Pearson and Spearman of fitted vs ground-truth theta and b.

    Spearman is the cross-method headline because the families fit on
    different latent scales (real-line for 1PL / 2PL / Beta / ZOIB inner,
    (0, 1) for Beta3 / ZOIB3) so Pearson on raw values is not directly
    comparable across families. Spearman is invariant to any monotone
    rescaling and reads directly as rank-order recovery.
    """
    theta_hat = fit["theta"]
    b_hat = fit["b"]
    theta_true = fit["theta_true"]
    b_true = fit["b_true"]
    theta_pearson = float(pd.Series(theta_hat).corr(pd.Series(theta_true), method="pearson"))
    theta_spearman = float(pd.Series(theta_hat).corr(pd.Series(theta_true), method="spearman"))
    b_pearson = float(pd.Series(b_hat).corr(pd.Series(b_true), method="pearson"))
    b_spearman = float(pd.Series(b_hat).corr(pd.Series(b_true), method="spearman"))
    return {
        "theta_pearson": theta_pearson,
        "theta_spearman": theta_spearman,
        "b_pearson": b_pearson,
        "b_spearman": b_spearman,
    }


@beartype
def main() -> None:
    setup_plot_style()
    fits: dict[str, dict] = {}
    p_hats: dict[str, jt.Float[npt.NDArray, "S N"]] = {}
    families: dict[str, str] = {}
    labels: dict[str, str] = {}

    global_rows: list[dict] = []
    subject_rows: list[dict] = []
    item_rows: list[dict] = []

    for method, label, result_cls, family in METHODS:
        fit = _load_fit(method, result_cls)
        p_hat = _predicted_mean(method, fit)
        above, below = _disjoint_ci_gates(fit, family)
        disjoint = above | below
        n_cells = float(fit["X"].size)
        n_disjoint = float(disjoint.sum())
        gt = _gt_recovery(fit)

        if family == "binary":
            g = _g_binary(fit, above, below)
            metrics = _classification_metrics(fit, p_hat)
            x_bin = (fit["X"] >= fit["threshold"]).astype(np.float64)
            yhat = (p_hat > 0.5).astype(np.float64)
            row_metrics = _per_axis_classification(x_bin, yhat, axis=1)
            col_metrics = _per_axis_classification(x_bin, yhat, axis=0)
            g_value = g
            g_label = "g"
        else:
            g_value = _g_tilde_continuous(fit, p_hat, above, below)
            metrics = {"accuracy": np.nan, "precision": np.nan, "recall": np.nan, "f1": np.nan}
            row_metrics = {
                "accuracy": np.full(fit["X"].shape[0], np.nan),
                "recall": np.full(fit["X"].shape[0], np.nan),
                "support": np.full(fit["X"].shape[0], np.nan),
            }
            col_metrics = {
                "accuracy": np.full(fit["X"].shape[1], np.nan),
                "recall": np.full(fit["X"].shape[1], np.nan),
                "support": np.full(fit["X"].shape[1], np.nan),
            }
            g_label = "g_tilde"

        residual = fit["X"] - p_hat
        rmse = float(np.sqrt(np.mean(residual**2)))
        mae = float(np.mean(np.abs(residual)))

        global_rows.append({
            "method": label,
            "family": family,
            "S": int(fit["X"].shape[0]),
            "N": int(fit["X"].shape[1]),
            "n_cells": int(n_cells),
            "n_disjoint_cells": int(n_disjoint),
            "disjoint_fraction": n_disjoint / n_cells,
            f"{g_label}_global": float(g_value.sum()) / n_cells,
            f"{g_label}_total": float(g_value.sum()),
            "rmse": rmse,
            "mae": mae,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "theta_pearson_gt": gt["theta_pearson"],
            "theta_spearman_gt": gt["theta_spearman"],
            "b_pearson_gt": gt["b_pearson"],
            "b_spearman_gt": gt["b_spearman"],
        })

        for s_idx, sid in enumerate(fit["subject_ids"]):
            subject_rows.append({
                "method": label,
                "subject_id": sid,
                "row_g": float(g_value[s_idx].sum()),
                "row_g_per_item": float(g_value[s_idx].mean()),
                "row_disjoint": int(disjoint[s_idx].sum()),
                "row_accuracy": float(row_metrics["accuracy"][s_idx]),
                "row_recall": float(row_metrics["recall"][s_idx]),
                "row_support": float(row_metrics["support"][s_idx]),
                "theta_hat": float(fit["theta"][s_idx]),
                "theta_true": float(fit["theta_true"][s_idx]),
            })
        for n_idx, iid in enumerate(fit["item_ids"]):
            item_rows.append({
                "method": label,
                "item_id": iid,
                "col_g": float(g_value[:, n_idx].sum()),
                "col_g_per_subject": float(g_value[:, n_idx].mean()),
                "col_disjoint": int(disjoint[:, n_idx].sum()),
                "col_accuracy": float(col_metrics["accuracy"][n_idx]),
                "col_recall": float(col_metrics["recall"][n_idx]),
                "col_support": float(col_metrics["support"][n_idx]),
                "b_hat": float(fit["b"][n_idx]),
                "b_true": float(fit["b_true"][n_idx]),
            })

        fits[method] = fit
        p_hats[method] = p_hat
        families[method] = family
        labels[method] = label
        print(
            f"  {label:6s} ({family:10s}): "
            f"rmse={rmse:.3f}, "
            f"theta_spearman_gt={gt['theta_spearman']:+.3f}, "
            f"b_spearman_gt={gt['b_spearman']:+.3f}, "
            f"disjoint_frac={n_disjoint / n_cells:.3f}, "
            f"{g_label}_global={float(g_value.sum()) / n_cells:.4f}"
            + (
                f", acc={metrics['accuracy']:.3f}, f1={metrics['f1']:.3f}"
                if family == "binary"
                else ""
            )
        )

    pd.DataFrame(global_rows).to_csv(REPORT_DIR / "summary_global.csv", index=False)
    pd.DataFrame(subject_rows).to_csv(REPORT_DIR / "summary_subjects.csv", index=False)
    pd.DataFrame(item_rows).to_csv(REPORT_DIR / "summary_items.csv", index=False)

    # 4 x len(METHODS) synthesis grid: ground-truth theta + b scatter,
    # per-cell scatter, residual hexbin, reliability curve. One column
    # per method.
    n_methods = len(METHODS)
    fig, axes = plt.subplots(
        4, n_methods, figsize=(2.6 * n_methods, 10.5), squeeze=False
    )
    for col, (method, label, _, family) in enumerate(METHODS):
        fit = fits[method]
        p_hat = p_hats[method]
        x = fit["X"]
        residual = x - p_hat

        # Row 0: ground-truth recovery scatter. theta and b on the same
        # axes (different markers): fitted on x, true on y. The two
        # families fit on different scales (real line vs (0, 1)) so
        # the panel is not comparable across columns by raw extent;
        # what is comparable is the Spearman summary in the stats box.
        ax = axes[0, col]
        ax.scatter(
            fit["theta"],
            fit["theta_true"],
            s=18,
            color=colors.SUBJECT_COLOR,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.4,
            label="theta",
        )
        ax.scatter(
            fit["b"],
            fit["b_true"],
            s=18,
            color="#A83E3A",
            alpha=0.7,
            edgecolors="black",
            linewidths=0.4,
            marker="^",
            label="b",
        )
        # Reference line: identity on the joint range.
        lo = float(min(fit["theta"].min(), fit["b"].min(), fit["theta_true"].min(), fit["b_true"].min()))
        hi = float(max(fit["theta"].max(), fit["b"].max(), fit["theta_true"].max(), fit["b_true"].max()))
        pad = 0.05 * (hi - lo) if hi > lo else 0.05
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#888888", linewidth=0.7, linestyle="--")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_axisbelow(True)
        ax.set_title(label)
        if col == 0:
            ax.set_ylabel("Ground-Truth\n(Fitted vs True)")
        gt_stats = (
            f"theta_rho   {pd.Series(fit['theta']).corr(pd.Series(fit['theta_true']), method='spearman'):+.3f}\n"
            f"theta_r     {pd.Series(fit['theta']).corr(pd.Series(fit['theta_true']), method='pearson'):+.3f}\n"
            f"b_rho       {pd.Series(fit['b']).corr(pd.Series(fit['b_true']), method='spearman'):+.3f}\n"
            f"b_r         {pd.Series(fit['b']).corr(pd.Series(fit['b_true']), method='pearson'):+.3f}"
        )
        ax.text(
            0.025,
            0.97,
            gt_stats,
            transform=ax.transAxes,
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
        if col == n_methods - 1:
            ax.legend(fontsize=7, loc="lower right")

        # Row 1: per-cell scatter, X vs p_hat. Equal-axes y = x line.
        ax = axes[1, col]
        ax.scatter(
            p_hat.ravel(),
            x.ravel(),
            s=4,
            alpha=0.18,
            color=colors.SUBJECT_COLOR,
            edgecolors="none",
        )
        ax.plot([0, 1], [0, 1], color="#888888", linewidth=0.7, linestyle="--")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_axisbelow(True)
        if col == 0:
            ax.set_ylabel("Observed X\n(Per-Cell Mean Fit)")
        rmse = float(np.sqrt(np.mean(residual**2)))
        spear = float(
            pd.Series(p_hat.ravel()).corr(pd.Series(x.ravel()), method="spearman")
        )
        stats = (
            f"rmse     {rmse:.3f}\n"
            f"spearman {spear:+.3f}\n"
            f"n        {x.size}"
        )
        ax.text(
            0.025,
            0.97,
            stats,
            transform=ax.transAxes,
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

        # Row 2: residual hexbin (X - p_hat) vs p_hat. Heteroscedasticity
        # shows up as a fan; sign of the fan tells over- vs under-fit.
        ax = axes[2, col]
        ax.hexbin(
            p_hat.ravel(),
            residual.ravel(),
            gridsize=30,
            cmap="Blues",
            mincnt=1,
        )
        ax.axhline(0.0, color="#888888", linewidth=0.7, linestyle="--")
        ax.set_xlim(0, 1)
        ax.set_ylim(-1, 1)
        ax.set_axisbelow(True)
        if col == 0:
            ax.set_ylabel("X - p_hat\n(Residual Hexbin)")
        mu = float(residual.mean())
        sd = float(residual.std(ddof=1))
        stats = (
            f"mean  {mu:+.3f}\n"
            f"std   {sd:.3f}\n"
            f"n     {residual.size}"
        )
        ax.text(
            0.025,
            0.97,
            stats,
            transform=ax.transAxes,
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

        # Row 3: reliability curve. Bin cells by p_hat into deciles,
        # plot mean X vs mean p_hat. Perfectly calibrated fit lies on
        # y = x; below means systematic over-prediction.
        ax = axes[3, col]
        p_bin, x_bin = _calibration_curve(p_hat, x, n_bins=10)
        ax.plot([0, 1], [0, 1], color="#888888", linewidth=0.7, linestyle="--")
        ax.plot(
            p_bin,
            x_bin,
            "o-",
            color=colors.SUBJECT_COLOR,
            markersize=4,
            markeredgecolor="black",
            markeredgewidth=0.4,
            linewidth=1.2,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_axisbelow(True)
        if col == 0:
            ax.set_ylabel("Mean X\n(Reliability)")
        ax.set_xlabel("Mean p_hat")
        ece = float(np.nanmean(np.abs(p_bin - x_bin)))
        stats = (
            f"ece     {ece:.3f}\n"
            f"n_bins  {len(p_bin)}\n"
            f"n_cells {x.size}"
        )
        ax.text(
            0.025,
            0.97,
            stats,
            transform=ax.transAxes,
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

    fig.suptitle("Fit Accuracy Diagnostics, Zero-One-Inflated Synthetic", y=1.005)
    fig.tight_layout()
    out = REPORT_DIR / "synthesis.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
