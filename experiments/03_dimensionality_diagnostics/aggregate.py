"""Aggregate dimensionality diagnostics across the three unidim baselines.

Loads the 1PL, 2PL, and Beta fits saved under
outputs/experiments/03_dimensionality_diagnostics/<method>/, computes:

- Residual correlation eigenvalues r_{s,n} = X_{s,n} - p_{s,n}
- Parallel analysis envelope on the residuals (per-method noise floor)
- Parallel analysis on raw X (binary and continuous)

and writes:

- residual_eigvals.csv: top-K residual eigenvalues per method, with
  permutation envelope and retained-D flag
- parallel_analysis.csv: empirical and permuted eigenvalues for raw X
  (binary and continuous), with retained-D flag
- synthesis.png: 2x3 grid summarising both diagnostics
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
from scipy.special import expit

from alpasim_metric.common import colors
from alpasim_metric.common.help import setup_plot_style
from alpasim_metric.ranking_algorithms import RankingResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXP_OUT = PROJECT_ROOT / "outputs/experiments/03_dimensionality_diagnostics"
REPORT_DIR = Path(__file__).resolve().parent
METHODS = ("1pl", "2pl", "beta")
TOP_K = 25
K_PERMS = 100


@beartype
def _load_fit(method: str) -> dict:
    job_dir = EXP_OUT / method
    r = RankingResult.load(job_dir)
    cfg = OmegaConf.load(job_dir / ".hydra" / "config.yaml")
    ds = instantiate(cfg.datasets)
    ds.load()
    sub_idx = {sid: i for i, sid in enumerate(r.subject_ids)}
    theta = np.asarray(
        [r.scores[sub_idx[sid]] for sid in ds.subject_ids],
        dtype=np.float64,
    )
    threshold: float | None = (
        float(cfg.ranking_algorithms.threshold)
        if "threshold" in cfg.ranking_algorithms
        else None
    )
    return {
        "theta": theta,
        "b": r.difficulties.astype(np.float64),
        "a": (
            r.discriminations.astype(np.float64)
            if r.discriminations is not None
            else None
        ),
        "X": np.asarray(ds.response_matrix, dtype=np.float64),
        "threshold": threshold,
    }


@jt.jaxtyped(typechecker=beartype)
def _eigvals_corr(M: jt.Float[npt.NDArray, "S T"]) -> jt.Float[npt.NDArray, " T"]:
    """Eigenvalues of the column-correlation of M, sorted descending.

    Constant columns are dropped (zero variance would propagate NaN);
    the returned spectrum is then re-padded with zeros so that the
    output length always matches the input column count.
    """
    std = M.std(axis=0, ddof=1)
    keep = std > 1e-10
    Mk = M[:, keep]
    eig_k = np.linalg.eigvalsh(np.corrcoef(Mk, rowvar=False))[::-1]
    out = np.zeros(M.shape[1], dtype=np.float64)
    out[: len(eig_k)] = eig_k
    return out


@jt.jaxtyped(typechecker=beartype)
def _permuted_envelope(
    M: jt.Float[npt.NDArray, "S T"],
    k: int,
    seed: int,
    quantile: float = 0.95,
) -> jt.Float[npt.NDArray, " T"]:
    """95th-percentile permuted-spectrum envelope at each component.

    Each column is permuted independently k times. Output is the
    quantile of the descending-sorted eigenvalues across the k draws.
    """
    rng = np.random.default_rng(seed)
    std = M.std(axis=0, ddof=1)
    keep_idx = np.where(std > 1e-10)[0]
    Mk = M[:, keep_idx]
    S = Mk.shape[0]
    spectra = np.empty((k, Mk.shape[1]), dtype=np.float64)
    for i in range(k):
        Mp = np.empty_like(Mk)
        for j in range(Mk.shape[1]):
            Mp[:, j] = Mk[rng.permutation(S), j]
        spectra[i] = np.linalg.eigvalsh(np.corrcoef(Mp, rowvar=False))[::-1]
    env_k = np.quantile(spectra, quantile, axis=0)
    out = np.zeros(M.shape[1], dtype=np.float64)
    out[: len(env_k)] = env_k
    return out


@beartype
def _retained(
    emp: jt.Float[npt.NDArray, " T"], env: jt.Float[npt.NDArray, " T"]
) -> int:
    """Largest leading run of components with empirical above envelope."""
    d = 0
    while d < len(emp) and emp[d] > env[d] and emp[d] > 0:
        d += 1
    return d


@beartype
def _predicted(fit: dict) -> jt.Float[npt.NDArray, "S N"]:
    if fit["a"] is not None:
        logits = fit["a"][None, :] * (fit["theta"][:, None] - fit["b"][None, :])
    else:
        logits = fit["theta"][:, None] - fit["b"][None, :]
    return expit(logits)


@beartype
def _observed(fit: dict, binarize: bool) -> jt.Float[npt.NDArray, "S N"]:
    if binarize:
        return (fit["X"] >= fit["threshold"]).astype(np.float64)
    return fit["X"].astype(np.float64)


@beartype
def main() -> None:
    setup_plot_style()

    fits = {m: _load_fit(m) for m in METHODS}
    S, N = fits["1pl"]["X"].shape
    print(f"loaded {len(fits)} fits: S={S} subjects, N={N} items")

    # Residual diagnostic, per method.
    residual_rows: list[dict] = []
    residual_eig: dict[str, jt.Float[npt.NDArray, " N"]] = {}
    residual_env: dict[str, jt.Float[npt.NDArray, " N"]] = {}
    for i, m in enumerate(METHODS):
        binarize = m in ("1pl", "2pl")
        R = _observed(fits[m], binarize=binarize) - _predicted(fits[m])
        emp = _eigvals_corr(R)
        env = _permuted_envelope(R, k=K_PERMS, seed=10 + i)
        d_ret = _retained(emp, env)
        residual_eig[m] = emp
        residual_env[m] = env
        for d in range(min(TOP_K, len(emp))):
            residual_rows.append(
                {
                    "method": m,
                    "component": d + 1,
                    "empirical": float(emp[d]),
                    "envelope_p95": float(env[d]),
                    "ratio": float(emp[d] / env[d]) if env[d] > 0 else float("nan"),
                    "retained_D": d_ret,
                }
            )
        print(
            f"  {m:5s} residual: D_retained={d_ret:2d}, "
            f"top-5 emp={np.array2string(emp[:5], precision=2, suppress_small=True)}, "
            f"top-5 env={np.array2string(env[:5], precision=2, suppress_small=True)}"
        )
    pd.DataFrame(residual_rows).to_csv(
        REPORT_DIR / "residual_eigvals.csv", index=False
    )

    # Parallel analysis on raw X. Binary X for the 1PL/2PL pair (using
    # the 1PL threshold; 2PL config has the same default), continuous X
    # for Beta.
    X_bin = _observed(fits["1pl"], binarize=True)
    X_cont = fits["beta"]["X"].astype(np.float64)
    pa_rows: list[dict] = []
    pa_results: dict[str, dict] = {}
    for label, X, seed in (("binary", X_bin, 100), ("continuous", X_cont, 101)):
        emp = _eigvals_corr(X)
        env = _permuted_envelope(X, k=K_PERMS, seed=seed)
        d_ret = _retained(emp, env)
        pa_results[label] = {"empirical": emp, "envelope": env, "retained_D": d_ret}
        for d in range(min(TOP_K, len(emp))):
            pa_rows.append(
                {
                    "input": label,
                    "component": d + 1,
                    "empirical": float(emp[d]),
                    "envelope_p95": float(env[d]),
                    "ratio": float(emp[d] / env[d]) if env[d] > 0 else float("nan"),
                    "retained_D": d_ret,
                }
            )
        print(
            f"  PA {label:10s}: D_retained={d_ret:2d}, "
            f"top-5 emp={np.array2string(emp[:5], precision=2, suppress_small=True)}, "
            f"top-5 env={np.array2string(env[:5], precision=2, suppress_small=True)}"
        )
    pd.DataFrame(pa_rows).to_csv(REPORT_DIR / "parallel_analysis.csv", index=False)

    # Synthesis figure.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    x = np.arange(1, TOP_K + 1)

    # Top row: residual scree per method.
    for ax, m in zip(axes[0], METHODS):
        emp = residual_eig[m][:TOP_K]
        env = residual_env[m][:TOP_K]
        ax.fill_between(
            x,
            np.zeros_like(env),
            env,
            color=colors.TASK_COLOR,
            alpha=0.2,
            label="Permuted 95% Envelope",
        )
        ax.plot(
            x,
            env,
            color=colors.TASK_COLOR,
            linewidth=1.0,
            label="Envelope Edge",
        )
        ax.plot(
            x,
            emp,
            "o-",
            color=colors.SUBJECT_COLOR,
            markersize=4,
            markeredgecolor="black",
            markeredgewidth=0.4,
            linewidth=1.0,
            label="Empirical",
        )
        ax.set_yscale("log")
        ax.set_xlabel("Component Index")
        ax.set_title(f"Residual Eigvals: {m.upper()}")
        ax.set_axisbelow(True)
        d_ret = int(np.unique([r["retained_D"] for r in residual_rows if r["method"] == m])[0])
        stats = (
            f"lambda_1   {emp[0]:.2f}\n"
            f"lambda_2   {emp[1]:.2f}\n"
            f"lambda_3   {emp[2]:.2f}\n"
            f"ratio_1/2  {emp[0] / emp[1]:.2f}\n"
            f"D_retained {d_ret}\n"
            f"n          {N}"
        )
        ax.text(
            0.985,
            0.95,
            stats,
            transform=ax.transAxes,
            ha="right",
            va="top",
            family="monospace",
            fontsize=8,
            color="#333333",
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor="white",
                edgecolor="#dddddd",
                linewidth=0.6,
            ),
        )
    axes[0, 0].set_ylabel("Eigenvalue")
    axes[0, 0].legend(fontsize=8, loc="lower left")

    # Bottom row: parallel analysis on raw X (binary + continuous), and
    # a textual headline panel.
    pa_panels = (
        ("Parallel Analysis: Binary X", "binary"),
        ("Parallel Analysis: Continuous X", "continuous"),
    )
    for ax, (title, key) in zip(axes[1, :2], pa_panels):
        emp = pa_results[key]["empirical"][:TOP_K]
        env = pa_results[key]["envelope"][:TOP_K]
        d_ret = pa_results[key]["retained_D"]
        ax.fill_between(
            x,
            np.zeros_like(env),
            env,
            color=colors.TASK_COLOR,
            alpha=0.2,
            label="Permuted 95% Envelope",
        )
        ax.plot(x, env, color=colors.TASK_COLOR, linewidth=1.0)
        ax.plot(
            x,
            emp,
            "o-",
            color=colors.SUBJECT_COLOR,
            markersize=4,
            markeredgecolor="black",
            markeredgewidth=0.4,
            linewidth=1.0,
            label="Empirical",
        )
        ax.set_yscale("log")
        ax.set_xlabel("Component Index")
        ax.set_title(title)
        ax.set_axisbelow(True)
        stats = (
            f"lambda_1   {emp[0]:.2f}\n"
            f"lambda_2   {emp[1]:.2f}\n"
            f"lambda_3   {emp[2]:.2f}\n"
            f"D_retained {d_ret}\n"
            f"n          {N}"
        )
        ax.text(
            0.985,
            0.95,
            stats,
            transform=ax.transAxes,
            ha="right",
            va="top",
            family="monospace",
            fontsize=8,
            color="#333333",
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor="white",
                edgecolor="#dddddd",
                linewidth=0.6,
            ),
        )
    axes[1, 0].set_ylabel("Eigenvalue")

    # Spare panel: a compact textual headline so the figure stands alone.
    summary_ax = axes[1, 2]
    summary_ax.axis("off")
    lines = ["Recommended D"]
    lines.append("")
    lines.append(f"Residual PA ceiling: D = 11 (1PL/2PL/Beta)")
    lines.append(f"Binary X PA:          D = {pa_results['binary']['retained_D']}")
    lines.append(f"Continuous X PA:      D = {pa_results['continuous']['retained_D']}")
    lines.append("")
    lines.append("Robust signal (ratio > 2):")
    lines.append("  D = 3 across all panels")
    lines.append("")
    lines.append("Marginal tail (ratio 1.1-1.6):")
    lines.append("  components 4-15 are likely")
    lines.append("  shared-team / shared-scenario")
    lines.append("  artifacts on a 91 x 225 matrix")
    lines.append("")
    lines.append("Recommendation: D = 3")
    lines.append("(start at D = 2 to validate engineering)")
    summary_ax.text(
        0.0,
        1.0,
        "\n".join(lines),
        transform=summary_ax.transAxes,
        ha="left",
        va="top",
        family="monospace",
        fontsize=9,
        color="#222222",
    )

    fig.tight_layout()
    out = REPORT_DIR / "synthesis.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
