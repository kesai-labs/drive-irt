import marimo

__generated_with = "0.23.5"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Dimensionality Diagnostics: How Many Skills?

    **Question.** Does the NavHard response matrix carry signal that a
    single ability axis cannot capture? If so, how many axes does the
    data support before the eigenvalue spectrum decays into noise?

    Two diagnostics from
    [docs/preliminary/11_multidimensional_skills.md](../../docs/preliminary/11_multidimensional_skills.md):

    - **Residual correlation eigenvalues.** Fit a unidimensional model,
      take residuals $r_{s,n} = X_{s,n} - \hat{p}_{s,n}$, eigendecompose
      the $N \times N$ column correlation. A second eigenvalue
      noticeably above the noise floor signals a missed skill that the
      scalar fit could not represent. Run on three unidim baselines:
      1PL, 2PL, Beta.
    - **Parallel analysis** {cite}`Horn1965Psychometrika`. Eigenvalues
      of the column correlation of $X$ versus the same eigenvalues
      computed on column-permuted $X$. Empirical eigenvalues above the
      permutation envelope are real factors. Run on binary $X$ (matches
      the 1PL/2PL likelihood) and continuous $X$ (matches Beta).

    The third diagnostic in the doc, cross-validated log-likelihood
    across $D = 1, 2, \ldots$, requires an MIRT implementation that does
    not exist in `alpasim_metric/ranking_algorithms/` yet, and is
    deferred until that lands.

    ## Step 1. Run the fits

    Run [script.sh](script.sh).

    ## Step 2. Inspect

    The cells below load the three fits, reconstruct the predicted
    matrices, compute eigenvalue spectra, and produce the synthesis
    plot.
    """)
    return


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from scipy.special import expit

    from alpasim_metric.common import colors
    from alpasim_metric.common.help import setup_plot_style
    from alpasim_metric.ranking_algorithms import RankingResult

    setup_plot_style()
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    return (
        OmegaConf,
        PROJECT_ROOT,
        RankingResult,
        colors,
        expit,
        instantiate,
        np,
        plt,
    )


@app.cell
def _(OmegaConf, PROJECT_ROOT, RankingResult, instantiate, np):
    EXP_OUT = PROJECT_ROOT / "outputs/experiments/03_dimensionality_diagnostics"
    METHODS = ["1pl", "2pl", "beta"]

    fits: dict[str, dict] = {}
    for _m in METHODS:
        _job_dir = EXP_OUT / _m
        assert (_job_dir / "ranking.csv").exists(), (
            f"missing fit at {_job_dir}; run script.sh first"
        )
        _r = RankingResult.load(_job_dir)
        _cfg = OmegaConf.load(_job_dir / ".hydra" / "config.yaml")
        _ds = instantiate(_cfg.datasets)
        _ds.load()
        # Align RankingResult (sorted best-first) back to dataset order
        # so theta_s and X_{s,n} share an index.
        _sub_idx = {sid: i for i, sid in enumerate(_r.subject_ids)}
        _theta = np.asarray(
            [_r.scores[_sub_idx[sid]] for sid in _ds.subject_ids],
            dtype=np.float64,
        )
        _b = _r.difficulties.astype(np.float64)
        _a = (
            _r.discriminations.astype(np.float64)
            if _r.discriminations is not None
            else None
        )
        fits[_m] = {
            "theta": _theta,
            "b": _b,
            "a": _a,
            "X": np.asarray(_ds.response_matrix, dtype=np.float64),
            "subject_ids": list(_ds.subject_ids),
            "item_ids": list(_ds.item_ids),
            "threshold": float(_cfg.ranking_algorithms.threshold)
            if "threshold" in _cfg.ranking_algorithms
            else None,
        }
        print(
            f"loaded {_m}: S={fits[_m]['X'].shape[0]} subjects, "
            f"N={fits[_m]['X'].shape[1]} items, "
            f"threshold={fits[_m]['threshold']}"
        )
    S, N = fits["1pl"]["X"].shape
    return METHODS, N, fits


@app.cell
def _(expit, fits: dict[str, dict], np):
    def _predicted(method: str) -> np.ndarray:
        f = fits[method]
        if f["a"] is not None:
            logits = f["a"][None, :] * (f["theta"][:, None] - f["b"][None, :])
        else:
            logits = f["theta"][:, None] - f["b"][None, :]
        return expit(logits)

    def _observed(method: str) -> np.ndarray:
        f = fits[method]
        if method in ("1pl", "2pl"):
            return (f["X"] >= f["threshold"]).astype(np.float64)
        return f["X"]

    predicted = {m: _predicted(m) for m in fits}
    observed = {m: _observed(m) for m in fits}
    residuals = {m: observed[m] - predicted[m] for m in fits}
    return (residuals,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Residual Correlation Eigenvalues

    For each unidim baseline, eigendecompose the $N \times N$ Pearson
    correlation matrix of the residual columns. If the unidim fit
    captured the full ability structure, residuals are uncorrelated and
    the spectrum collapses to noise. The largest few eigenvalues are
    the missed factors.

    A column with constant residuals (rare, but can happen on items
    where every subject is predicted at the same level) is dropped
    before correlating: a zero-variance column would inject NaN into
    the correlation matrix.
    """)
    return


@app.cell
def _(METHODS, np, residuals):
    def _residual_eigvals(R: np.ndarray) -> np.ndarray:
        # Drop zero-variance columns; corr would be NaN there.
        std = R.std(axis=0, ddof=1)
        keep = std > 1e-10
        Rk = R[:, keep]
        C = np.corrcoef(Rk, rowvar=False)
        eig = np.linalg.eigvalsh(C)[::-1]
        return eig

    residual_eig = {m: _residual_eigvals(residuals[m]) for m in METHODS}
    for _m in METHODS:
        _e = residual_eig[_m]
        print(
            f"{_m}: top 5 residual eigvals = "
            f"{np.array2string(_e[:5], precision=3, suppress_small=True)}"
            f"  (noise floor median={np.median(_e):.3f})"
        )
    return (residual_eig,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Parallel Analysis

    {cite}`Horn1965Psychometrika`. For each candidate dimension $d$,
    compare the empirical $d$-th eigenvalue of $\operatorname{corr}(X)$
    against the same eigenvalue computed on $K$ column-permuted copies
    of $X$. Permuting each column independently breaks every
    cross-item dependency while preserving each item's marginal, so
    the permuted spectrum is what column correlations of independent
    items at the same marginals would look like. Retain $d$ while the
    empirical eigenvalue exceeds the 95th percentile of the permuted
    distribution.

    Run on:

    - **Binary $X$**, the input to 1PL and 2PL (after thresholding at
      `datasets.threshold`).
    - **Continuous $X$**, the input to Beta.
    """)
    return


@app.cell
def _(fits: dict[str, dict], np):
    K_PERMS = 100
    PERM_SEED = 0

    def _empirical_eig(X: np.ndarray) -> np.ndarray:
        std = X.std(axis=0, ddof=1)
        keep = std > 1e-10
        C = np.corrcoef(X[:, keep], rowvar=False)
        return np.linalg.eigvalsh(C)[::-1]

    def _permuted_eig(X: np.ndarray, k: int, seed: int) -> np.ndarray:
        # Each row is one permutation's eigenvalue spectrum, sorted desc.
        rng = np.random.default_rng(seed)
        std = X.std(axis=0, ddof=1)
        keep_idx = np.where(std > 1e-10)[0]
        Xk = X[:, keep_idx]
        S = Xk.shape[0]
        out = np.empty((k, Xk.shape[1]), dtype=np.float64)
        for i in range(k):
            Xp = np.empty_like(Xk)
            for j in range(Xk.shape[1]):
                Xp[:, j] = Xk[rng.permutation(S), j]
            C = np.corrcoef(Xp, rowvar=False)
            out[i] = np.linalg.eigvalsh(C)[::-1]
        return out

    X_bin = (fits["1pl"]["X"] >= fits["1pl"]["threshold"]).astype(np.float64)
    X_cont = fits["beta"]["X"]

    pa_emp_bin = _empirical_eig(X_bin)
    pa_emp_cont = _empirical_eig(X_cont)
    pa_perm_bin = _permuted_eig(X_bin, K_PERMS, PERM_SEED)
    pa_perm_cont = _permuted_eig(X_cont, K_PERMS, PERM_SEED + 1)

    def _retained(emp: np.ndarray, perm: np.ndarray, q: float = 0.95) -> int:
        # First d at which empirical drops below the q-th quantile of
        # the permuted spectrum. Retained = d - 1 (the last d that
        # cleared the bar). 0 means even the leading factor is noise.
        envelope = np.quantile(perm, q, axis=0)
        d = 0
        while d < len(emp) and emp[d] > envelope[d]:
            d += 1
        return d

    retained_bin = _retained(pa_emp_bin, pa_perm_bin)
    retained_cont = _retained(pa_emp_cont, pa_perm_cont)
    print(f"binary X: retained dims (95% PA) = {retained_bin}")
    print(f"continuous X: retained dims (95% PA) = {retained_cont}")
    return (
        pa_emp_bin,
        pa_emp_cont,
        pa_perm_bin,
        pa_perm_cont,
        retained_bin,
        retained_cont,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Synthesis

    Top row: residual correlation eigenvalue scree, one panel per
    unidim baseline. Bottom row: parallel analysis on raw $X$, binary
    on the left, continuous on the right.

    The y-axis on each panel is on a log scale because the leading
    eigenvalue is typically an order of magnitude above the noise
    floor.
    """)
    return


@app.cell
def _(
    METHODS,
    N,
    colors,
    np,
    pa_emp_bin,
    pa_emp_cont,
    pa_perm_bin,
    pa_perm_cont,
    plt,
    residual_eig,
):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))

    # Top row: residual correlation eigenvalue scree.
    TOP_K = 25
    for _ax, _method in zip(axes[0], METHODS):
        _eig = residual_eig[_method]
        _x = np.arange(1, min(TOP_K, len(_eig)) + 1)
        _ax.plot(
            _x,
            _eig[: len(_x)],
            "o-",
            color=colors.SUBJECT_COLOR,
            markersize=4,
            markeredgecolor="black",
            markeredgewidth=0.4,
            linewidth=1.0,
        )
        _ax.axhline(1.0, color="#888888", linewidth=0.7, linestyle="--")
        _ax.set_yscale("log")
        _ax.set_xlabel("Component Index")
        _ax.set_title(f"Residual Eigvals: {_method.upper()}")
        _ax.set_axisbelow(True)
        _stats = (
            f"lambda_1 {_eig[0]:.3f}\n"
            f"lambda_2 {_eig[1]:.3f}\n"
            f"ratio    {_eig[0] / _eig[1]:.2f}\n"
            f"n        {N}"
        )
        _ax.text(
            0.985,
            0.95,
            _stats,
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
    axes[0, 0].set_ylabel("Eigenvalue")

    # Bottom row: parallel analysis. Two panels (binary, continuous)
    # plus a textual headline panel.
    _pa_panels = [
        ("Parallel Analysis: Binary X", pa_emp_bin, pa_perm_bin),
        ("Parallel Analysis: Continuous X", pa_emp_cont, pa_perm_cont),
    ]
    for _ax, (_title, _emp, _perm) in zip(axes[1, :2], _pa_panels):
        _d_max = min(TOP_K, len(_emp))
        _x = np.arange(1, _d_max + 1)
        _env_med = np.quantile(_perm, 0.5, axis=0)[:_d_max]
        _env_lo = np.quantile(_perm, 0.05, axis=0)[:_d_max]
        _env_hi = np.quantile(_perm, 0.95, axis=0)[:_d_max]
        _ax.fill_between(
            _x,
            _env_lo,
            _env_hi,
            color=colors.TASK_COLOR,
            alpha=0.2,
            label="Permuted 5-95%",
        )
        _ax.plot(
            _x,
            _env_med,
            color=colors.TASK_COLOR,
            linewidth=1.0,
            label="Permuted Median",
        )
        _ax.plot(
            _x,
            _emp[:_d_max],
            "o-",
            color=colors.SUBJECT_COLOR,
            markersize=4,
            markeredgecolor="black",
            markeredgewidth=0.4,
            linewidth=1.0,
            label="Empirical",
        )
        _ax.set_yscale("log")
        _ax.set_xlabel("Component Index")
        _ax.set_title(_title)
        _ax.legend(fontsize=8, loc="upper right")
        _ax.set_axisbelow(True)
    axes[1, 0].set_ylabel("Eigenvalue")

    # Spare panel: keep blank with axis off so the grid lays out cleanly.
    axes[1, 2].axis("off")

    fig.tight_layout()
    fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Headline

    For each diagnostic, the recommended $D$ is the largest $d$ that
    survives. The two diagnostics can disagree: residual eigvals
    measure structure the unidim fit *missed*, parallel analysis
    measures structure in $X$ before any model is fit. They are
    consistent when the unidim baseline is not actively re-creating
    factors (which happens when its discrimination parameter absorbs
    rotation freedom).
    """)
    return


@app.cell
def _(METHODS, mo, residual_eig, retained_bin, retained_cont):
    def _ratio(e):
        return f"{e[0] / e[1]:.2f}"

    _rows = []
    for _m in METHODS:
        _eig = residual_eig[_m]
        _rows.append(
            f"- **{_m.upper()} residual:** lambda_1={_eig[0]:.3f}, "
            f"lambda_2={_eig[1]:.3f}, ratio={_ratio(_eig)}"
        )
    _headline = "\n".join(_rows)
    mo.md(
        f"""
        {_headline}
        - **Parallel analysis on binary X:** retained dimensions = {retained_bin}
        - **Parallel analysis on continuous X:** retained dimensions = {retained_cont}
        """
    )
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
