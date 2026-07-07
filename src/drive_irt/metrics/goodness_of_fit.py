"""Confident-violation goodness-of-fit for a fitted IRT model.

The one in-sample diagnostic we keep: the confident-violation rate. A cell is a
confident violation when the 95% posterior CIs on the ability theta_s and the
difficulty beta_n are *disjoint* and the observed response still contradicts the
implied ordering. The disjoint-CI gate is what makes this stricter than plain
accuracy — it only fires where the model is *sure* about the ordering, so a hit
is a real contradiction rather than ambiguity or label noise.

For a binary (0/1) matrix each hit counts one bit, g_{s,n}; for a continuous
matrix each hit is graded by how far the score over/undershoots the predictive
mean, g-tilde_{s,n}. Both share the same gate and differ only in what a
triggered cell contributes. See docs/preliminary/07_goodness_of_fit.md.

The diagnostic reads a fit only through the generic PosteriorSummary
interface — scores / difficulties, the *_uncertainty arrays, and
posterior_predictive() — so nothing here knows which algorithm produced the
fit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jaxtyping as jt
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from drive_irt.irt.abstract_irt import PosteriorSummary

# 95% central interval half-width for a Gaussian posterior. The SVI guides are
# mean-field Normals, so q_{2.5} = loc - Z95 * scale and q_{97.5} = loc + Z95 *
# scale. This is the CI used by the confident-violation gate.
Z95 = 1.959963984540054


def _observed_mask(
    response_matrix: jt.Float[npt.NDArray, "S N"],
) -> jt.Bool[npt.NDArray, "S N"]:
    """Boolean mask of non-missing (non-NaN) cells."""
    return ~np.isnan(response_matrix)


def is_binary(response_matrix: jt.Float[npt.NDArray, "S N"]) -> bool:
    """True when every observed cell is exactly 0 or 1 (a 1PL/2PL matrix)."""
    observed = response_matrix[_observed_mask(response_matrix)]
    return bool(np.all((observed == 0.0) | (observed == 1.0)))


class ConfidentViolations:
    """Per-cell confident-violation matrix, its opportunity, and row/column sums.

    A cell is a confident violation when the 95% CIs on theta_s and beta_n are
    disjoint and the outcome contradicts the implied ordering. For a binary
    matrix each hit counts one bit (g_{s,n}); for a continuous matrix each hit
    is graded by how far the score over/undershoots the predictive mean
    (g-tilde_{s,n}).

    A cell is *possible* when the CIs are disjoint at all (the gate is open),
    whether or not the outcome contradicts. The possible cells are the
    opportunity: confident violations are the subset of them that go wrong. So
    global_rate <= possible_rate always, and conditional_rate is the
    violation mass among the confidently-ordered cells.

    Attributes:
        cells: [S, N] contribution matrix (0/1 for binary, >=0 for continuous),
            with missing cells set to 0.
        possible: [S, N] 0/1 matrix of cells with disjoint CIs (missing -> 0).
        per_subject: violation row sums, aligned with summary.subject_ids.
        per_item: violation column sums, aligned with summary.item_ids.
        possible_per_subject: disjoint-cell counts per row, the denominators for
            the per-subject sums.
        possible_per_item: disjoint-cell counts per column, the denominators for
            the per-item sums.
        n_observed: number of non-missing cells.
        n_possible: number of observed cells with disjoint CIs.
        global_rate: mean violation over observed cells (lower is better).
        possible_rate: fraction of observed cells with disjoint CIs.
        conditional_rate: mean violation over the *possible* cells (NaN when no
            cell is possible); the share of confident orderings that go wrong.
        graded: True when the continuous (graded) form was used.
    """

    cells: jt.Float[npt.NDArray, "S N"]
    possible: jt.Float[npt.NDArray, "S N"]
    per_subject: jt.Float[npt.NDArray, " S"]
    per_item: jt.Float[npt.NDArray, " N"]
    possible_per_subject: jt.Float[npt.NDArray, " S"]
    possible_per_item: jt.Float[npt.NDArray, " N"]
    n_observed: int
    n_possible: int
    global_rate: float
    possible_rate: float
    conditional_rate: float
    graded: bool

    def __init__(
        self,
        cells: jt.Float[npt.NDArray, "S N"],
        possible: jt.Bool[npt.NDArray, "S N"],
        observed: jt.Bool[npt.NDArray, "S N"],
        graded: bool,
    ) -> None:
        """Build the violation matrix from per-cell contributions and gates.

        Args:
            cells: [S, N] contribution matrix (0/1 for binary, >=0 for
                continuous), with missing cells set to 0.
            possible: [S, N] 0/1 matrix of cells with disjoint CIs (missing
                -> 0).
            observed: [S, N] mask of non-missing cells.
            graded: True when the continuous (graded) form was used.
        """
        self.cells = cells
        self.possible = possible.astype(np.float64)
        self.per_subject = cells.sum(axis=1)
        self.per_item = cells.sum(axis=0)
        self.possible_per_subject = self.possible.sum(axis=1)
        self.possible_per_item = self.possible.sum(axis=0)
        self.n_observed = int(observed.sum())
        self.n_possible = int(possible.sum())
        self.global_rate = (
            float(cells.sum() / self.n_observed) if self.n_observed else float("nan")
        )
        self.possible_rate = (
            float(self.n_possible / self.n_observed)
            if self.n_observed
            else float("nan")
        )
        self.conditional_rate = (
            float(cells.sum() / self.n_possible) if self.n_possible else float("nan")
        )
        self.graded = graded


def confident_violations(
    summary: PosteriorSummary,
    response_matrix: jt.Float[npt.NDArray, "S N"],
) -> ConfidentViolations | None:
    """Confident-violation diagnostic g_{s,n} / g-tilde_{s,n} for a fit.

    Requires posterior uncertainty on both scores and difficulties (the gate is
    built from their 95% CIs). Returns None when either is missing — as for
    the Average baseline, which reports no posterior spread and whose scores and
    difficulties are not even on a shared latent scale, so the gate is undefined.

    Chooses the graded form automatically for a continuous matrix and the binary
    form for a 0/1 matrix.

    Args:
        summary: a fitted PosteriorSummary; its scores/difficulties and cells
            must be in the same (subject, item) order as response_matrix.
        response_matrix: the [S, N] responses aligned with summary. NaN marks
            a missing cell that contributes nothing.

    Returns:
        A ConfidentViolations, or None when the fit lacks posterior
        uncertainty on scores or difficulties.
    """
    if summary.score_uncertainty is None or summary.difficulty_uncertainty is None:
        return None

    observed = _observed_mask(response_matrix)
    theta_lo = (summary.scores - Z95 * summary.score_uncertainty)[:, None]
    theta_hi = (summary.scores + Z95 * summary.score_uncertainty)[:, None]
    beta_lo = (summary.difficulties - Z95 * summary.difficulty_uncertainty)[None, :]
    beta_hi = (summary.difficulties + Z95 * summary.difficulty_uncertainty)[None, :]

    # Disjoint-CI gates: policy confidently easier than the route (theta above
    # beta) vs confidently harder (theta below beta). A cell is "possible" when
    # either gate is open — the opportunity for a confident violation.
    ability_above = theta_lo > beta_hi  # q_{2.5}(theta) > q_{97.5}(beta)
    ability_below = theta_hi < beta_lo  # q_{97.5}(theta) < q_{2.5}(beta)
    possible = np.where(observed, ability_above | ability_below, False)

    safe = np.where(observed, response_matrix, np.nan)

    if is_binary(response_matrix):
        # g: confident-easy cell that still failed, or confident-hard cell that
        # still passed.
        passed = safe > 0.5
        failed = safe < 0.5
        cells = (ability_below & passed) | (ability_above & failed)
        cells = np.where(observed, cells.astype(np.float64), 0.0)
        graded = False
    else:
        # g-tilde: grade each triggered cell by the signed gap to the mean.
        p_hat = summary.posterior_predictive()
        overshoot = np.maximum(safe - p_hat, 0.0)  # observed above prediction
        undershoot = np.maximum(p_hat - safe, 0.0)  # observed below prediction
        cells = ability_below * overshoot + ability_above * undershoot
        cells = np.where(observed, cells, 0.0)
        graded = True

    return ConfidentViolations(cells.astype(np.float64), possible, observed, graded)
