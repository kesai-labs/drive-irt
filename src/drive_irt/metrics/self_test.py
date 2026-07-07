"""Confident-violation self-test: score a fit against its own responses.

self_test returns a SelfTestReport with the violation rate and worst offenders;
print it for the readable block.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jaxtyping as jt
import numpy as np
import numpy.typing as npt

from drive_irt.common.self_test import BaseSelfTestReport
from drive_irt.metrics.goodness_of_fit import (
    ConfidentViolations,
    confident_violations,
    is_binary,
)

if TYPE_CHECKING:
    from drive_irt.irt.abstract_irt import PosteriorSummary


@dataclass
class SelfTestReport(BaseSelfTestReport):
    """Result of a confident-violation self-test, printable and machine-readable.

    Attributes:
        model: class name of the fitted PosteriorSummary.
        n_subjects: number of subjects (matrix rows).
        n_items: number of items (matrix columns).
        n_observed: non-missing cells scored.
        binary: True when the matrix is 0/1 (count g), else continuous (graded
            g-tilde).
        violations: the confident-violation diagnostic, or None when the fit
            carries no posterior uncertainty (e.g. the Average baseline).
        subject_ids: subject labels aligned with the per-row violation sums,
            carried so callers can name the worst offenders.
        item_ids: item labels aligned with the per-column violation sums,
            carried so callers can name the worst offenders.
    """

    model: str
    n_subjects: int
    n_items: int
    n_observed: int
    binary: bool
    violations: ConfidentViolations | None
    subject_ids: list[str] = field(default_factory=list)
    item_ids: list[str] = field(default_factory=list)

    @property
    def violation_rate(self) -> float:
        """Global confident-violation rate, or NaN when the gate is undefined."""
        return (
            self.violations.global_rate if self.violations is not None else float("nan")
        )

    @property
    def possible_rate(self) -> float:
        """Fraction of observed cells with disjoint CIs (the opportunity).

        The denominator for confident violations: cells where the gate is open,
        whether or not the outcome contradicts. NaN when the gate is undefined.
        """
        return (
            self.violations.possible_rate
            if self.violations is not None
            else float("nan")
        )

    @property
    def conditional_rate(self) -> float:
        """Violation mass among the *possible* cells, or NaN when none/undefined.

        The share of confidently-ordered cells whose outcome goes the wrong way.
        """
        return (
            self.violations.conditional_rate
            if self.violations is not None
            else float("nan")
        )

    def worst_subjects(self, k: int = 5) -> list[tuple[str, float]]:
        """The k subjects with the largest confident-violation row sums."""
        if self.violations is None:
            return []
        idx = np.argsort(-self.violations.per_subject)[:k]
        return [
            (self.subject_ids[i], float(self.violations.per_subject[i])) for i in idx
        ]

    def worst_items(self, k: int = 5) -> list[tuple[str, float]]:
        """The k items with the largest confident-violation column sums."""
        if self.violations is None:
            return []
        idx = np.argsort(-self.violations.per_item)[:k]
        return [(self.item_ids[i], float(self.violations.per_item[i])) for i in idx]

    def verdict(self) -> str:
        """One-line plain-language read of the confident-violation rate."""
        if self.violations is None:
            return "n/a — fit reports no posterior uncertainty to gate on"
        rate = self.violations.global_rate
        if rate < 0.01:
            return "strong — almost no cell confidently contradicts its ordering"
        if rate < 0.05:
            return "adequate — a few confident violations to inspect"
        return "weak — many cells confidently contradict the fitted ordering"

    def __str__(self) -> str:
        kind = "binary" if self.binary else "continuous"
        lines = [
            f"IRT self-test — {self.model}, {kind} matrix "
            f"({self.n_subjects} subjects x {self.n_items} items, "
            f"{self.n_observed} observed cells)",
            "",
        ]
        if self.violations is None:
            lines.append(
                "  Confident violations: n/a (fit reports no posterior uncertainty)"
            )
        else:
            v = self.violations
            label = "graded g-tilde" if v.graded else "count g"
            lines.append(
                f"  Confident violations ({label}):  rate {v.global_rate:.4f}"
                f"  of  possible {v.possible_rate:.4f}"
                f"  ({v.n_possible}/{v.n_observed} cells have disjoint CIs)"
            )
            lines.append(
                f"    conditional rate (violations among possible): "
                f"{v.conditional_rate:.4f}"
            )
            worst_s = [(sid, val) for sid, val in self.worst_subjects() if val > 0]
            worst_i = [(iid, val) for iid, val in self.worst_items() if val > 0]
            if worst_s:
                shown = ", ".join(f"{sid}={val:.2f}" for sid, val in worst_s)
                lines.append(f"    worst subjects: {shown}")
            if worst_i:
                shown = ", ".join(f"{iid}={val:.2f}" for iid, val in worst_i)
                lines.append(f"    worst items:    {shown}")
            if not worst_s and not worst_i:
                lines.append(
                    "    none — no cell has confidently-disjoint CIs "
                    "contradicting its outcome"
                )
        lines.append("")
        lines.append(f"  Verdict: {self.verdict()}")
        return "\n".join(lines)


def self_test(
    summary: PosteriorSummary,
    response_matrix: jt.Float[npt.NDArray, "S N"],
    subject_ids: list[str],
    item_ids: list[str],
) -> SelfTestReport:
    """Score a fit's confident-violation rate against its own responses.

    Mirrors fit(response_matrix, subject_ids, item_ids): pass the *same*
    three arguments you gave fit. fit returns subjects sorted best-first,
    so summary.scores and posterior_predictive() are in a different row
    order than response_matrix; this function reindexes the matrix onto the
    summary's ordering by id, so the caller never has to.

    Args:
        summary: a fitted PosteriorSummary (any algorithm).
        response_matrix: the [S, N] matrix handed to fit, rows aligned with
            subject_ids and columns with item_ids. NaN marks missing.
        subject_ids: subject ids in response_matrix row order.
        item_ids: item ids in response_matrix column order.

    Returns:
        A SelfTestReport; print it for the human-readable block.
    """
    S, N = response_matrix.shape
    assert (len(subject_ids), len(item_ids)) == (S, N), (
        f"response_matrix shape {(S, N)} does not match "
        f"({len(subject_ids)}, {len(item_ids)}) ids"
    )

    # Reindex the matrix onto the summary's (best-first) subject order and its
    # item order, so every row/column lines up with the fitted parameters.
    row_of = {sid: i for i, sid in enumerate(subject_ids)}
    col_of = {iid: j for j, iid in enumerate(item_ids)}
    rows = [row_of[sid] for sid in summary.subject_ids]
    cols = [col_of[iid] for iid in summary.item_ids]
    aligned = response_matrix[np.ix_(rows, cols)]

    return SelfTestReport(
        model=type(summary).__name__,
        n_subjects=S,
        n_items=N,
        n_observed=int((~np.isnan(aligned)).sum()),
        binary=is_binary(aligned),
        violations=confident_violations(summary, aligned),
        subject_ids=list(summary.subject_ids),
        item_ids=list(summary.item_ids),
    )
