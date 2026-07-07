"""Tests for ``drive_irt.metrics`` confident-violation self-test."""

from __future__ import annotations

import numpy as np

from drive_irt.irt import Average, PLIrt
from drive_irt.irt.pl_irt import PlIrtPosteriorSummary
from drive_irt.metrics import confident_violations, is_binary


def _binary_matrix() -> tuple[np.ndarray, list[str], list[str]]:
    # 4 subjects x 5 items, a clean easy->hard gradient so a 1PL fit is good.
    rm = np.array(
        [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    subjects = [f"s{i}" for i in range(4)]
    items = [f"i{j}" for j in range(5)]
    return rm, subjects, items


class TestIsBinary:
    def test_detects_binary_and_continuous(self) -> None:
        assert is_binary(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32))
        assert not is_binary(np.array([[0.0, 0.4], [1.0, 0.7]], dtype=np.float32))
        # NaN cells are ignored by the binary check.
        assert is_binary(np.array([[0.0, np.nan], [1.0, 1.0]], dtype=np.float32))


class TestConfidentViolations:
    """The disjoint-CI gate and its binary / continuous forms."""

    def test_returns_none_without_uncertainty(self) -> None:
        # Average carries no posterior spread, so the gate is undefined.
        rm, subjects, items = _binary_matrix()
        summary = Average().fit(rm, subjects, items)
        assert confident_violations(summary, rm) is None

    def test_flags_a_confident_contradiction(self) -> None:
        # One subject far above one item (disjoint CIs) yet fails it -> a hit.
        summary = PlIrtPosteriorSummary(
            subject_ids=["hi", "lo"],
            scores=np.array([5.0, -5.0], dtype=np.float32),
            item_ids=["easy"],
            difficulties=np.array([-5.0], dtype=np.float32),
            score_uncertainty=np.array([0.1, 0.1], dtype=np.float32),
            difficulty_uncertainty=np.array([0.1], dtype=np.float32),
        )
        # "hi" is confidently above "easy" but the outcome says it failed (0).
        obs = np.array([[0.0], [1.0]], dtype=np.float32)
        v = confident_violations(summary, obs)
        assert v is not None
        assert not v.graded
        assert v.cells[0, 0] == 1.0  # hi/easy is the confident violation
        assert v.cells[1, 0] == 0.0
        assert v.global_rate == 0.5
        # Only hi/easy has disjoint CIs; lo/easy have equal means -> overlap.
        assert v.n_possible == 1
        assert v.possible_rate == 0.5
        # The one possible cell is violated -> conditional rate 1.0.
        assert v.conditional_rate == 1.0
        assert v.global_rate <= v.possible_rate

    def test_graded_form_on_continuous_matrix(self) -> None:
        # Continuous outcome -> graded g-tilde scaled by the gap to the mean.
        summary = PlIrtPosteriorSummary(
            subject_ids=["hi", "lo"],
            scores=np.array([5.0, -5.0], dtype=np.float32),
            item_ids=["easy"],
            difficulties=np.array([-5.0], dtype=np.float32),
            score_uncertainty=np.array([0.1, 0.1], dtype=np.float32),
            difficulty_uncertainty=np.array([0.1], dtype=np.float32),
        )
        # PlIrt predictive p_hat = sigmoid(theta - beta); for "hi" (theta-beta=10)
        # p_hat ~= 1, so an observed 0.3 undershoots by ~0.7 -> graded hit.
        obs = np.array([[0.3], [0.9]], dtype=np.float32)
        v = confident_violations(summary, obs)
        assert v is not None
        assert v.graded
        assert 0.6 < v.cells[0, 0] < 0.75  # ~0.7 undershoot
        assert v.cells[1, 0] == 0.0

    def test_no_violation_when_cis_overlap(self) -> None:
        # Same means but huge uncertainty -> CIs overlap -> gate never fires.
        summary = PlIrtPosteriorSummary(
            subject_ids=["hi", "lo"],
            scores=np.array([5.0, -5.0], dtype=np.float32),
            item_ids=["easy"],
            difficulties=np.array([-5.0], dtype=np.float32),
            score_uncertainty=np.array([100.0, 100.0], dtype=np.float32),
            difficulty_uncertainty=np.array([100.0], dtype=np.float32),
        )
        obs = np.array([[0.0], [1.0]], dtype=np.float32)
        v = confident_violations(summary, obs)
        assert v is not None
        assert v.cells.sum() == 0.0


class TestSelfTestEndToEnd:
    """self_test on real fits, including the best-first reindex."""

    def test_binary_fit_reports_low_violation_rate(self) -> None:
        rm, subjects, items = _binary_matrix()
        summary = PLIrt(epochs=300, log_every=10000, device="cpu").fit(
            rm, subjects, items
        )
        report = summary.self_test(rm, subjects, items)
        assert report.binary
        assert report.n_subjects == 4
        assert report.n_observed == 20
        # A clean gradient has no confident contradictions.
        assert report.violation_rate < 0.05
        # __str__ renders without error and mentions the verdict.
        assert "Verdict" in str(report)

    def test_average_reports_nan_rate(self) -> None:
        # No posterior uncertainty -> gate undefined -> NaN rate, n/a verdict.
        rm, subjects, items = _binary_matrix()
        report = Average().fit(rm, subjects, items).self_test(rm, subjects, items)
        assert report.violations is None
        assert np.isnan(report.violation_rate)
        assert "n/a" in str(report)

    def test_shuffled_input_order_is_invariant(self) -> None:
        rm, subjects, items = _binary_matrix()
        base = (
            PLIrt(epochs=200, log_every=10000, device="cpu", seed=0)
            .fit(rm, subjects, items)
            .self_test(rm, subjects, items)
        )
        # Permute the rows of the raw matrix and its ids together; the fit and
        # its self-test should be identical up to fit noise -> same rate.
        perm = [2, 0, 3, 1]
        rm_p = rm[perm]
        subj_p = [subjects[i] for i in perm]
        shuffled = (
            PLIrt(epochs=200, log_every=10000, device="cpu", seed=0)
            .fit(rm_p, subj_p, items)
            .self_test(rm_p, subj_p, items)
        )
        assert np.isclose(base.violation_rate, shuffled.violation_rate)
