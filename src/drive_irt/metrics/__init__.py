"""Confident-violation goodness-of-fit for fitted IRT models.

An in-sample check: a cell counts as a confident violation only when the 95%
CIs on ability and difficulty are disjoint and the response contradicts the
implied ordering. The rate is shared across algorithms (it needs only the
posterior CIs and posterior_predictive), so it lives here rather than per class;
PosteriorSummary.self_test forwards to it.
"""

from __future__ import annotations

from drive_irt.common.self_test import BaseSelfTestReport
from drive_irt.metrics.goodness_of_fit import (
    ConfidentViolations,
    confident_violations,
    is_binary,
)
from drive_irt.metrics.self_test import SelfTestReport, self_test

__all__ = [
    "BaseSelfTestReport",
    "ConfidentViolations",
    "SelfTestReport",
    "confident_violations",
    "is_binary",
    "self_test",
]
