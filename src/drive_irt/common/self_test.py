"""Shared base for self-test reports across IRT classes.

Every self_test — a single fit's confident-violation check, an ensemble's
cross-seed stability check — returns a report that subclasses BaseSelfTestReport,
so callers get the same contract everywhere: str renders a readable block, and
verdict is a one-line summary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseSelfTestReport(ABC):
    """Common interface for self-test reports; str renders the readable block."""

    @abstractmethod
    def __str__(self) -> str: ...

    @abstractmethod
    def verdict(self) -> str:
        """One-line plain-language summary of the report."""
