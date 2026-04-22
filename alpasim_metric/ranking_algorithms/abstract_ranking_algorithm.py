"""Abstract base class for ranking algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import jaxtyping as jt
import numpy.typing as npt
from beartype import beartype


@jt.jaxtyped(typechecker=beartype)
@dataclass
class RankingResult:
    """Output of a ranking algorithm.

    Attributes:
        subject_ids: Ordered list of subject identifiers (best first).
        scores: Corresponding score for each subject (higher = better).
        item_params: Per-item parameter dict, keys depend on the model.
            Always contains "difficulty". May contain "discrimination", etc.
        score_uncertainty: Posterior std of each score, aligned with ``scores``.
            ``None`` if the algorithm does not expose uncertainty.
        item_param_uncertainty: Per-item uncertainty for each entry in
            ``item_params``. Keys must be a subset of ``item_params``'s keys.
            ``None`` if the algorithm does not expose uncertainty.
    """

    subject_ids: list[str]
    scores: jt.Float[npt.NDArray, " S"]
    item_params: dict[str, jt.Float[npt.NDArray, " N"]]
    score_uncertainty: jt.Float[npt.NDArray, " S"] | None = None
    item_param_uncertainty: dict[str, jt.Float[npt.NDArray, " N"]] | None = None


class RankingAlgorithm(ABC):
    """Base class that all ranking algorithms must subclass."""

    @abstractmethod
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> RankingResult:
        """Fit the ranking model and return results sorted best-first.

        Args:
            response_matrix: Per-subject per-item float32 scores.
            subject_ids: Subject identifiers.
            item_ids: Item identifiers.

        Returns:
            Ranking with subjects ordered best-first.
        """
        ...
