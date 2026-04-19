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
        submission_ids: Ordered list of submission identifiers (best first).
        scores: Corresponding score for each submission (higher = better).
        item_params: Per-scene parameter dict, keys depend on the model.
            Always contains "difficulty". May contain "discrimination", etc.
        score_uncertainty: Posterior std of each score, aligned with ``scores``.
            ``None`` if the algorithm does not expose uncertainty.
        item_param_uncertainty: Per-scene uncertainty for each entry in
            ``item_params``. Keys must be a subset of ``item_params``'s keys.
            ``None`` if the algorithm does not expose uncertainty.
    """

    submission_ids: list[str]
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
        submission_ids: list[str],
        scene_tokens: list[str],
    ) -> RankingResult:
        """Fit the ranking model and return results sorted best-first.

        Args:
            response_matrix: Per-submission per-scene float32 scores.
            submission_ids: Submission directory names.
            scene_tokens: Scene token strings.

        Returns:
            Ranking with submissions ordered best-first.
        """
        ...
