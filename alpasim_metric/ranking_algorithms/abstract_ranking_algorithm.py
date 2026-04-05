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
    """

    submission_ids: list[str]
    scores: jt.Float[npt.NDArray, " S"]
    item_params: dict[str, jt.Float[npt.NDArray, " N"]]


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
            response_matrix: Shape (n_submissions, n_scenes), float32 scores.
            submission_ids: Length-N list of submission directory names.
            scene_tokens: Length-M list of scene token strings.

        Returns:
            Ranking result with submissions ordered best-first.
        """
        ...
