"""Abstract base class for ranking algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd
from beartype import beartype


@jt.jaxtyped(typechecker=beartype)
@dataclass
class RankingResult:
    """Output of a ranking algorithm.

    Holds ability estimates for ``S`` subjects (sorted best-first) and fitted
    difficulty for ``N`` items (in the order passed to
    :meth:`RankingAlgorithm.fit`). Optional ``*_uncertainty`` fields carry
    posterior std when the algorithm exposes it; otherwise ``None``. Use
    :meth:`save` / :meth:`load` to round-trip through a directory of CSVs.

    Attributes:
        subject_ids: Subject identifiers, sorted best-first.
        scores: Ability estimate per subject; higher = better. Aligned with
            ``subject_ids``.
        item_ids: Item identifiers, in caller-provided order.
        difficulties: Difficulty per item; higher = harder. Aligned with
            ``item_ids``.
        score_uncertainty: Posterior std of ``scores``, or ``None``.
        difficulty_uncertainty: Posterior std of ``difficulties``, or ``None``.
    """

    subject_ids: list[str]
    scores: jt.Float[npt.NDArray, " S"]
    item_ids: list[str]
    difficulties: jt.Float[npt.NDArray, " N"]
    score_uncertainty: jt.Float[npt.NDArray, " S"] | None = None
    difficulty_uncertainty: jt.Float[npt.NDArray, " N"] | None = None

    def save(self, directory: Path) -> None:
        """Write the result to ``ranking.csv`` and ``item_params.csv``.

        ``score_uncertainty`` and ``difficulty_uncertainty`` are written as
        ``score_std`` / ``difficulty_std`` columns when present, and omitted
        when ``None``.

        Args:
            directory: Output directory; created if it does not exist.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        ranking_cols: dict[str, object] = {
            "subject_id": self.subject_ids,
            "score": self.scores,
        }
        if self.score_uncertainty is not None:
            ranking_cols["score_std"] = self.score_uncertainty
        pd.DataFrame(ranking_cols).to_csv(directory / "ranking.csv", index=False)

        item_cols: dict[str, object] = {
            "item_id": self.item_ids,
            "difficulty": self.difficulties,
        }
        if self.difficulty_uncertainty is not None:
            item_cols["difficulty_std"] = self.difficulty_uncertainty
        pd.DataFrame(item_cols).to_csv(directory / "item_params.csv", index=False)

    @classmethod
    def load(cls, directory: Path) -> RankingResult:
        """Reconstruct a :class:`RankingResult` from files written by :meth:`save`.

        Args:
            directory: Directory containing ``ranking.csv`` and
                ``item_params.csv``.

        Returns:
            The reconstructed ranking result. Uncertainty fields are populated
            when the corresponding ``*_std`` columns exist, and ``None``
            otherwise.
        """
        directory = Path(directory)
        ranking_df = pd.read_csv(directory / "ranking.csv")
        item_df = pd.read_csv(directory / "item_params.csv")

        return cls(
            subject_ids=ranking_df["subject_id"].astype(str).tolist(),
            scores=ranking_df["score"].to_numpy(dtype=np.float32),
            item_ids=item_df["item_id"].astype(str).tolist(),
            difficulties=item_df["difficulty"].to_numpy(dtype=np.float32),
            score_uncertainty=(
                ranking_df["score_std"].to_numpy(dtype=np.float32)
                if "score_std" in ranking_df.columns
                else None
            ),
            difficulty_uncertainty=(
                item_df["difficulty_std"].to_numpy(dtype=np.float32)
                if "difficulty_std" in item_df.columns
                else None
            ),
        )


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
