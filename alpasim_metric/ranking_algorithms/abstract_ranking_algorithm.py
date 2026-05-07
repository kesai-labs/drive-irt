"""Abstract base class for ranking algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd
from beartype import beartype


@jt.jaxtyped(typechecker=beartype)
@dataclass
class RankingResult:
    """Output of a ranking algorithm.

    Holds ability estimates for S subjects (sorted best-first) and
    fitted difficulty for N items (in the order passed to
    RankingAlgorithm.fit). The two *_uncertainty fields carry posterior
    std when the algorithm exposes it, and are None otherwise. Use
    save / load to round-trip through a directory of CSVs.

    Attributes:
        subject_ids: Subject identifiers, sorted best-first.
        scores: Ability estimate per subject; higher = better. Aligned
            with subject_ids.
        item_ids: Item identifiers, in caller-provided order.
        difficulties: Difficulty per item; higher = harder. Aligned with
            item_ids.
        score_uncertainty: Posterior std of scores, or None.
        difficulty_uncertainty: Posterior std of difficulties, or None.
        discriminations: Per-item discrimination (slope) for 2PL-style
            models. None for algorithms that do not estimate it.
            Aligned with item_ids.
        discrimination_uncertainty: Posterior std of discriminations,
            or None.
        best_loss: Negative log-likelihood at the fitted point estimates.
            Set by IRT-family fits; None for closed-form baselines.
            Persisted as ``loss.txt``.

    Subclasses (one per IRT-family algorithm) extend ``save`` / ``load``
    to round-trip extra posterior parameters (phi, gamma, pi0, pi1, ...)
    that do not fit on the common subject / item grid. The base
    ``load`` classmethod uses ``cls(**cls._base_kwargs(directory))`` so
    a subclass that overrides ``_base_kwargs`` to add its extras gets
    typed loading for free.
    """

    subject_ids: list[str]
    scores: jt.Float[npt.NDArray, " S"]
    item_ids: list[str]
    difficulties: jt.Float[npt.NDArray, " N"]
    score_uncertainty: jt.Float[npt.NDArray, " S"] | None = None
    difficulty_uncertainty: jt.Float[npt.NDArray, " N"] | None = None
    discriminations: jt.Float[npt.NDArray, " N"] | None = None
    discrimination_uncertainty: jt.Float[npt.NDArray, " N"] | None = None
    best_loss: float | None = None

    def save(self, directory: Path) -> None:
        """Write the result to ranking.csv, item_params.csv, loss.txt.

        Subject scores go to ranking.csv, item difficulties to
        item_params.csv. Uncertainty arrays, when present, are written
        as score_std / difficulty_std columns; when None, those columns
        are omitted. ``best_loss``, when set, is written as ``loss.txt``.
        """
        # Create the output directory (and any missing parents) so the
        # caller can pass a fresh path.
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        # Subject ranking: subject_id, score, optional score_std.
        ranking_cols: dict[str, object] = {
            "subject_id": self.subject_ids,
            "score": self.scores,
        }
        if self.score_uncertainty is not None:
            ranking_cols["score_std"] = self.score_uncertainty
        pd.DataFrame(ranking_cols).to_csv(directory / "ranking.csv", index=False)

        # Item parameters: item_id, difficulty, and optional std /
        # discrimination columns. Discrimination is only present for 2PL-
        # style algorithms; absence means a 1PL-equivalent slope of 1.
        item_cols: dict[str, object] = {
            "item_id": self.item_ids,
            "difficulty": self.difficulties,
        }
        if self.difficulty_uncertainty is not None:
            item_cols["difficulty_std"] = self.difficulty_uncertainty
        if self.discriminations is not None:
            item_cols["discrimination"] = self.discriminations
        if self.discrimination_uncertainty is not None:
            item_cols["discrimination_std"] = self.discrimination_uncertainty
        pd.DataFrame(item_cols).to_csv(directory / "item_params.csv", index=False)

        if self.best_loss is not None:
            (directory / "loss.txt").write_text(f"{self.best_loss:.6f}\n")

    @classmethod
    def _base_kwargs(cls, directory: Path) -> dict[str, Any]:
        """Read the common files (ranking.csv, item_params.csv, loss.txt).

        Returned dict can be passed straight to ``cls(**kwargs)``.
        Subclasses override and call ``super()._base_kwargs(directory)``
        to extend with their own extras (phi, gamma, pi0, pi1, ...).
        """
        directory = Path(directory)
        ranking_df = pd.read_csv(directory / "ranking.csv")
        item_df = pd.read_csv(directory / "item_params.csv")

        # IDs are coerced to str so a CSV that wrote integer-looking
        # IDs (e.g. "42") still loads as the string "42", matching what
        # fit() received from AlpasimMetric.rank().
        loss_path = directory / "loss.txt"
        return {
            "subject_ids": ranking_df["subject_id"].astype(str).tolist(),
            "scores": ranking_df["score"].to_numpy(dtype=np.float32),
            "item_ids": item_df["item_id"].astype(str).tolist(),
            "difficulties": item_df["difficulty"].to_numpy(dtype=np.float32),
            "score_uncertainty": (
                ranking_df["score_std"].to_numpy(dtype=np.float32)
                if "score_std" in ranking_df.columns
                else None
            ),
            "difficulty_uncertainty": (
                item_df["difficulty_std"].to_numpy(dtype=np.float32)
                if "difficulty_std" in item_df.columns
                else None
            ),
            "discriminations": (
                item_df["discrimination"].to_numpy(dtype=np.float32)
                if "discrimination" in item_df.columns
                else None
            ),
            "discrimination_uncertainty": (
                item_df["discrimination_std"].to_numpy(dtype=np.float32)
                if "discrimination_std" in item_df.columns
                else None
            ),
            "best_loss": (
                float(loss_path.read_text().strip()) if loss_path.exists() else None
            ),
        }

    @classmethod
    def load(cls, directory: Path) -> RankingResult:
        """Reconstruct a RankingResult from the files written by save().

        Subclass-aware: ``BetaIrtResult.load(dir)`` returns a typed
        ``BetaIrtResult`` with phi populated, etc., because each subclass
        extends ``_base_kwargs``.
        """
        return cls(**cls._base_kwargs(directory))


class RankingAlgorithm(ABC):
    """Base class that all ranking algorithms must subclass.

    Subclasses set ``RESULT_CLS`` to the matching ``RankingResult``
    subclass that ``fit`` returns. Callers that load runs without
    knowing the algo's concrete result class (e.g. multi-algo
    diagnostics notebooks) can dispatch via ``algo_cls.RESULT_CLS.load``.
    """

    RESULT_CLS: ClassVar[type[RankingResult]] = RankingResult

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
