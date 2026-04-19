"""Abstract base class for ranking datasets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import jaxtyping as jt
import numpy.typing as npt


class Dataset(ABC):
    """Base class for ranking datasets.

    Domain-neutral naming: each row of ``response_matrix`` is a subject (for
    NAVSIM, a submission) and each column is a task (for NAVSIM, a scene).
    Subclasses populate all four attributes inside :meth:`load`.

    Attributes:
        response_matrix: (S, T) float32 scores per (subject, task).
        subject_ids: Subject identifiers, length = S. Strings or ints.
        task_ids: Task identifiers, length = T. Strings or ints.
        metas_dict: Free-form dataset-specific extras. For synthetic
            datasets, expected to contain a ``"ground_truth"`` entry. For
            real-data datasets, typically empty or carries auxiliary
            metadata (team names, submission info, ego state, etc.).
    """

    response_matrix: jt.Float[npt.NDArray, "S T"] | None = None
    subject_ids: list[str] | list[int] | None = None
    task_ids: list[str] | list[int] | None = None
    metas_dict: dict[str, Any] | None = None

    @abstractmethod
    def load(self) -> None:
        """Populate ``response_matrix``, ``subject_ids``, ``task_ids``, and
        ``metas_dict``.
        """
        ...
