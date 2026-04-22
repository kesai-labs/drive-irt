"""Abstract base class for ranking datasets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import jaxtyping as jt
import numpy.typing as npt


class Dataset(ABC):
    """Base class for ranking datasets.

    Domain-neutral naming: each row of ``response_matrix`` is a subject (for
    NAVSIM, a submission) and each column is an item (for NAVSIM, a scene).
    Subclasses populate all four attributes inside :meth:`load`.

    Attributes:
        response_matrix: (S, N) float32 scores per (subject, item).
        subject_ids: Subject identifiers, length = S. Strings or ints.
        item_ids: Item identifiers, length = N. Strings or ints.
        metas_dict: Free-form dataset-specific extras. For synthetic
            datasets, expected to contain a ``"ground_truth"`` entry. For
            real-data datasets, typically empty or carries auxiliary
            metadata (team names, submission info, ego state, etc.).
    """

    response_matrix: jt.Float[npt.NDArray, "S N"] | None = None
    subject_ids: list[str] | list[int] | None = None
    item_ids: list[str] | list[int] | None = None
    metas_dict: dict[str, Any] | None = None

    @abstractmethod
    def load(self) -> None:
        """Populate ``response_matrix``, ``subject_ids``, ``item_ids``, and
        ``metas_dict``.
        """
        ...
