"""Abstract base class for ranking datasets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import jaxtyping as jt
import numpy.typing as npt


class Dataset(ABC):
    """Base class for ranking datasets."""

    @property
    @abstractmethod
    def response_matrix(self) -> jt.Float[npt.NDArray, "S N"]:
        """The (S, N) subject-by-item response matrix."""
        ...

    @property
    @abstractmethod
    def subject_ids(self) -> list[str] | list[int]:
        """Length-S list of subject identifiers."""
        ...

    @property
    @abstractmethod
    def item_ids(self) -> list[str] | list[int]:
        """Length-N list of item identifiers."""
        ...

    @property
    @abstractmethod
    def metas_dict(self) -> dict[str, Any]:
        """Free-form per-dataset metadata."""
        ...

    @abstractmethod
    def load(self) -> None:
        """Populate the internal state backing the dataset properties."""
        ...
