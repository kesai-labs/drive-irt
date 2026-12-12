"""Turn user input into a validated (values, subject_ids, item_ids) triple."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Matrix:
    """A validated response matrix. Rows are subjects, columns are items."""

    values: np.ndarray  # float32 [S, N], NaN = missing
    subject_ids: list[str]
    item_ids: list[str]

    @property
    def observed(self) -> np.ndarray:
        return ~np.isnan(self.values)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.values, index=self.subject_ids, columns=self.item_ids)


def as_matrix(
    scores: pd.DataFrame | np.ndarray,
    *,
    binary: bool = False,
    n_params_per_item: int = 1,
) -> Matrix:
    """Validate scores and return them as a Matrix.

    Args:
        scores: A DataFrame (index = subjects, columns = items) or a 2-D array,
            whose ids become "0", "1", .... Values in [0, 1]; NaN = missing.
        binary: Require every observed value to be exactly 0 or 1.
        n_params_per_item: Model parameters per item, used to reject fits with
            fewer observed cells than parameters.

    Returns:
        The values as a float array with the subject and item ids.

    Raises:
        ValueError: on a malformed matrix (see the messages).
    """
    if isinstance(scores, pd.DataFrame):
        subject_ids = [str(x) for x in scores.index]
        item_ids = [str(x) for x in scores.columns]
        try:
            values = scores.to_numpy(dtype=np.float32)
        except (TypeError, ValueError) as e:
            raise ValueError("scores must be numeric") from e
    else:
        values = np.asarray(scores, dtype=np.float32)
        if values.ndim != 2:
            raise ValueError(f"scores must be 2-D, got shape {values.shape}")
        subject_ids = [str(i) for i in range(values.shape[0])]
        item_ids = [str(j) for j in range(values.shape[1])]

    for name, ids in (("subject", subject_ids), ("item", item_ids)):
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name} ids must be unique")

    observed = ~np.isnan(values)
    seen = values[observed]
    if binary:
        if not np.isin(seen, (0.0, 1.0)).all():
            raise ValueError(
                "BinaryIRT needs scores that are 0, 1, or NaN; threshold "
                "continuous scores first (e.g. (df >= 0.7).astype(float)) or "
                "use BetaIRT"
            )
    elif not ((seen >= 0.0) & (seen <= 1.0)).all():
        raise ValueError("scores must lie in [0, 1] or be NaN")
    if not observed.any(axis=1).all():
        raise ValueError("every subject (row) needs at least one observed score")
    if not observed.any(axis=0).all():
        raise ValueError("every item (column) needs at least one observed score")
    S, N = values.shape
    n_params = S + n_params_per_item * N
    if observed.sum() < n_params:
        raise ValueError(
            f"too few observed scores ({int(observed.sum())}) for the model's "
            f"{n_params} parameters; add data or use the 1pl model"
        )
    return Matrix(values, subject_ids, item_ids)
