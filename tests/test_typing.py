"""Confirms runtime type checking is active during the test suite.

The root conftest sets DRIVE_IRT_RUNTIME_TYPECHECK=true, which installs the
jaxtyping + beartype import hook over drive_irt. If that wiring ever
silently breaks, the bad calls below would stop raising -- and every other
test would keep passing while validating no types at all. These tests fail
loudly in that case.
"""

from __future__ import annotations

import numpy as np
import pytest
from jaxtyping import TypeCheckError

from drive_irt.irt import Average


def test_wrong_array_dtype_is_rejected() -> None:
    # response_matrix is annotated jt.Float[...]; an int array violates the
    # jaxtyping dtype check.
    bad = np.ones((2, 2), dtype=np.int64)
    with pytest.raises(TypeCheckError):
        Average(seed=0).fit(bad, ["a", "b"], ["i", "j"])


def test_wrong_scalar_type_is_rejected() -> None:
    # seed is annotated int; a str violates the beartype check.
    with pytest.raises(TypeCheckError):
        Average(seed="not-an-int")
