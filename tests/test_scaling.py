"""Tests for drive_irt.common.scaling (affine gauge alignment)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drive_irt.common.scaling import (
    align_to_reference,
    anchor_affine,
    apply_affine,
    fit_affine,
)


def test_fit_affine_recovers_known_line():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = 2.0 * x + 3.0
    a, b = fit_affine(x, y)
    assert a == pytest.approx(2.0)
    assert b == pytest.approx(3.0)


def test_anchor_affine_maps_endpoints_exactly():
    a, b = anchor_affine(
        theta_low=-1.0, theta_high=2.0, elo_low=1000.0, elo_high=1600.0
    )
    assert a * (-1.0) + b == pytest.approx(1000.0)
    assert a * 2.0 + b == pytest.approx(1600.0)


def test_apply_affine_is_elementwise():
    out = apply_affine(np.array([0.0, 1.0, 2.0]), (2.0, 3.0))
    np.testing.assert_allclose(out, [3.0, 5.0, 7.0])


def test_align_to_reference_identity_default_keeps_reference_scale():
    # frames[0] is the reference; with the identity default it stays put and a
    # frame that is an exact affine of it is mapped back onto its raw scale.
    ref = pd.DataFrame({"id": ["a", "b", "c"], "value": [-1.0, 0.0, 1.0]})
    other = pd.DataFrame({"id": ["a", "b", "c"], "value": [1.0, 3.0, 5.0]})  # 2x+3
    affines = align_to_reference([ref, other], id_col="id", value_col="value")
    assert affines[0] == (1.0, 0.0)
    a1, b1 = affines[1]
    # Inverting y = 2x + 3 gives x = 0.5 y - 1.5.
    assert a1 == pytest.approx(0.5)
    assert b1 == pytest.approx(-1.5)
    np.testing.assert_allclose(
        apply_affine(other["value"].to_numpy(), (a1, b1)),
        ref["value"].to_numpy(),
        atol=1e-6,
    )


def test_align_to_reference_honours_reference_affine():
    # A non-identity reference affine (e.g. an Elo anchor) is applied to the
    # reference and everything aligns onto that scaled reference.
    ref = pd.DataFrame({"id": ["a", "b"], "value": [0.0, 1.0]})
    other = pd.DataFrame({"id": ["a", "b"], "value": [0.0, 1.0]})
    affines = align_to_reference(
        [ref, other], id_col="id", value_col="value", reference_affine=(10.0, 5.0)
    )
    assert affines[0] == (10.0, 5.0)
    a1, b1 = affines[1]
    np.testing.assert_allclose(
        apply_affine(other["value"].to_numpy(), (a1, b1)), [5.0, 15.0], atol=1e-6
    )


def test_align_to_reference_too_few_common_ids_raises():
    ref = pd.DataFrame({"id": ["a", "b"], "value": [0.0, 1.0]})
    other = pd.DataFrame({"id": ["a", "z"], "value": [0.5, 2.0]})
    with pytest.raises(ValueError, match="fewer than 2 ids in common"):
        align_to_reference([ref, other], id_col="id", value_col="value")
