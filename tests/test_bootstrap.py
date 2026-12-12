from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drive_irt import BinaryIRT, Bootstrap
from drive_irt.bootstrap import _align

QUICK = {"epochs": 60, "num_particles": 4, "device": "cpu"}


def test_bootstrap_replaces_only_the_two_stds(binary):
    scores, _, _ = binary
    model = BinaryIRT("1pl", **QUICK)
    full = model.fit(scores)
    boot = Bootstrap(model, n_boot=5).fit(scores)
    pd.testing.assert_series_equal(boot.subjects["score"], full.subjects["score"])
    pd.testing.assert_series_equal(boot.items["difficulty"], full.items["difficulty"])
    assert (boot.subjects["score_std"] > 0).all()
    assert (boot.items["difficulty_std"] > 0).all()
    assert not np.allclose(boot.subjects["score_std"], full.subjects["score_std"])


def test_align_does_not_shrink():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(size=200))
    noisy = 3.0 * (ref + rng.normal(scale=0.5, size=200)) + 7.0
    aligned = _align(noisy, ref)
    # Least squares would give the aligned values a smaller spread than ref.
    assert aligned.std() == pytest.approx(ref.std())
    assert aligned.mean() == pytest.approx(ref.mean())


def test_bootstrap_validation():
    with pytest.raises(ValueError, match="n_boot"):
        Bootstrap(BinaryIRT("1pl"), n_boot=1)


def test_bootstrap_gives_up_on_too_sparse_data():
    scores = pd.DataFrame(
        [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]],
        index=list("abc"),
        columns=list("xyz"),
    )

    class _OnlyFull(BinaryIRT):
        """Fits the full data, rejects every resample."""

        def fit(self, s):
            if any("#" in str(x) for x in (*s.index, *s.columns)):
                raise ValueError("resample rejected")
            return super().fit(s)

    with pytest.raises(RuntimeError, match="too sparse"):
        Bootstrap(_OnlyFull("1pl", **QUICK), n_boot=3, max_tries=2).fit(scores)
