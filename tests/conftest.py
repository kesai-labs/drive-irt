from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# Small, fast settings; the package defaults are tuned for convergence, not tests.
FAST = {"epochs": 300, "num_particles": 8, "device": "cpu"}


def synthetic(
    n_subjects: int = 30, n_items: int = 80, seed: int = 0, binary: bool = False
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Scores from a 1PL Beta model, with ground-truth abilities and difficulties."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-1.5, 1.5, n_subjects)
    b = rng.uniform(-1.5, 1.5, n_items)
    mu = 1.0 / (1.0 + np.exp(-(theta[:, None] - b[None, :])))
    if binary:
        values = (rng.random(mu.shape) < mu).astype(np.float32)
    else:
        values = np.clip(rng.beta(mu * 20, (1 - mu) * 20), 1e-6, 1 - 1e-6)
    subjects = [f"s{i}" for i in range(n_subjects)]
    items = [f"i{j}" for j in range(n_items)]
    return (
        pd.DataFrame(values, index=subjects, columns=items),
        pd.Series(theta, index=subjects),
        pd.Series(b, index=items),
    )


@pytest.fixture(scope="session")
def continuous():
    return synthetic()


@pytest.fixture(scope="session")
def binary():
    return synthetic(binary=True)
