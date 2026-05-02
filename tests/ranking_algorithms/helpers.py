"""Shared helpers for ranking-algorithm tests.

The autouse Pyro-state-clearing fixture lives next door in
``conftest.py``; everything in this module is a plain function that
each per-algorithm test file imports by name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from hydra.utils import instantiate
from omegaconf import OmegaConf

import alpasim_metric
from alpasim_metric.ranking_algorithms import RankingAlgorithm

_RANKING_CFG_DIR = (
    Path(alpasim_metric.__file__).parent / "configs" / "ranking_algorithms"
)

# Defaults applied to every IRT instantiation: the YAML configs pin
# device="cuda", and the default log_every prints a Pyro/py-irt training
# table that clutters pytest output.
IRT_OVERRIDES: dict[str, Any] = {"device": "cpu", "log_every": 100000}


def build_algo(name: str, **overrides: Any) -> RankingAlgorithm:
    """Instantiate a ranking algorithm from its default YAML config.

    Loads ``configs/ranking_algorithms/<name>.yaml``, merges in the given
    overrides, and lets Hydra build the object via ``_target_``.
    """
    cfg = OmegaConf.load(_RANKING_CFG_DIR / f"{name}.yaml")
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    return instantiate(cfg)


def gt_theta_aligned(
    result_subject_ids: list[str], theta: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """Reorder ground-truth theta to match the algorithm's subject ordering.

    ``IRTSyntheticDataset`` emits ids of the form ``subject_<i>`` where
    ``<i>`` indexes the original theta vector, so we recover ground
    truth from the id directly.
    """
    idx = [int(sid.split("_")[1]) for sid in result_subject_ids]
    return theta[idx]


def toy_matrix() -> tuple[npt.NDArray[np.float32], list[str], list[str]]:
    """Tiny deterministic response matrix for exact AvgEpdms checks.

    Row means are 0.75, 0.50, 0.25 so the ranking is unambiguous.
    """
    rm = np.array(
        [
            [0.9, 0.8, 0.7, 0.6],
            [0.5, 0.4, 0.5, 0.6],
            [0.2, 0.1, 0.3, 0.4],
        ],
        dtype=np.float32,
    )
    return rm, ["a", "b", "c"], ["i0", "i1", "i2", "i3"]
