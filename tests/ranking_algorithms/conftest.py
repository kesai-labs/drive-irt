"""Autouse Pyro state clearing for the ranking-algorithm test suite.

Every IRT-style test mutates Pyro's global param store; without
clearing between tests, params from a prior fit leak into later runs
and break the next test's structural assumptions. The fixture runs for
every test under ``tests/ranking_algorithms/`` thanks to ``autouse=True``.
"""

from __future__ import annotations

from collections.abc import Generator

import pyro
import pytest


@pytest.fixture(autouse=True)
def _clear_pyro_state() -> Generator[None, None, None]:
    pyro.clear_param_store()
    yield
    pyro.clear_param_store()
