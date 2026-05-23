"""Suite-wide pytest setup.

Force runtime type checking on for the whole test suite so the jaxtyping
shape checks and beartype type checks actually run against every call into
drive_irt. The import hook installs at import time, so the env var must be
set before drive_irt is first imported -- hence this root conftest, which
pytest loads before any test module. Subprocess CLI tests inherit the env
var, so they type-check too.
"""

from __future__ import annotations

import os

os.environ["DRIVE_IRT_RUNTIME_TYPECHECK"] = "true"
