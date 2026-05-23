"""drive-irt: ranking autonomous driving submissions."""

import os

# Runtime type checking is opt-in. Set DRIVE_IRT_RUNTIME_TYPECHECK to a truthy
# value (1/true/yes/on) to auto-apply jaxtyped + beartype to every function,
# method and dataclass defined in this package.
if os.environ.get("DRIVE_IRT_RUNTIME_TYPECHECK", "false").lower() in {
    "1",
    "true",
    "yes",
    "on",
}:
    from jaxtyping import install_import_hook

    install_import_hook("drive_irt", "beartype.beartype")
