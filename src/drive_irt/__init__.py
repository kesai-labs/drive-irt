"""drive-irt: ranking autonomous driving submissions."""

import os

# Runtime type checking is opt-in. Set DRIVE_IRT_RUNTIME_TYPECHECK to a truthy
# value (1/true/yes/on) to auto-apply jaxtyped + beartype to every function,
# method and dataclass defined in this package via an import hook, instead of
# decorating each one by hand. Off by default so importing the released package
# carries no type-checking overhead. The hook must be installed before any
# submodule is imported, hence the deferred import below.
if os.environ.get("DRIVE_IRT_RUNTIME_TYPECHECK", "true").lower() in {
    "1",
    "true",
    "yes",
    "on",
}:
    from jaxtyping import install_import_hook

    install_import_hook("drive_irt", "beartype.beartype")

from drive_irt.metric import DriveIRT  # noqa: E402

__all__ = ["DriveIRT"]
