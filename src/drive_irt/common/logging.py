"""Centralized logging configuration for drive_irt."""

import logging
import sys


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the root logger for the drive_irt package.

    Args:
        level: Logging level threshold.
    """
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)

    root = logging.getLogger("drive_irt")
    root.setLevel(level)
    root.addHandler(handler)
    root.propagate = False
