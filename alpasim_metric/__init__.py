"""alpasim-metric: ranking autonomous driving submissions."""

from alpasim_metric.alpasim_metric import AlpasimMetric
from alpasim_metric.common.logging import setup_logging

setup_logging()

__all__ = ["AlpasimMetric"]
