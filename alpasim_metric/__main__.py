"""Entry point: ``python -m alpasim_metric``."""

from __future__ import annotations

from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from alpasim_metric.alpasim_metric import AlpasimMetric
from alpasim_metric.common.logging import setup_logging

setup_logging()


@hydra.main(
    config_path="configs",
    config_name="config",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """Load a dataset, rank subjects, and print results."""
    # Round-robin default CUDA device for multirun jobs so parallel workers
    # spread across all visible GPUs instead of all hitting cuda:0. py-irt only
    # accepts "cuda" (not "cuda:N"), so we route via torch's default device.
    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        job_num = OmegaConf.select(HydraConfig.get(), "job.num", default=0)
        torch.cuda.set_device(job_num % n_gpus)

    ranking_algorithm = instantiate(cfg.ranking_algorithms)
    dataset = instantiate(cfg.datasets)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    metric = AlpasimMetric(
        ranking_algorithm=ranking_algorithm,
        dataset=dataset,
    )
    result = metric.rank()

    has_score_unc = result.score_uncertainty is not None
    for rank, (sid, score) in enumerate(
        zip(result.subject_ids, result.scores), start=1
    ):
        if has_score_unc:
            unc = result.score_uncertainty[rank - 1]  # type: ignore[index]
            print(f"{rank:3d}. {sid}  ({score:.4f} ± {unc:.4f})")
        else:
            print(f"{rank:3d}. {sid}  ({score:.4f})")

    result.save(output_dir)

    if hasattr(ranking_algorithm, "best_loss"):
        (output_dir / "loss.txt").write_text(f"{ranking_algorithm.best_loss:.6f}\n")


if __name__ == "__main__":
    main()
