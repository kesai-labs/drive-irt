"""Entry point: ``python -m alpasim_metric``."""

from __future__ import annotations

from pathlib import Path

import hydra
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from alpasim_metric.alpasim_metric import AlpasimMetric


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
        job_num = HydraConfig.get().job.num
        torch.cuda.set_device(job_num % n_gpus)

    ranking_algorithm = instantiate(cfg.ranking_algorithms)
    dataset = instantiate(cfg.datasets)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    metric = AlpasimMetric(
        ranking_algorithm=ranking_algorithm,
        dataset=dataset,
    )
    result = metric.rank()

    for rank, (sid, score) in enumerate(
        zip(result.submission_ids, result.scores), start=1
    ):
        print(f"{rank:3d}. {sid}  ({score:.4f})")

    # Save results to Hydra output directory (cwd)
    ranking_df = pd.DataFrame(
        {"submission_id": result.submission_ids, "score": result.scores}
    )
    ranking_df.to_csv(output_dir / "ranking.csv", index=False)

    item_df = pd.DataFrame(result.item_params)
    item_df.insert(0, "task_id", [str(t) for t in metric.dataset.task_ids])
    item_df.to_csv(output_dir / "item_params.csv", index=False)

    if hasattr(ranking_algorithm, "best_loss"):
        (output_dir / "loss.txt").write_text(f"{ranking_algorithm.best_loss:.6f}\n")


if __name__ == "__main__":
    main()
