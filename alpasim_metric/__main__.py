"""Entry point: ``python -m alpasim_metric``."""

from __future__ import annotations

from pathlib import Path

import hydra
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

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
        zip(result.submission_ids, result.scores), start=1
    ):
        if has_score_unc:
            unc = result.score_uncertainty[rank - 1]  # type: ignore[index]
            print(f"{rank:3d}. {sid}  ({score:.4f} ± {unc:.4f})")
        else:
            print(f"{rank:3d}. {sid}  ({score:.4f})")

    # Save results to Hydra output directory (cwd)
    ranking_cols: dict[str, object] = {
        "submission_id": result.submission_ids,
        "score": result.scores,
    }
    if has_score_unc:
        ranking_cols["score_std"] = result.score_uncertainty
    ranking_df = pd.DataFrame(ranking_cols)
    ranking_df.to_csv(output_dir / "ranking.csv", index=False)

    item_cols: dict[str, object] = dict(result.item_params)
    if result.item_param_uncertainty is not None:
        for key, std in result.item_param_uncertainty.items():
            item_cols[f"{key}_std"] = std
    item_df = pd.DataFrame(item_cols)
    item_df.insert(0, "task_id", [str(t) for t in metric.dataset.task_ids])
    item_df.to_csv(output_dir / "item_params.csv", index=False)

    if hasattr(ranking_algorithm, "best_loss"):
        (output_dir / "loss.txt").write_text(f"{ranking_algorithm.best_loss:.6f}\n")


if __name__ == "__main__":
    main()
