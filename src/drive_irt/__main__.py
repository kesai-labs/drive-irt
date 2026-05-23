"""Entry point: python -m drive_irt."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from drive_irt.common.logging import setup_logging

setup_logging()
log = logging.getLogger(__name__)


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
    # Gated on the algorithm asking for cuda: otherwise touching torch.cuda
    # here would create a 400+ MiB context on every visible GPU for CPU-only
    # runs (and joblib multirun would blow up GPU memory accordingly).
    algo_device = str(OmegaConf.select(cfg, "irt.device", default=""))
    if algo_device.startswith("cuda") and torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        job_num = OmegaConf.select(HydraConfig.get(), "job.num", default=0)
        torch.cuda.set_device(job_num % n_gpus)

    irt = instantiate(cfg.irt)
    dataset = instantiate(cfg.datasets)
    dataset.load()
    output_dir = Path(HydraConfig.get().runtime.output_dir)

    log.info(f"Fitting with {type(irt).__name__}")
    fit_start = time.perf_counter()
    result = irt.fit(
        dataset.response_matrix,
        dataset.subject_ids,
        dataset.item_ids,
    )
    walltime_s = time.perf_counter() - fit_start

    for rank, (sid, score) in enumerate(
        zip(result.subject_ids, result.scores), start=1
    ):
        if result.score_uncertainty is not None:
            unc = result.score_uncertainty[rank - 1]  # type: ignore[index]
            print(f"{rank:3d}. {sid}  ({score:.4f} ± {unc:.4f})")
        else:
            print(f"{rank:3d}. {sid}  ({score:.4f})")

    # The result subclass owns persistence: ranking.csv + item_params.csv
    # for every algorithm, plus algo-specific extras (loss.txt, phi.txt,
    # gamma.txt, pi0.csv, pi1.csv) for the IRT family.
    result.save(output_dir)
    (output_dir / "walltime.txt").write_text(f"{walltime_s:.6f}\n")


if __name__ == "__main__":
    main()
