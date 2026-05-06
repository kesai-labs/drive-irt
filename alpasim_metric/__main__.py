"""Entry point: python -m alpasim_metric."""

from __future__ import annotations

import time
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
    # Gated on the algorithm asking for cuda: otherwise touching torch.cuda
    # here would create a 400+ MiB context on every visible GPU for CPU-only
    # runs (and joblib multirun would blow up GPU memory accordingly).
    algo_device = str(OmegaConf.select(cfg, "ranking_algorithms.device", default=""))
    if algo_device.startswith("cuda") and torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        job_num = OmegaConf.select(HydraConfig.get(), "job.num", default=0)
        torch.cuda.set_device(job_num % n_gpus)

    ranking_algorithm = instantiate(cfg.ranking_algorithms)
    dataset = instantiate(cfg.datasets)
    dataset.load()
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    metric = AlpasimMetric(
        ranking_algorithm=ranking_algorithm,
        dataset=dataset,
    )
    fit_start = time.perf_counter()
    result = metric.rank()
    walltime_s = time.perf_counter() - fit_start

    for rank, (sid, score) in enumerate(
        zip(result.subject_ids, result.scores), start=1
    ):
        if result.score_uncertainty is not None:
            unc = result.score_uncertainty[rank - 1]  # type: ignore[index]
            print(f"{rank:3d}. {sid}  ({score:.4f} ± {unc:.4f})")
        else:
            print(f"{rank:3d}. {sid}  ({score:.4f})")

    result.save(output_dir)
    (output_dir / "walltime.txt").write_text(f"{walltime_s:.6f}\n")

    if hasattr(ranking_algorithm, "best_loss"):
        (output_dir / "loss.txt").write_text(f"{ranking_algorithm.best_loss:.6f}\n")

    if hasattr(ranking_algorithm, "gamma_posterior_loc"):
        (output_dir / "gamma.txt").write_text(
            f"loc={ranking_algorithm.gamma_posterior_loc:.6f}\n"
            f"scale={ranking_algorithm.gamma_posterior_scale:.6f}\n"
        )

    if hasattr(ranking_algorithm, "phi_posterior_loc"):
        (output_dir / "phi.txt").write_text(
            f"loc={ranking_algorithm.phi_posterior_loc:.6f}\n"
            f"scale={ranking_algorithm.phi_posterior_scale:.6f}\n"
        )

    # ZOIB inflation posteriors: per-item arrays go to pi{0,1}.csv
    # with the dataset's item ids; global scalars collapse to a 1-row
    # CSV with an "__global__" sentinel id so downstream loaders can
    # reuse the same path. When inflation_per_subject is on, the
    # per-subject perturbation goes to pi{0,1}_subject.csv keyed by
    # subject_id.
    if hasattr(ranking_algorithm, "pi0_loc"):
        import pandas as pd  # noqa: PLC0415  -- local import keeps __main__ light

        for name in ("pi0", "pi1"):
            loc_attr = f"{name}_loc"
            scale_attr = f"{name}_scale"
            if not hasattr(ranking_algorithm, loc_attr):
                continue
            loc = getattr(ranking_algorithm, loc_attr)
            scale = getattr(ranking_algorithm, scale_attr)
            if getattr(loc, "ndim", 0) == 0:
                df = pd.DataFrame(
                    {
                        "item_id": ["__global__"],
                        loc_attr: [float(loc)],
                        scale_attr: [float(scale)],
                    }
                )
            else:
                df = pd.DataFrame(
                    {
                        "item_id": list(dataset.item_ids),
                        loc_attr: loc,
                        scale_attr: scale,
                    }
                )
            df.to_csv(output_dir / f"{name}.csv", index=False)

        for name in ("pi0_subject", "pi1_subject"):
            loc_attr = f"{name}_loc"
            scale_attr = f"{name}_scale"
            if not hasattr(ranking_algorithm, loc_attr):
                continue
            loc = getattr(ranking_algorithm, loc_attr)
            scale = getattr(ranking_algorithm, scale_attr)
            if loc is None:
                continue
            df = pd.DataFrame(
                {
                    "subject_id": list(dataset.subject_ids),
                    loc_attr: loc,
                    scale_attr: scale,
                }
            )
            df.to_csv(output_dir / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
