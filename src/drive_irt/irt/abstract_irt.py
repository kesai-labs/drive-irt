from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch import nn

log = logging.getLogger(__name__)


@dataclass
class PosteriorSummary:
    """Point estimates and stds for the fitted IRT parameters.

    Saves to and loads from a directory of CSVs. Subjects are sorted
    best-first; items keep the order passed to fit. Subclasses add extra
    params by extending save and _base_kwargs, and override
    posterior_predictive.

    Attributes:
        subject_ids: Subject identifiers, sorted best-first.
        scores: Ability per subject (higher = better), aligned with subject_ids.
        item_ids: Item identifiers, in caller-provided order.
        difficulties: Difficulty per item (higher = harder), aligned with item_ids.
        score_uncertainty: Posterior std of scores, or None.
        difficulty_uncertainty: Posterior std of difficulties, or None.
        discriminations: Per-item discrimination for 2PL-style models, else None.
        discrimination_uncertainty: Posterior std of discriminations, or None.
        best_loss: Loss at the fitted estimates (None for baselines).
    """

    subject_ids: list[str]
    scores: jt.Float[npt.NDArray, " S"]
    item_ids: list[str]
    difficulties: jt.Float[npt.NDArray, " N"]
    score_uncertainty: jt.Float[npt.NDArray, " S"] | None = None
    difficulty_uncertainty: jt.Float[npt.NDArray, " N"] | None = None
    discriminations: jt.Float[npt.NDArray, " N"] | None = None
    discrimination_uncertainty: jt.Float[npt.NDArray, " N"] | None = None
    best_loss: float | None = None

    def __post_init__(self) -> None:
        # Discriminations come from exp(...) in every 2PL-style fit, so they
        # must be strictly positive. A non-positive value signals a fitting or
        # serialization bug (e.g. discrimination written on the log scale).
        if self.discriminations is not None:
            min_disc = float(np.min(self.discriminations))
            assert min_disc > 0.0, (
                f"discriminations must be strictly positive after fitting, "
                f"got min={min_disc}"
            )

    def save(self, directory: Path) -> None:
        """Write the result to ranking.csv, item_params.csv, and loss.txt.

        Uncertainty arrays and best_loss are written only when present.
        """
        # Make the output directory (and any parents).
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        # Subject ranking: subject_id, score, optional score_std.
        ranking_cols: dict[str, object] = {
            "subject_id": self.subject_ids,
            "score": self.scores,
        }
        if self.score_uncertainty is not None:
            ranking_cols["score_std"] = self.score_uncertainty
        pd.DataFrame(ranking_cols).to_csv(directory / "ranking.csv", index=False)

        # Item params: item_id, difficulty, and optional std / discrimination.
        # Discrimination is only written for 2PL-style algorithms.
        item_cols: dict[str, object] = {
            "item_id": self.item_ids,
            "difficulty": self.difficulties,
        }
        if self.difficulty_uncertainty is not None:
            item_cols["difficulty_std"] = self.difficulty_uncertainty
        if self.discriminations is not None:
            item_cols["discrimination"] = self.discriminations
        if self.discrimination_uncertainty is not None:
            item_cols["discrimination_std"] = self.discrimination_uncertainty
        pd.DataFrame(item_cols).to_csv(directory / "item_params.csv", index=False)

        if self.best_loss is not None:
            (directory / "loss.txt").write_text(f"{self.best_loss:.6f}\n")

    @classmethod
    def _base_kwargs(cls, directory: Path) -> dict[str, Any]:
        """Read ranking.csv, item_params.csv, and loss.txt into cls(**kwargs).

        Subclasses override and call super()._base_kwargs(directory) to add their extras.
        """
        directory = Path(directory)
        ranking_df = pd.read_csv(directory / "ranking.csv")
        item_df = pd.read_csv(directory / "item_params.csv")

        # Read ids as str so integer-looking ids load back as strings.
        loss_path = directory / "loss.txt"
        return {
            "subject_ids": ranking_df["subject_id"].astype(str).tolist(),
            "scores": ranking_df["score"].to_numpy(dtype=np.float32),
            "item_ids": item_df["item_id"].astype(str).tolist(),
            "difficulties": item_df["difficulty"].to_numpy(dtype=np.float32),
            "score_uncertainty": (
                ranking_df["score_std"].to_numpy(dtype=np.float32)
                if "score_std" in ranking_df.columns
                else None
            ),
            "difficulty_uncertainty": (
                item_df["difficulty_std"].to_numpy(dtype=np.float32)
                if "difficulty_std" in item_df.columns
                else None
            ),
            "discriminations": (
                item_df["discrimination"].to_numpy(dtype=np.float32)
                if "discrimination" in item_df.columns
                else None
            ),
            "discrimination_uncertainty": (
                item_df["discrimination_std"].to_numpy(dtype=np.float32)
                if "discrimination_std" in item_df.columns
                else None
            ),
            "best_loss": (
                float(loss_path.read_text().strip()) if loss_path.exists() else None
            ),
        }

    @classmethod
    def load(cls, directory: Path) -> PosteriorSummary:
        """Rebuild a PosteriorSummary from the files written by save().

        Returns an instance of whichever subclass you call it on. The base
        PosteriorSummary gives a generic summary whose posterior_predictive
        raises NotImplementedError; load via the algorithm's subclass to use it.
        """
        return cls(**cls._base_kwargs(directory))

    def posterior_predictive(self) -> jt.Float[npt.NDArray, "S N"]:
        """Expected response for each (subject, item) cell.

        Returns a [S, N] array aligned with (subject_ids, item_ids). The base
        class raises NotImplementedError; subclasses returned by concrete IRT
        algorithms override this method.
        """
        raise NotImplementedError(
            f"posterior_predictive is not defined on {type(self).__name__}; "
            "load or fit via the algorithm's subclass to access it"
        )

    def self_test(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> Any:
        """Confident-violation report of this fit against its own responses.

        Pass the same (response_matrix, subject_ids, item_ids) you gave fit.
        Returns a SelfTestReport with the rates and worst offenders;
        print it for the human-readable block.
        """
        from drive_irt.metrics import self_test as _self_test

        return _self_test(self, response_matrix, subject_ids, item_ids)


class IRTAlgorithm(ABC):
    """Base class for all IRT algorithms."""

    POSTERIOR_CLS: ClassVar[type[PosteriorSummary]] = PosteriorSummary

    @abstractmethod
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> PosteriorSummary:
        """Fit the IRT model and return results sorted best-first.

        Args:
            response_matrix: Per-subject per-item float32 scores.
            subject_ids: Subject identifiers.
            item_ids: Item identifiers.

        Returns:
            Result with subjects ordered best-first.
        """
        ...


class VariationalIRT(IRTAlgorithm):
    """Base for IRT algorithms fit by stochastic variational inference."""

    def __init__(
        self,
        epochs: int = 500,
        lr: float = 0.1,
        lr_decay: float = 0.995,
        log_every: int = 100,
        seed: int = 42,
        device: str = "cpu",
        num_particles: int = 8,
        clip_norm: float = 10.0,
        average_iterate_tail_percentage: float | None = 0.025,
    ) -> None:
        """Store the SVI hyperparameters shared by every variational algorithm.

        Args:
            epochs: Number of training iterations.
            lr: Initial Adam learning rate.
            lr_decay: Per-step learning-rate decay factor.
            log_every: Log progress every N epochs.
            seed: Random seed.
            device: Torch device string, e.g. "cpu" or "cuda".
            num_particles: Monte Carlo samples per gradient step.
            clip_norm: Per-step elementwise gradient clip.
            average_iterate_tail_percentage: If in (0, 1], average params over that
                final fraction of epochs; None keeps the lowest-loss step.
        """
        if average_iterate_tail_percentage is not None and not (
            0.0 < average_iterate_tail_percentage <= 1.0
        ):
            raise ValueError(
                "average_iterate_tail_percentage must be in (0, 1] or None, "
                f"got {average_iterate_tail_percentage!r}"
            )
        self.epochs = epochs
        self.lr = lr
        self.lr_decay = lr_decay
        self.log_every = log_every
        self.seed = seed
        self.device = device
        self.num_particles = num_particles
        self.clip_norm = clip_norm
        self.average_iterate_tail_percentage = average_iterate_tail_percentage

    def _fit_svi(self, guide: nn.Module, label: str) -> dict[str, npt.NDArray]:
        """Run SVI on a guide module and return its surfaced params as numpy.

        Returns the tail-average (when average_iterate_tail_percentage is set)
        or the lowest-loss step's params.

        Args:
            guide: Guide module exposing negative_elbo(num_particles) and
                surfaced_params().
            label: Prefix for the progress log line.

        Returns:
            Dict of surfaced guide params as numpy arrays.
        """
        optim = torch.optim.Adam(guide.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.ExponentialLR(optim, gamma=self.lr_decay)

        if self.average_iterate_tail_percentage is not None:
            tail_len = int(np.ceil(self.epochs * self.average_iterate_tail_percentage))
            tail_start: int | None = self.epochs - tail_len
        else:
            tail_start = None

        best_train_loss = float("inf")
        best_params: dict[str, torch.Tensor] = {}
        sum_params: dict[str, torch.Tensor] = {}
        tail_count = 0
        for epoch in range(self.epochs):
            optim.zero_grad(set_to_none=True)
            loss = guide.negative_elbo(self.num_particles)
            loss_val = float(loss.detach())
            # Fail loudly on a non-finite loss instead of silently averaging NaN
            # into the returned params. Gradient clamping does not stop NaN, so
            # one poisoned step otherwise corrupts every downstream estimate.
            assert math.isfinite(loss_val), (
                f"{label} produced a non-finite loss ({loss_val}) at epoch "
                f"{epoch + 1}; the fit has diverged"
            )
            loss.backward()
            for p in guide.parameters():
                if p.grad is not None:
                    p.grad.clamp_(-self.clip_norm, self.clip_norm)
            optim.step()
            sched.step()

            if tail_start is not None:
                if epoch >= tail_start:
                    for name, value in guide.surfaced_params().items():
                        p = value.detach().cpu().clone()
                        if name in sum_params:
                            sum_params[name].add_(p)
                        else:
                            sum_params[name] = p
                    tail_count += 1
            elif loss_val < best_train_loss:
                best_train_loss = loss_val
                # Keep the lowest-loss step's params; clone so later steps
                # don't overwrite them.
                best_params = {
                    name: value.detach().cpu().clone()
                    for name, value in guide.surfaced_params().items()
                }
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                log.info(
                    f"{label} epoch {epoch + 1}/{self.epochs}  loss: {loss_val:.4f}"
                )

        if tail_start is not None:
            final_params = {name: sum_params[name] / tail_count for name in sum_params}
        else:
            final_params = best_params
        return {name: value.numpy() for name, value in final_params.items()}
