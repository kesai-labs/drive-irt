"""Abstract base classes for IRT algorithms."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyro
import torch
from pyro.infer import SVI, Trace_ELBO

log = logging.getLogger(__name__)


@dataclass
class IRTResult:
    """Output of an IRT algorithm.

    Holds ability estimates for S subjects (sorted best-first) and
    fitted difficulty for N items (in the order passed to
    IRTAlgorithm.fit). The two *_uncertainty fields carry posterior
    std when the algorithm exposes it, and are None otherwise. Use
    save / load to round-trip through a directory of CSVs.

    Attributes:
        subject_ids: Subject identifiers, sorted best-first.
        scores: Ability estimate per subject; higher = better. Aligned
            with subject_ids.
        item_ids: Item identifiers, in caller-provided order.
        difficulties: Difficulty per item; higher = harder. Aligned with
            item_ids.
        score_uncertainty: Posterior std of scores, or None.
        difficulty_uncertainty: Posterior std of difficulties, or None.
        discriminations: Per-item discrimination (slope) for 2PL-style
            models. None for algorithms that do not estimate it.
            Aligned with item_ids.
        discrimination_uncertainty: Posterior std of discriminations,
            or None.
        best_loss: Negative log-likelihood at the fitted point estimates.
            Set by IRT-family fits; None for closed-form baselines.
            Persisted as loss.txt.

    Subclasses add their own extra parameters (precision, pi0, pi1, ...)
    by extending save and _base_kwargs.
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

    def save(self, directory: Path) -> None:
        """Write the result to ranking.csv, item_params.csv, loss.txt.

        Subject scores go to ranking.csv, item difficulties to
        item_params.csv. Uncertainty arrays, when present, are written
        as score_std / difficulty_std columns; when None, those columns
        are omitted. best_loss, when set, is written as loss.txt.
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
        """Read the common files (ranking.csv, item_params.csv, loss.txt).

        Returned dict can be passed straight to cls(**kwargs).
        Subclasses override and call super()._base_kwargs(directory)
        to extend with their own extras (phi, gamma, pi0, pi1, ...).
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
    def load(cls, directory: Path) -> IRTResult:
        """Reconstruct an IRTResult from the files written by save().

        Subclass-aware: BetaIrtResult.load(dir) returns a BetaIrtResult
        with its extra params populated.
        """
        return cls(**cls._base_kwargs(directory))


class IRTAlgorithm(ABC):
    """Base class that all IRT algorithms must subclass.

    Subclasses set RESULT_CLS to the matching IRTResult
    subclass that fit returns. Callers that load runs without
    knowing the algo's concrete result class (e.g. multi-algo
    diagnostics notebooks) can dispatch via algo_cls.RESULT_CLS.load.
    """

    RESULT_CLS: ClassVar[type[IRTResult]] = IRTResult

    @abstractmethod
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> IRTResult:
        """Fit the IRT model and return results sorted best-first.

        Args:
            response_matrix: Per-subject per-item float32 scores.
            subject_ids: Subject identifiers.
            item_ids: Item identifiers.

        Returns:
            Result with subjects ordered best-first.
        """
        ...


class SviIrtAlgorithm(IRTAlgorithm):
    """Base for IRT algorithms fit by Pyro variational inference.

    Holds the SVI hyperparameters and the shared training loop (_fit_svi).
    Subclasses build their own (model, guide), call _fit_svi, and turn the
    fitted params into an IRTResult in fit.
    """

    def __init__(
        self,
        epochs: int,
        lr: float,
        lr_decay: float,
        log_every: int,
        seed: int,
        device: str,
        num_particles: int,
        vectorize_particles: bool,
        clip_norm: float,
        average_iterate_tail_percentage: float | None,
    ) -> None:
        """Store the SVI hyperparameters shared by every variational algorithm.

        Subclasses call this, then set their own extras (threshold, fix_a, ...).

        Args:
            epochs: Number of training iterations.
            lr: Initial learning rate for the Adam optimizer.
            lr_decay: Per-epoch learning-rate decay factor.
            log_every: Log training progress every N epochs.
            seed: Random seed for reproducibility.
            device: Torch device string, e.g. "cpu" or "cuda".
            num_particles: Monte Carlo samples per gradient step; more
                reduces noise but runs slower.
            vectorize_particles: Batch the particles instead of looping over
                them. Faster when num_particles > 1.
            clip_norm: Per-step gradient-norm clip applied by the optimizer.
            average_iterate_tail_percentage: If set in (0, 1], average the
                params over that final fraction of epochs to smooth out SVI
                noise. None keeps the single lowest-loss step instead.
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
        self.vectorize_particles = vectorize_particles
        self.clip_norm = clip_norm
        self.average_iterate_tail_percentage = average_iterate_tail_percentage

    def _fit_svi(
        self,
        model_fn: Callable[..., None],
        guide_fn: Callable[..., None],
        surfaced: tuple[str, ...],
        label: str,
        *step_args: torch.Tensor,
    ) -> dict[str, npt.NDArray]:
        """Run SVI and return the requested guide params as numpy arrays.

        Returns either the average over the last epochs (when
        average_iterate_tail_percentage is set) or the lowest-loss step.
        step_args are passed to the guide and to each SVI step.

        Args:
            model_fn: Pyro model closure.
            guide_fn: Pyro guide closure.
            surfaced: Guide param names to return.
            label: Prefix for the progress log line.
            *step_args: Tensors passed to the guide and each SVI step.

        Returns:
            The fitted value of each surfaced param, as a numpy array.
        """
        # Adam with gradient-norm clipping and per-step learning-rate decay.
        optim = pyro.optim.ClippedAdam(
            {"lr": self.lr, "lrd": self.lr_decay, "clip_norm": self.clip_norm}
        )
        elbo = Trace_ELBO(
            num_particles=self.num_particles,
            vectorize_particles=self.vectorize_particles,
        )
        svi = SVI(model_fn, guide_fn, optim, loss=elbo)

        # Run the guide once so all params exist before we snapshot them.
        guide_fn(*step_args)

        # First epoch to include in the tail average (at least one step).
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
            loss = svi.step(*step_args)
            if tail_start is not None:
                if epoch >= tail_start:
                    for name in surfaced:
                        p = pyro.param(name).detach().cpu().clone()
                        if name in sum_params:
                            sum_params[name].add_(p)
                        else:
                            sum_params[name] = p
                    tail_count += 1
            elif loss < best_train_loss:
                best_train_loss = loss
                # Keep the lowest-loss step's params; clone so later steps
                # don't overwrite them.
                for name in surfaced:
                    best_params[name] = pyro.param(name).detach().cpu().clone()
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                log.info(f"{label} epoch {epoch + 1}/{self.epochs}  loss: {loss:.4f}")

        if tail_start is not None:
            final_params = {name: sum_params[name] / tail_count for name in surfaced}
        else:
            final_params = best_params
        return {name: final_params[name].numpy() for name in surfaced}
