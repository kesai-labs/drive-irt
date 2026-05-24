from __future__ import annotations

from collections.abc import Callable

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pyro
import pyro.distributions as dist
import torch

from drive_irt.common.help import set_seed
from drive_irt.irt.abstract_irt import (
    IRTResult,
    SviIrtAlgorithm,
)
from drive_irt.irt.help import (
    guide_mean_field_normal,
    sample_iid_normal,
)

_SURFACED = ("loc_ability", "scale_ability", "loc_diff", "scale_diff")
_LOG_RATE_MIN = -30.0
_LOG_RATE_MAX = 15.0


class PoissonIrt(SviIrtAlgorithm):
    """Rank subjects using a Poisson IRT model on non-negative count responses.

    Higher count = worse, so the model orients ability with higher theta = better
    (= lower expected count).

    Args:
        epochs: Number of training iterations.
        lr: Initial Adam learning rate.
        lr_decay: Per-epoch learning-rate decay factor.
        log_every: Log progress every N epochs.
        seed: Random seed.
        device: Torch device string, e.g. "cpu" or "cuda".
        num_particles: Monte Carlo samples per gradient step.
        vectorize_particles: Batch the particles instead of looping over them.
        clip_norm: Per-step gradient-norm clip.
        average_iterate_tail_percentage: If in (0, 1], average params over that
            final fraction of epochs; None keeps the lowest-loss step.
    """

    def __init__(
        self,
        epochs: int = 1000,
        lr: float = 0.05,
        lr_decay: float = 0.999,
        log_every: int = 100,
        seed: int = 42,
        device: str = "cpu",
        num_particles: int = 16,
        vectorize_particles: bool = True,
        clip_norm: float = 10.0,
        average_iterate_tail_percentage: float | None = 0.025,
    ) -> None:
        # Poisson IRT adds no hyperparameters beyond the shared SVI set;
        # defaults match configs/irt/poisson_irt.yaml.
        super().__init__(
            epochs=epochs,
            lr=lr,
            lr_decay=lr_decay,
            log_every=log_every,
            seed=seed,
            device=device,
            num_particles=num_particles,
            vectorize_particles=vectorize_particles,
            clip_norm=clip_norm,
            average_iterate_tail_percentage=average_iterate_tail_percentage,
        )

    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
        route_lengths: jt.Float[npt.NDArray, " N"] | None = None,
    ) -> IRTResult:
        """Fit Poisson IRT and rank subjects best-first (highest theta = fewest expected counts).

        response_matrix must be non-negative integer counts; difficulties keep
        caller-provided item_ids order. route_lengths is reserved for a future
        variable-exposure extension and must be None.
        """
        if route_lengths is not None:
            raise NotImplementedError(
                "route_lengths is not yet supported. Poisson IRT currently "
                "assumes equal-length routes; pass route_lengths=None."
            )
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        assert (response_matrix >= 0.0).all(), (
            "response_matrix entries must be non-negative for the Poisson likelihood"
        )
        assert np.all(response_matrix == np.floor(response_matrix)), (
            "response_matrix entries must be integer counts (Poisson likelihood)"
        )

        # Reset Pyro's param store so a previous fit doesn't leak in.
        set_seed(self.seed)
        pyro.clear_param_store()

        dev = torch.device(self.device)
        S, N = response_matrix.shape
        data = torch.tensor(response_matrix, dtype=torch.float32, device=dev)

        model_fn, guide_fn = _build_model(S, N, dev)

        params = self._fit_svi(model_fn, guide_fn, _SURFACED, "Poisson IRT", data)
        abilities = params["loc_ability"]
        ability_std = params["scale_ability"]
        diff = params["loc_diff"]
        diff_std = params["scale_diff"]

        # Sort best-first: higher theta = fewer expected infractions.
        order = np.argsort(-abilities)

        # Negative log-likelihood at the fitted means (same log-rate clamp
        # as the model).
        log_rate = np.clip(
            diff[None, :] - abilities[:, None], _LOG_RATE_MIN, _LOG_RATE_MAX
        )
        rate = np.exp(log_rate)
        # Drop the constant lgamma(y+1) term; it doesn't affect comparisons.
        log_lik = response_matrix * log_rate - rate

        return IRTResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order].astype(np.float32),
            item_ids=list(item_ids),
            difficulties=diff.astype(np.float32),
            score_uncertainty=ability_std[order].astype(np.float32),
            difficulty_uncertainty=diff_std.astype(np.float32),
            best_loss=-float(log_lik.sum()),
        )


def _build_model(
    S: int, N: int, dev: torch.device
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Build the (model, guide) pair for Poisson IRT (Normal(0, 1) priors on ability and difficulty)."""

    def model(data: torch.Tensor) -> None:
        ability = sample_iid_normal("theta", S, dev)
        diff = sample_iid_normal("b", N, dev)
        # log-rate = b_n - theta_s; clamp before exp to avoid overflow.
        log_rate = (diff.unsqueeze(-2) - ability.unsqueeze(-1)).clamp(
            _LOG_RATE_MIN, _LOG_RATE_MAX
        )
        rate = log_rate.exp()
        pyro.sample("obs", dist.Poisson(rate).to_event(2), obs=data)

    def guide(data: torch.Tensor) -> None:
        guide_mean_field_normal("theta", "ability", S, dev)
        guide_mean_field_normal("b", "diff", N, dev)

    return model, guide
