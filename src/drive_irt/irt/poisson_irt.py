from __future__ import annotations

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import torch
import torch.distributions as D
from torch import nn

from drive_irt.common.help import set_seed
from drive_irt.irt.abstract_irt import IRTResult, VariationalIRT
from drive_irt.irt.variational import MeanFieldNormalLatent

_LOG_RATE_MIN = -30.0
_LOG_RATE_MAX = 15.0


class _PoissonGuide(nn.Module):
    """Guide module for Poisson IRT.

    Vague Normal(0, 1) priors on ability (subjects) and difficulty (items), each
    with a mean-field Normal guide. The expected count is exp(difficulty_n -
    ability_s), so higher ability means fewer infractions.
    """

    def __init__(self, data: jt.Float[torch.Tensor, "S N"]) -> None:
        """Build the per-axis latents for an [S, N] count matrix.

        Args:
            data: Non-negative integer count matrix of shape [S, N] on device.
        """
        super().__init__()
        self.data = data
        S, N = data.shape
        dev = data.device
        self.ability = MeanFieldNormalLatent(S, dev)
        self.difficulty = MeanFieldNormalLatent(N, dev)

    def negative_elbo(self, num_particles: int) -> jt.Float[torch.Tensor, ""]:
        """Negative ELBO averaged over num_particles for the Poisson model."""
        abilities, term_ability = self.ability.elbo_term(num_particles)  # [P, S]
        difficulties, term_difficulty = self.difficulty.elbo_term(
            num_particles
        )  # [P, N]

        # log-rate = difficulty_n - ability_s; clamp before exp to avoid overflow.
        log_rate = (difficulties.unsqueeze(-2) - abilities.unsqueeze(-1)).clamp(
            _LOG_RATE_MIN, _LOG_RATE_MAX
        )  # [P, S, N]
        rate = log_rate.exp()
        log_lik = D.Poisson(rate).log_prob(self.data).sum(dim=(-2, -1))  # [P]
        elbo = log_lik + term_ability + term_difficulty
        return -elbo.mean()

    def surfaced_params(self) -> dict[str, torch.Tensor]:
        """Posterior means / stds to tail-average and read back after fitting."""
        return {
            "loc_ability": self.ability.loc,
            "scale_ability": self.ability.scale,
            "loc_difficulty": self.difficulty.loc,
            "scale_difficulty": self.difficulty.scale,
        }


class PoissonIrt(VariationalIRT):
    """Rank subjects using a Poisson IRT model on non-negative count responses.

    Higher count = worse, so the model orients ability with higher ability = better (= lower expected count).

    Args:
        epochs: Number of training iterations.
        lr: Initial Adam learning rate.
        lr_decay: Per-step learning-rate decay factor.
        log_every: Log progress every N epochs.
        seed: Random seed.
        device: Torch device string, e.g. "cpu" or "cuda".
        num_particles: Monte Carlo samples per gradient step.
        vectorize_particles: Batch the particles instead of looping over them.
        clip_norm: Per-step elementwise gradient clip.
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
        """Fit Poisson IRT and rank subjects best-first (highest ability = fewest expected counts).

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

        set_seed(self.seed)

        dev = torch.device(self.device)
        data = torch.tensor(response_matrix, dtype=torch.float32, device=dev)

        guide = _PoissonGuide(data)
        params = self._fit_svi(guide, "Poisson IRT")
        abilities = params["loc_ability"]
        ability_std = params["scale_ability"]
        difficulties = params["loc_difficulty"]
        difficulty_std = params["scale_difficulty"]

        # Sort best-first: higher ability = fewer expected infractions.
        order = np.argsort(-abilities)

        # Negative log-likelihood at the fitted means (same log-rate clamp
        # as the model).
        log_rate = np.clip(
            difficulties[None, :] - abilities[:, None], _LOG_RATE_MIN, _LOG_RATE_MAX
        )
        rate = np.exp(log_rate)
        # Drop the constant lgamma(y+1) term; it doesn't affect comparisons.
        log_lik = response_matrix * log_rate - rate

        return IRTResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order].astype(np.float32),
            item_ids=list(item_ids),
            difficulties=difficulties.astype(np.float32),
            score_uncertainty=ability_std[order].astype(np.float32),
            difficulty_uncertainty=difficulty_std.astype(np.float32),
            best_loss=-float(log_lik.sum()),
        )
