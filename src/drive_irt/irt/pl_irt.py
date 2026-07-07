from __future__ import annotations

from dataclasses import dataclass

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import torch
import torch.distributions as D
from scipy.special import expit
from torch import nn

from drive_irt.common.help import set_seed
from drive_irt.irt.abstract_irt import PosteriorSummary, VariationalIRT
from drive_irt.irt.guide import NormalGammaGuide


@dataclass
class PlIrtPosteriorSummary(PosteriorSummary):
    """Posterior summary for the 1PL/2PL IRT model.

    Predictions use the posterior mean ability, difficulty, and (for 2PL)
    discrimination. discriminations is None for 1PL.
    """

    def posterior_predictive(self) -> jt.Float[npt.NDArray, "S N"]:
        """Predicted probability of a correct response at the fitted means, shape [S, N]."""
        delta = self.scores[:, None] - self.difficulties[None, :]  # [S, N]
        if self.discriminations is None:
            logits = delta
        else:
            logits = self.discriminations[None, :] * delta
        return expit(logits).astype(np.float32)


class _PLGuide(nn.Module):
    """Guide module for the 1PL/2PL IRT model."""

    def __init__(
        self, data: jt.Float[torch.Tensor, "S N"], fix_discrimination: bool
    ) -> None:
        """Build the latents for an [S, N] binary response matrix.

        Args:
            data: Response matrix of shape [S, N] on the target device. Entries
                are 0, 1, or NaN; NaN marks a missing cell that contributes
                zero to the likelihood.
            fix_discrimination: True fixes item discrimination (1PL); False
                learns a per-item discrimination (2PL).
        """
        super().__init__()
        # NaN-substitute the data before log_prob so the backward pass never
        # sees NaN (0 * NaN = NaN would otherwise poison gradients); the mask
        # zeros those cells out in the likelihood sum.
        mask = ~torch.isnan(data)
        self.mask = mask.float()
        self.data = torch.nan_to_num(data, nan=0.0)
        S, N = data.shape
        dev = data.device
        self.ability = NormalGammaGuide(S, dev)
        self.difficulty = NormalGammaGuide(N, dev)
        # 2PL adds a per-item discrimination, sampled in log space.
        self.discrimination = (
            None if fix_discrimination else NormalGammaGuide(N, dev, scale_init=0.1)
        )

    def negative_elbo(self, num_particles: int) -> jt.Float[torch.Tensor, ""]:
        """Negative ELBO averaged over num_particles for the Bernoulli model."""
        abilities, prior_reg_ability = self.ability.sample_with_prior_reg(
            num_particles
        )  # [P, S]
        difficulties, prior_reg_difficulty = self.difficulty.sample_with_prior_reg(
            num_particles
        )  # [P, N]

        # Per-cell logit is discrimination times (ability - difficulty);
        # discrimination is fixed at 1 under 1PL.
        delta = abilities.unsqueeze(-1) - difficulties.unsqueeze(-2)  # [P, S, N]
        prior_reg = prior_reg_ability + prior_reg_difficulty
        if self.discrimination is None:
            logits = delta
        else:
            log_discriminations, prior_reg_discrimination = (
                self.discrimination.sample_with_prior_reg(num_particles)
            )  # [P, N]
            logits = log_discriminations.exp().unsqueeze(-2) * delta
            prior_reg = prior_reg + prior_reg_discrimination

        log_lik_cell = D.Bernoulli(logits=logits).log_prob(self.data)  # [P, S, N]
        log_lik = (log_lik_cell * self.mask).sum(dim=(-2, -1))
        elbo = log_lik + prior_reg  # [P]
        return -elbo.mean()

    def surfaced_params(self) -> dict[str, torch.Tensor]:
        """Posterior means / stds to tail-average and read back after fitting."""
        out = {
            "loc_ability": self.ability.loc,
            "scale_ability": self.ability.scale,
            "loc_difficulty": self.difficulty.loc,
            "scale_difficulty": self.difficulty.scale,
        }
        if self.discrimination is not None:
            out["loc_discrimination"] = self.discrimination.loc
            out["scale_discrimination"] = self.discrimination.scale
        return out


class PLIrt(VariationalIRT):
    """Rank subjects with a 1PL/2PL IRT model.

    Models each subject's probability of a correct response from its ability and
    each item's difficulty (and, in 2PL, discrimination).
    fix_discrimination=True fixes discrimination (1PL/Rasch);
    fix_discrimination=False learns a per-item discrimination (2PL).
    """

    POSTERIOR_CLS = PlIrtPosteriorSummary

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
        fix_discrimination: bool = True,
    ) -> None:
        """Rank subjects with a 1PL or 2PL IRT model on a binary response matrix.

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
            fix_discrimination: True fixes item discrimination (1PL); False
                learns a per-item discrimination (2PL).
        """
        super().__init__(
            epochs=epochs,
            lr=lr,
            lr_decay=lr_decay,
            log_every=log_every,
            seed=seed,
            device=device,
            num_particles=num_particles,
            clip_norm=clip_norm,
            average_iterate_tail_percentage=average_iterate_tail_percentage,
        )
        self.fix_discrimination = fix_discrimination

    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> PlIrtPosteriorSummary:
        """Fit and rank subjects best-first by latent ability."""
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        observed = ~np.isnan(response_matrix)
        finite_values = response_matrix[observed]
        assert ((finite_values == 0.0) | (finite_values == 1.0)).all(), (
            "response_matrix entries must be 0, 1, or NaN (missing); threshold "
            "continuous scores at the dataset level before fitting"
        )
        # Identifiability: every subject and every item must touch the data.
        assert observed.any(axis=1).all(), (
            "every subject (row) must have at least one non-NaN response; "
            "drop empty subjects before fitting"
        )
        assert observed.any(axis=0).all(), (
            "every item (column) must have at least one non-NaN response; "
            "drop empty items before fitting"
        )
        # Reject under-determined fits. Hyperpriors still regularise the
        # remaining slack, but n_obs < n_params means the data alone cannot
        # pin the model down.
        S, N = response_matrix.shape
        n_params = S + N if self.fix_discrimination else S + 2 * N
        n_obs = int(observed.sum())
        assert n_obs >= n_params, (
            f"too few observations ({n_obs}) for the model size ({n_params} "
            f"parameters); add data or use a smaller model"
        )

        set_seed(self.seed)

        dev = torch.device(self.device)
        data = torch.tensor(response_matrix, dtype=torch.float32, device=dev)

        guide = _PLGuide(data, self.fix_discrimination)
        label = "1PL IRT" if self.fix_discrimination else "2PL IRT"
        params = self._fit_svi(guide, label)

        abilities = params["loc_ability"]
        ability_std = params["scale_ability"]
        difficulties = params["loc_difficulty"]
        difficulty_std = params["scale_difficulty"]

        # Sort subjects descending by latent ability.
        order = np.argsort(-abilities)

        if self.fix_discrimination:
            discriminations = None
            discrimination_std = None
            # 1PL: discrimination is 1, so the logit is ability minus difficulty.
            logits = abilities[:, None] - difficulties[None, :]
        else:
            # Discrimination is fit in log space; exponentiate back to its
            # natural scale, and scale its std by the same factor.
            discriminations = np.exp(params["loc_discrimination"]).astype(np.float32)
            discrimination_std = (
                discriminations * params["scale_discrimination"]
            ).astype(np.float32)
            logits = discriminations[None, :] * (
                abilities[:, None] - difficulties[None, :]
            )

        # Negative log-likelihood at the fitted means (1e-12 avoids log(0)).
        # Missing cells are masked out; replace NaN with a dummy 0 so the
        # where branch picks a finite log and the mask zeros it before sum.
        prob = expit(logits)
        data_safe = np.where(observed, response_matrix, 0.0)
        log_lik_cell = np.where(
            data_safe.astype(bool),
            np.log(prob + 1e-12),
            np.log(1 - prob + 1e-12),
        )

        return PlIrtPosteriorSummary(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order],
            item_ids=list(item_ids),
            difficulties=difficulties.astype(np.float32),
            score_uncertainty=ability_std[order].astype(np.float32),
            difficulty_uncertainty=difficulty_std.astype(np.float32),
            discriminations=discriminations,
            discrimination_uncertainty=discrimination_std,
            best_loss=-float((log_lik_cell * observed).sum()),
        )
