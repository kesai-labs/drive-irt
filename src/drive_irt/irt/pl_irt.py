from __future__ import annotations

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import torch
import torch.distributions as D
from scipy.special import expit
from torch import nn

from drive_irt.common.help import set_seed
from drive_irt.irt.abstract_irt import IRTResult, VariationalIRT
from drive_irt.irt.variational import NormalGammaLatent


class _PLGuide(nn.Module):
    """Guide module for the 1PL/2PL IRT model.

    Holds a Normal-Gamma hierarchical latent per axis: ability over subjects,
    difficulty over items, and (2PL only) log-discrimination over items. Exposes
    the Monte Carlo negative ELBO and the surfaced posterior means / stds.
    """

    def __init__(
        self, data: jt.Float[torch.Tensor, "S N"], fix_discrimination: bool
    ) -> None:
        """Build the per-axis latents for an [S, N] binary response matrix.

        Args:
            data: Binary response matrix of shape [S, N] on the target device.
            fix_discrimination: True holds a_n = 1 (1PL); False learns a per-item
                a_n (2PL).
        """
        super().__init__()
        self.data = data
        S, N = data.shape
        dev = data.device
        self.ability = NormalGammaLatent(S, dev)
        self.difficulty = NormalGammaLatent(N, dev)
        # 2PL adds a per-item discrimination, sampled in log space.
        self.discrimination = (
            None if fix_discrimination else NormalGammaLatent(N, dev, scale_init=0.1)
        )

    def negative_elbo(self, num_particles: int) -> jt.Float[torch.Tensor, ""]:
        """Negative ELBO averaged over num_particles for the Bernoulli model."""
        abilities, term_ability = self.ability.elbo_term(num_particles)  # [P, S]
        difficulties, term_difficulty = self.difficulty.elbo_term(
            num_particles
        )  # [P, N]

        # logits[p, s, n] = a_n * (ability_s - difficulty_n); a_n == 1 under 1PL.
        delta = abilities.unsqueeze(-1) - difficulties.unsqueeze(-2)  # [P, S, N]
        latent_term = term_ability + term_difficulty
        if self.discrimination is None:
            logits = delta
        else:
            log_discriminations, term_discrimination = self.discrimination.elbo_term(
                num_particles
            )  # [P, N]
            logits = log_discriminations.exp().unsqueeze(-2) * delta
            latent_term = latent_term + term_discrimination

        log_lik = D.Bernoulli(logits=logits).log_prob(self.data).sum(dim=(-2, -1))
        elbo = log_lik + latent_term  # [P]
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
    """1PL/2PL IRT ranking: P(correct) = sigmoid(a_n * (theta_s - b_n)).

    fix_discrimination=True holds a_n = 1 (1PL/Rasch);
    fix_discrimination=False learns a per-item a_n (2PL).
    """

    def __init__(
        self,
        epochs: int = 1000,
        lr: float = 0.1,
        lr_decay: float = 0.995,
        log_every: int = 100,
        seed: int = 42,
        device: str = "cpu",
        num_particles: int = 16,
        vectorize_particles: bool = True,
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
            vectorize_particles: Batch the particles instead of looping over them.
            clip_norm: Per-step elementwise gradient clip.
            average_iterate_tail_percentage: If in (0, 1], average params over that
                final fraction of epochs; None keeps the lowest-loss step.
            fix_discrimination: True holds a_n = 1 (1PL); False learns a per-item
                a_n (2PL).
        """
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
        self.fix_discrimination = fix_discrimination

    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> IRTResult:
        """Fit and rank subjects best-first by latent ability."""
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        assert ((response_matrix == 0.0) | (response_matrix == 1.0)).all(), (
            "response_matrix entries must be binary (0 or 1); threshold "
            "continuous scores at the dataset level before fitting"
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
            # 1PL logits: a_n == 1, so logits = ability_s - difficulty_n.
            logits = abilities[:, None] - difficulties[None, :]
        else:
            # Discrimination on the natural scale: a_n = exp(loc_discrimination),
            # with std propagated as exp(loc_discrimination) * scale_discrimination.
            discriminations = np.exp(params["loc_discrimination"]).astype(np.float32)
            discrimination_std = (
                discriminations * params["scale_discrimination"]
            ).astype(np.float32)
            logits = discriminations[None, :] * (
                abilities[:, None] - difficulties[None, :]
            )

        # Negative log-likelihood at the fitted means (1e-12 avoids log(0)).
        prob = expit(logits)
        log_lik = np.where(
            response_matrix.astype(bool),
            np.log(prob + 1e-12),
            np.log(1 - prob + 1e-12),
        )

        return IRTResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order],
            item_ids=list(item_ids),
            difficulties=difficulties.astype(np.float32),
            score_uncertainty=ability_std[order].astype(np.float32),
            difficulty_uncertainty=difficulty_std.astype(np.float32),
            discriminations=discriminations,
            discrimination_uncertainty=discrimination_std,
            best_loss=-float(log_lik.sum()),
        )
