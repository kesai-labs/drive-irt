"""Variational guides for IRT latents.

Each guide owns the variational parameters q(z, ...) for a latent vector
and composes a ``Prior`` from ``prior.py`` that defines log p.
``sample_with_prior_reg`` returns reparameterised samples plus the
per-particle ELBO term log p - log q.
"""

from __future__ import annotations

import math

import jaxtyping as jt
import torch
import torch.distributions as D
from torch import nn

from drive_irt.irt.prior import NormalGammaPrior, NormalPrior


class NormalGammaGuide(nn.Module):
    """Mean-field variational guide under a Normal-Gamma hierarchical prior.

    Variational families:
        q(z)  = Normal(loc, scale)
        q(mu) = Normal(loc_mu, scale_mu)
        q(u)  = Gamma(concentration, rate)
    """

    def __init__(
        self,
        size: int,
        device: torch.device,
        scale_init: float = 1.0,
        prior: NormalGammaPrior | None = None,
        prior_mu_scale: float = 1.0e6,
    ) -> None:
        """Register the mean-field guide parameters for one latent vector.

        Args:
            size: Number of latent entries (e.g. subjects for theta, items for b).
            device: Torch device the parameters live on.
            scale_init: Initial posterior std of each latent entry.
            prior: Prior to evaluate log p against. Defaults to
                ``NormalGammaPrior(prior_mu_scale)``.
            prior_mu_scale: Used only when ``prior`` is None.
        """
        super().__init__()
        self.size = size
        self.prior = prior if prior is not None else NormalGammaPrior(prior_mu_scale)

        # Mean-field guide on the latent vector: q(z) = Normal(loc, scale).
        self.loc = nn.Parameter(torch.zeros(size, device=device))
        self._log_scale = nn.Parameter(
            torch.full((size,), math.log(scale_init), device=device)
        )
        # Guide on the population mean: q(mu) = Normal(loc_mu, scale_mu).
        self.loc_mu = nn.Parameter(torch.zeros((), device=device))
        self._log_scale_mu = nn.Parameter(torch.tensor(math.log(1.0e2), device=device))
        # Guide on the precision: q(u) = Gamma(conc, rate), both init 1.
        self._log_conc = nn.Parameter(torch.zeros((), device=device))
        self._log_rate = nn.Parameter(torch.zeros((), device=device))

    @property
    def scale(self) -> jt.Float[torch.Tensor, " size"]:
        """Positive per-entry posterior std of the latent."""
        return self._log_scale.exp()

    @property
    def scale_mu(self) -> jt.Float[torch.Tensor, ""]:
        """Positive posterior std of the population mean mu."""
        return self._log_scale_mu.exp()

    @property
    def concentration(self) -> jt.Float[torch.Tensor, ""]:
        """Positive Gamma concentration of the precision guide q(u)."""
        return self._log_conc.exp()

    @property
    def rate(self) -> jt.Float[torch.Tensor, ""]:
        """Positive Gamma rate of the precision guide q(u)."""
        return self._log_rate.exp()

    def sample_with_prior_reg(
        self, num_particles: int
    ) -> tuple[
        jt.Float[torch.Tensor, "particles size"], jt.Float[torch.Tensor, " particles"]
    ]:
        """Draw reparameterised samples and the prior-regularization term.

        Args:
            num_particles: Number of Monte Carlo draws.

        Returns:
            z: Latent samples, shape [num_particles, size].
            prior_reg: One scalar per particle, shape [num_particles].
                Equals log p - log q summed over the `size` latent entries
                and over the hyperparameters mu (population mean) and u
                (precision). Add to the data log-likelihood to form the ELBO.
        """
        q_mu = D.Normal(self.loc_mu, self.scale_mu)
        q_u = D.Gamma(self.concentration, self.rate)
        q_z = D.Normal(self.loc, self.scale)

        mu = q_mu.rsample((num_particles,))  # [P]
        u = q_u.rsample((num_particles,))  # [P]
        z = q_z.rsample((num_particles,))  # [P, size]

        log_q = q_mu.log_prob(mu) + q_u.log_prob(u) + q_z.log_prob(z).sum(dim=-1)
        log_p = self.prior.log_prob(z, mu=mu, u=u)
        return z, log_p - log_q


class MeanFieldNormalGuide(nn.Module):
    """Mean-field variational guide under a vague fixed Normal prior.

    q(z) = Normal(loc, scale); prior is ``NormalPrior(prior_scale)``.
    """

    def __init__(
        self,
        size: int,
        device: torch.device,
        scale_init: float = 1.0,
        prior: NormalPrior | None = None,
        prior_scale: float = 1.0,
    ) -> None:
        """Register the mean-field guide parameters for one latent vector.

        Args:
            size: Number of latent entries.
            device: Torch device the parameters live on.
            scale_init: Initial posterior std of each latent entry.
            prior: Prior to evaluate log p against. Defaults to
                ``NormalPrior(prior_scale)``.
            prior_scale: Used only when ``prior`` is None.
        """
        super().__init__()
        self.size = size
        self.prior = prior if prior is not None else NormalPrior(prior_scale)
        self.loc = nn.Parameter(torch.zeros(size, device=device))
        self._log_scale = nn.Parameter(
            torch.full((size,), math.log(scale_init), device=device)
        )

    @property
    def scale(self) -> jt.Float[torch.Tensor, " size"]:
        """Positive per-entry posterior std of the latent."""
        return self._log_scale.exp()

    def sample_with_prior_reg(
        self, num_particles: int
    ) -> tuple[
        jt.Float[torch.Tensor, "particles size"], jt.Float[torch.Tensor, " particles"]
    ]:
        """Draw reparameterised samples and the prior-regularization term.

        Args:
            num_particles: Number of Monte Carlo draws.

        Returns:
            z: Latent samples, shape [num_particles, size].
            prior_reg: One scalar per particle, shape [num_particles].
                Equals log p - log q summed over the `size` latent entries
                under the fixed Normal(0, prior_scale) prior. Add to the
                data log-likelihood to form the ELBO.
        """
        q_z = D.Normal(self.loc, self.scale)
        z = q_z.rsample((num_particles,))  # [P, size]
        log_q = q_z.log_prob(z).sum(dim=-1)
        log_p = self.prior.log_prob(z)
        return z, log_p - log_q
