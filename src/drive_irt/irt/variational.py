"""Reusable variational latent building blocks for IRT guides."""

from __future__ import annotations

import math

import jaxtyping as jt
import torch
import torch.distributions as D
from torch import nn


class NormalGammaLatent(nn.Module):
    """One latent vector under a Normal-Gamma hierarchical prior."""

    def __init__(
        self,
        size: int,
        device: torch.device,
        scale_init: float = 1.0,
        prior_mu_scale: float = 1.0e6,
    ) -> None:
        """Register the mean-field guide parameters for one latent vector.

        Args:
            size: Number of latent entries (e.g. subjects for theta, items for b).
            device: Torch device the parameters live on.
            scale_init: Initial posterior std of each latent entry.
            prior_mu_scale: Std of the Normal hyperprior on the population mean mu.
        """
        super().__init__()
        self.size = size
        self.prior_mu_scale = prior_mu_scale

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

        zero = torch.zeros((), device=z.device)
        one = torch.ones((), device=z.device)
        prior_mu = D.Normal(zero, zero + self.prior_mu_scale)
        prior_u = D.Gamma(one, one)
        prior_z = D.Normal(mu.unsqueeze(-1), (1.0 / u).unsqueeze(-1))
        log_p = (
            prior_mu.log_prob(mu)
            + prior_u.log_prob(u)
            + prior_z.log_prob(z).sum(dim=-1)
        )
        return z, log_p - log_q


class MeanFieldNormalLatent(nn.Module):
    """One latent vector under a vague Normal prior with a mean-field guide."""

    def __init__(
        self,
        size: int,
        device: torch.device,
        scale_init: float = 1.0,
        prior_scale: float = 1.0,
    ) -> None:
        """Register the mean-field guide parameters for one latent vector.

        Args:
            size: Number of latent entries.
            device: Torch device the parameters live on.
            scale_init: Initial posterior std of each latent entry.
            prior_scale: Std of the fixed Normal(0, prior_scale) prior.
        """
        super().__init__()
        self.size = size
        self.prior_scale = prior_scale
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
        zero = torch.zeros((), device=z.device)
        log_p = D.Normal(zero, zero + self.prior_scale).log_prob(z).sum(dim=-1)
        return z, log_p - log_q
