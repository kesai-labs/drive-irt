"""Prior distributions used by variational IRT guides.

Each prior class encapsulates the prior log-density over a latent vector
(plus any hyperparameters). The variational guides in ``guide.py`` compose
a prior and contribute log p - log q to the ELBO via the guide's
``sample_with_prior_reg`` method.
"""

from __future__ import annotations

import jaxtyping as jt
import torch
import torch.distributions as D


class NormalGammaPrior:
    """Normal-Gamma hierarchical prior on a latent vector.

    z_i | mu, u ~ Normal(mu, 1 / u),
    mu ~ Normal(0, prior_mu_scale),
    u  ~ Gamma(1, 1).
    """

    def __init__(self, prior_mu_scale: float = 1.0e6) -> None:
        """Store the hyperprior std on the population mean.

        Args:
            prior_mu_scale: Std of the Normal hyperprior on the population mean mu.
        """
        self.prior_mu_scale = prior_mu_scale

    def log_prob(
        self,
        z: jt.Float[torch.Tensor, "particles size"],
        mu: jt.Float[torch.Tensor, " particles"],
        u: jt.Float[torch.Tensor, " particles"],
    ) -> jt.Float[torch.Tensor, " particles"]:
        """Joint log p(z, mu, u) summed over the latent entries.

        Args:
            z: Latent samples, shape [particles, size].
            mu: Population-mean samples, shape [particles].
            u: Precision samples, shape [particles].

        Returns:
            One scalar per particle.
        """
        device = z.device
        zero = torch.zeros((), device=device)
        one = torch.ones((), device=device)
        prior_mu = D.Normal(zero, zero + self.prior_mu_scale)
        prior_u = D.Gamma(one, one)
        prior_z = D.Normal(mu.unsqueeze(-1), (1.0 / u).unsqueeze(-1))
        return (
            prior_mu.log_prob(mu)
            + prior_u.log_prob(u)
            + prior_z.log_prob(z).sum(dim=-1)
        )


class NormalPrior:
    """Fixed Normal(0, prior_scale) prior on a latent vector."""

    def __init__(self, prior_scale: float = 1.0) -> None:
        """Store the prior std.

        Args:
            prior_scale: Std of the fixed Normal(0, prior_scale) prior.
        """
        self.prior_scale = prior_scale

    def log_prob(
        self,
        z: jt.Float[torch.Tensor, "particles size"],
    ) -> jt.Float[torch.Tensor, " particles"]:
        """log p(z) summed over the latent entries, one scalar per particle."""
        device = z.device
        zero = torch.zeros((), device=device)
        return D.Normal(zero, zero + self.prior_scale).log_prob(z).sum(dim=-1)
