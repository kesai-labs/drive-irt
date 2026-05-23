"""Shared building blocks for the IRT algorithms.

Two groups of helpers:

- Input validation (``check_shape`` / ``check_unit_interval``) used by every
  algorithm's ``fit`` to guard the response matrix.
- Pyro model/guide fragments (``sample_*`` / ``guide_*``) that the SVI
  algorithms compose. Each fragment keeps the historical Pyro site and param
  names so a saved param store round-trips unchanged, and samples its sites
  in a fixed order so seeded fits stay reproducible.
"""

from __future__ import annotations

import jaxtyping as jt
import numpy.typing as npt
import pyro
import pyro.distributions as dist
import torch


def check_shape(
    response_matrix: jt.Float[npt.NDArray, "S N"],
    subject_ids: list[str],
    item_ids: list[str],
) -> None:
    """Assert the response matrix is (len(subject_ids), len(item_ids))."""
    assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
        f"response_matrix shape {response_matrix.shape} does not match "
        f"({len(subject_ids)}, {len(item_ids)})"
    )


def check_unit_interval(response_matrix: jt.Float[npt.NDArray, "S N"]) -> None:
    """Assert every response matrix entry lies in [0, 1]."""
    assert ((response_matrix >= 0.0) & (response_matrix <= 1.0)).all(), (
        "response_matrix entries must lie in [0, 1]"
    )


def sample_iid_normal(site_name: str, size: int, dev: torch.device) -> torch.Tensor:
    """Sample a length-`size` iid vector at site_name under a Normal(0, 1) prior.

    Used for weak per-item priors in log / logit space (e.g. log_phi, the
    inflation logits) and for the Poisson latents.
    """
    loc = torch.tensor(0.0, device=dev)
    scale = torch.tensor(1.0, device=dev)
    return pyro.sample(site_name, dist.Normal(loc, scale).expand([size]).to_event(1))


def sample_normal_gamma_axis(
    site_name: str, size: int, dev: torch.device
) -> torch.Tensor:
    """Sample a latent vector under a Normal-Gamma hyperprior.

    Population mean mu ~ Normal(0, 1e6), precision u ~ Gamma(1, 1), and the
    length-`size` latent ~ Normal(mu, 1/u). The hyperprior sites are named
    ``mu_<site_name>`` / ``u_<site_name>``. The unsqueeze keeps the leading
    particle dim when the ELBO vectorizes particles.
    """
    mu = pyro.sample(
        f"mu_{site_name}",
        dist.Normal(torch.tensor(0.0, device=dev), torch.tensor(1.0e6, device=dev)),
    )
    u = pyro.sample(
        f"u_{site_name}",
        dist.Gamma(torch.tensor(1.0, device=dev), torch.tensor(1.0, device=dev)),
    )
    loc = mu.unsqueeze(-1)
    scale = (1.0 / u).unsqueeze(-1)
    return pyro.sample(
        site_name,
        dist.Normal(loc, scale).expand(mu.shape + (size,)).to_event(1),
    )


def guide_normal_gamma_axis(name: str, dev: torch.device) -> None:
    """Mean-field guide for one Normal-Gamma hyperprior axis.

    Registers loc/scale for the population mean and Gamma alpha/beta for the
    precision, then samples ``mu_<name>`` / ``u_<name>``. Pairs with
    sample_normal_gamma_axis.
    """
    loc_mu = pyro.param(f"loc_mu_{name}", torch.tensor(0.0, device=dev))
    scale_mu = pyro.param(
        f"scale_mu_{name}",
        torch.tensor(1.0e2, device=dev),
        constraint=dist.constraints.positive,
    )
    alpha = pyro.param(
        f"alpha_{name}",
        torch.tensor(1.0, device=dev),
        constraint=dist.constraints.positive,
    )
    beta = pyro.param(
        f"beta_{name}",
        torch.tensor(1.0, device=dev),
        constraint=dist.constraints.positive,
    )
    pyro.sample(f"mu_{name}", dist.Normal(loc_mu, scale_mu))
    pyro.sample(f"u_{name}", dist.Gamma(alpha, beta))


def guide_mean_field_normal(
    site_name: str,
    param_prefix: str,
    size: int,
    dev: torch.device,
    scale_init: float = 1.0,
) -> None:
    """Mean-field Normal guide for one latent-vector site.

    Registers ``loc_<param_prefix>`` (init 0) and ``scale_<param_prefix>``
    (init scale_init, positive-constrained), then samples site_name.
    param_prefix differs from site_name for the historical names
    theta -> ability, b -> diff, log_a -> disc.
    """
    loc = pyro.param(f"loc_{param_prefix}", torch.zeros(size, device=dev))
    scale = pyro.param(
        f"scale_{param_prefix}",
        torch.full((size,), scale_init, device=dev),
        constraint=dist.constraints.positive,
    )
    pyro.sample(site_name, dist.Normal(loc, scale).to_event(1))
