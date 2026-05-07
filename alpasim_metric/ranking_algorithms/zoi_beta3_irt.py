"""Zero-and-one-inflated Beta3-IRT for continuous responses with 0/1 spikes.

Same latent ranking structure as ``beta3_irt.py`` (per-subject ability
``theta_s`` and per-item difficulty ``delta_n`` both in (0, 1), per-item
discrimination exponent ``gamma_n``, mean
``alpha = (theta/delta)**gamma`` / ``beta = ((1-theta)/(1-delta))**gamma``),
but the likelihood is a hierarchical Ospina-Ferrari (2010) ZOIB mixture
with separate spikes at 0 and 1:

    P(X = 0)              = pi0_n
    P(X = 1 | X > 0)       = pi1_n
    P(X = x | 0 < x < 1)   = (1 - pi0_n) * (1 - pi1_n) * Beta(x; alpha, beta)

This is the ZOIB analogue of Beta3-IRT: the 0 and 1 spikes absorb
boundary mass so gamma no longer has to collapse to a near-zero
exponent flattening every Beta into a U-shape just to fit either
boundary. ``pi0`` and ``pi1`` are always per-item vectors of length N,
matching the spirit of beta3_irt's per-item gamma.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pyro
import pyro.distributions as dist
import torch
import torch.nn.functional as F
from beartype import beartype
from pyro.infer import SVI, JitTrace_ELBO
from scipy.special import betaln, expit

from alpasim_metric.common.help import set_seed
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
)
from alpasim_metric.ranking_algorithms.beta3_irt import Beta3IrtResult

log = logging.getLogger(__name__)


@jt.jaxtyped(typechecker=beartype)
@dataclass
class ZoiBeta3IrtResult(Beta3IrtResult):
    """Result for ZOIB-Beta3-IRT: Beta3IrtResult plus per-item pi0 / pi1.

    Same pi0 / pi1 layout as ZoiBetaIrtResult: length-N probability
    arrays persisted as ``pi0.csv`` / ``pi1.csv`` keyed by item_id.
    Cannot share the discriminations slot (already taken by gamma_n
    under the per-item gamma config), so they are always carried as
    their own fields.
    """

    pi0_loc: jt.Float[npt.NDArray, " N"] | None = None
    pi0_scale: jt.Float[npt.NDArray, " N"] | None = None
    pi1_loc: jt.Float[npt.NDArray, " N"] | None = None
    pi1_scale: jt.Float[npt.NDArray, " N"] | None = None

    def save(self, directory: Path) -> None:
        super().save(directory)
        directory = Path(directory)
        import pandas as pd  # noqa: PLC0415

        for name in ("pi0", "pi1"):
            loc = getattr(self, f"{name}_loc")
            scale = getattr(self, f"{name}_scale")
            if loc is None:
                continue
            pd.DataFrame(
                {
                    "item_id": list(self.item_ids),
                    f"{name}_loc": loc,
                    f"{name}_scale": scale,
                }
            ).to_csv(directory / f"{name}.csv", index=False)

    @classmethod
    def _base_kwargs(cls, directory: Path) -> dict[str, Any]:
        kwargs = super()._base_kwargs(directory)
        directory = Path(directory)
        import pandas as pd  # noqa: PLC0415

        for name in ("pi0", "pi1"):
            path = directory / f"{name}.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            df = df.set_index(df["item_id"].astype(str)).reindex(kwargs["item_ids"])
            kwargs[f"{name}_loc"] = df[f"{name}_loc"].to_numpy(dtype=np.float32)
            kwargs[f"{name}_scale"] = df[f"{name}_scale"].to_numpy(dtype=np.float32)
        return kwargs


_EPS = 1e-6
# Cells with X <= _ZERO_CUTOFF route through the zero spike; cells with
# X >= 1 - _ZERO_CUTOFF route through the one spike. The cutoff is
# generous so already-clipped values from upstream still land on the
# spike side; raw 0s and 1s are exact and well below / above it.
_ZERO_CUTOFF = 1e-4
_ONE_CUTOFF = 1.0 - _ZERO_CUTOFF
_SURFACED = (
    "theta_loc",
    "theta_scale",
    "delta_loc",
    "delta_scale",
    "gamma_loc",
    "gamma_scale",
    "logit_pi0_loc",
    "logit_pi0_scale",
    "logit_pi1_loc",
    "logit_pi1_scale",
)


class ZoiBeta3Irt(RankingAlgorithm):
    """Rank subjects using a zero-and-one-inflated Beta3-IRT model.

    Continuous scores in [0, 1] are modelled directly. Cells at or near
    0 route through a Bernoulli with per-item probability ``pi0_n``;
    cells at or near 1 route through a Bernoulli with per-item
    probability ``pi1_n`` (conditional on not being a zero,
    Ospina-Ferrari hierarchical parameterization); the rest route
    through Beta3-IRT's
    ``Beta((theta/delta)**gamma, ((1-theta)/(1-delta))**gamma)``.

    Attributes:
        RESULT_CLS: Typed result class returned by ``fit`` and used by
            ``RESULT_CLS.load(dir)`` to deserialize a run.

    Args:
        epochs: SVI iterations.
        lr: Initial Adam learning rate.
        lr_decay: ClippedAdam ``lrd`` (per-step lr_t = lr * lrd**t).
        log_every: Log SVI loss every N epochs.
        seed: RNG seed.
        device: Torch device string.
        num_particles: ELBO MC samples per gradient step.
        vectorize_particles: Vectorize particles over a batch dim.
        clip_norm: Per-step gradient-norm clip.
        average_iterate_tail_percentage: If set in (0, 1], iterate
            average of surfaced guide params over the last fraction of
            epochs instead of the lowest-ELBO snapshot.
        gamma_per_item: If True, fit a per-item gamma_n vector matching
            the AISTATS paper. The fitted posterior surfaces on the
            result as ``discriminations`` / ``discrimination_uncertainty``.
            If False, fit a single global gamma scalar; the posterior
            is carried on the result as ``gamma_loc`` / ``gamma_scale``
            (persisted as ``gamma.txt``).
        gamma_prior_loc: Prior mean of the discrimination exponent.
        gamma_prior_scale: Prior std of the discrimination exponent.
    """

    RESULT_CLS = ZoiBeta3IrtResult

    @beartype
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
        gamma_per_item: bool,
        gamma_prior_loc: float,
        gamma_prior_scale: float,
    ) -> None:
        if gamma_prior_scale <= 0.0:
            raise ValueError(
                f"gamma_prior_scale must be > 0, got {gamma_prior_scale!r}"
            )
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
        self.gamma_per_item = gamma_per_item
        self.gamma_prior_loc = gamma_prior_loc
        self.gamma_prior_scale = gamma_prior_scale

    @jt.jaxtyped(typechecker=beartype)
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> ZoiBeta3IrtResult:
        """Fit zero-and-one-inflated Beta3-IRT and rank subjects by latent ability.

        Returns subjects best-first. theta and delta land in (0, 1) (via
        sigmoid of the logit-space guide), gamma rides on
        ``discriminations`` under per-item mode, and pi0 / pi1 always
        land on ``pi0_loc`` / ``pi1_loc``.
        """
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        assert ((response_matrix >= 0.0) & (response_matrix <= 1.0)).all(), (
            "response_matrix entries must lie in [0, 1] for the Beta likelihood"
        )

        set_seed(self.seed)
        pyro.clear_param_store()
        dev = torch.device(self.device)

        S, N = response_matrix.shape
        is_zero_np = (response_matrix <= _ZERO_CUTOFF).astype(np.float32)
        is_one_np = (response_matrix >= _ONE_CUTOFF).astype(np.float32)
        clipped = np.clip(response_matrix, _EPS, 1.0 - _EPS).astype(np.float32)
        data = torch.tensor(clipped, dtype=torch.float32, device=dev)
        is_zero = torch.tensor(is_zero_np, dtype=torch.float32, device=dev)
        is_one = torch.tensor(is_one_np, dtype=torch.float32, device=dev)

        # Data-informed Beta prior on delta_n, computed on INTERIOR cells
        # only so neither spike leaks into the difficulty prior. A
        # min-clamp keeps the Beta non-degenerate on routes that are
        # 100% boundary in this dataset (rare but possible).
        is_cont = 1.0 - is_zero - is_one
        delta_prior_alpha = ((1.0 - data) * is_cont).sum(dim=0).clamp(min=1.0)
        delta_prior_beta = (data * is_cont).sum(dim=0).clamp(min=1.0)

        model_fn, guide_fn = _build_model(
            S,
            N,
            dev,
            delta_prior_alpha,
            delta_prior_beta,
            self.gamma_per_item,
            self.gamma_prior_loc,
            self.gamma_prior_scale,
        )

        optim = pyro.optim.ClippedAdam(
            {"lr": self.lr, "lrd": self.lr_decay, "clip_norm": self.clip_norm}
        )
        elbo = JitTrace_ELBO(
            num_particles=self.num_particles,
            vectorize_particles=self.vectorize_particles,
        )
        svi = SVI(model_fn, guide_fn, optim, loss=elbo)

        guide_fn(data, is_zero, is_one)

        if self.average_iterate_tail_percentage is not None:
            tail_len = int(np.ceil(self.epochs * self.average_iterate_tail_percentage))
            tail_start: int | None = self.epochs - tail_len
        else:
            tail_start = None

        best_loss = float("inf")
        best_params: dict[str, torch.Tensor] = {}
        sum_params: dict[str, torch.Tensor] = {}
        tail_count = 0
        for epoch in range(self.epochs):
            loss = svi.step(data, is_zero, is_one)
            if loss < best_loss:
                best_loss = loss
                if tail_start is None:
                    for name in _SURFACED:
                        best_params[name] = pyro.param(name).detach().cpu().clone()
            if tail_start is not None and epoch >= tail_start:
                for name in _SURFACED:
                    p = pyro.param(name).detach().cpu().clone()
                    if name in sum_params:
                        sum_params[name].add_(p)
                    else:
                        sum_params[name] = p
                tail_count += 1
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                log.info(
                    f"ZoiBeta3Irt epoch {epoch + 1}/{self.epochs}  loss: {loss:.4f}"
                )

        self.min_train_loss = best_loss

        if tail_start is not None:
            final_params = {name: sum_params[name] / tail_count for name in _SURFACED}
            # Evaluate the loss at the averaged params so the
            # *returned* fit's best_loss matches its parameters, while
            # self.min_train_loss preserves the optimization minimum.
            original_params = {
                name: pyro.param(name).detach().clone() for name in _SURFACED
            }
            with torch.no_grad():
                for name in _SURFACED:
                    current = pyro.param(name)
                    current.copy_(final_params[name].to(current))
            try:
                _ = svi.evaluate_loss(data, is_zero, is_one)
            finally:
                with torch.no_grad():
                    for name in _SURFACED:
                        pyro.param(name).copy_(original_params[name])
        else:
            final_params = best_params

        # Surface gamma posterior. With per-item gamma_n, ride the
        # discriminations slot on the result.
        if self.gamma_per_item:
            discriminations = final_params["gamma_loc"].numpy().astype(np.float32)
            discrimination_uncertainty = (
                final_params["gamma_scale"].numpy().astype(np.float32)
            )
            gamma_loc_out: float | None = None
            gamma_scale_out: float | None = None
            log.info(
                f"ZoiBeta3Irt fitted per-item gamma: "
                f"mean loc={float(discriminations.mean()):.4f}, "
                f"mean scale={float(discrimination_uncertainty.mean()):.4f}"
            )
        else:
            gamma_loc_out = float(final_params["gamma_loc"])
            gamma_scale_out = float(final_params["gamma_scale"])
            discriminations = None
            discrimination_uncertainty = None
            log.info(
                f"ZoiBeta3Irt fitted gamma: "
                f"loc={gamma_loc_out:.4f}, scale={gamma_scale_out:.4f}"
            )

        # pi0 / pi1 posteriors: per-item arrays surfaced on the result
        # (cannot share discriminations with gamma_n).
        loc_logit_pi0 = final_params["logit_pi0_loc"].numpy()
        scale_logit_pi0 = final_params["logit_pi0_scale"].numpy()
        pi0_loc = expit(loc_logit_pi0)
        pi0_scale = pi0_loc * (1.0 - pi0_loc) * scale_logit_pi0
        loc_logit_pi1 = final_params["logit_pi1_loc"].numpy()
        scale_logit_pi1 = final_params["logit_pi1_scale"].numpy()
        pi1_loc = expit(loc_logit_pi1)
        pi1_scale = pi1_loc * (1.0 - pi1_loc) * scale_logit_pi1
        pi0_loc_out = pi0_loc.astype(np.float32)
        pi0_scale_out = pi0_scale.astype(np.float32)
        pi1_loc_out = pi1_loc.astype(np.float32)
        pi1_scale_out = pi1_scale.astype(np.float32)
        log.info(
            f"ZoiBeta3Irt fitted per-item pi0: "
            f"mean={float(pi0_loc_out.mean()):.4f}, "
            f"min={float(pi0_loc_out.min()):.4f}, "
            f"max={float(pi0_loc_out.max()):.4f}"
        )
        log.info(
            f"ZoiBeta3Irt fitted per-item pi1: "
            f"mean={float(pi1_loc_out.mean()):.4f}, "
            f"min={float(pi1_loc_out.min()):.4f}, "
            f"max={float(pi1_loc_out.max()):.4f}"
        )

        # Point estimates: push posterior means through sigmoid back to
        # (0, 1) for theta and delta.
        theta_loc = final_params["theta_loc"]
        delta_loc = final_params["delta_loc"]
        abilities = torch.sigmoid(theta_loc).numpy()
        difficulty = torch.sigmoid(delta_loc).numpy()
        # Delta-method on theta / delta std (logit-space Normal) to (0, 1).
        theta_scale = final_params["theta_scale"].numpy()
        delta_scale = final_params["delta_scale"].numpy()
        ability_std = (abilities * (1.0 - abilities) * theta_scale).astype(np.float32)
        difficulty_std = (difficulty * (1.0 - difficulty) * delta_scale).astype(
            np.float32
        )

        # Best subjects first.
        order = np.argsort(-abilities)

        # Recompute total NLL under fitted point estimates so best_loss
        # is a proper sum-of-cells number comparable across runs even
        # under the JIT-fudged SVI ELBO.
        mu_alpha, mu_beta = _build_natural_alpha_beta(
            abilities,
            difficulty,
            final_params["gamma_loc"].numpy(),
            self.gamma_per_item,
        )
        pi0_clipped = np.clip(pi0_loc[None, :], 1e-12, 1.0 - 1e-12)
        pi1_clipped = np.clip(pi1_loc[None, :], 1e-12, 1.0 - 1e-12)
        log_pi0 = np.log(pi0_clipped)
        log_1m_pi0 = np.log1p(-pi0_clipped)
        log_pi1 = np.log(pi1_clipped)
        log_1m_pi1 = np.log1p(-pi1_clipped)
        beta_log_pdf = (
            (mu_alpha - 1.0) * np.log(clipped)
            + (mu_beta - 1.0) * np.log(1.0 - clipped)
            - betaln(mu_alpha, mu_beta)
        )
        is_cont_np = 1.0 - is_zero_np - is_one_np
        log_lik = (
            is_zero_np * log_pi0
            + is_one_np * (log_1m_pi0 + log_pi1)
            + is_cont_np * (log_1m_pi0 + log_1m_pi1 + beta_log_pdf)
        )
        # NLL at the fitted point estimates. (For SVI runs this is
        # closer to a "comparable" loss than the ELBO, since ELBO mixes
        # likelihood and KL terms.)
        best_loss = -float(log_lik.sum())

        return ZoiBeta3IrtResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order],
            item_ids=list(item_ids),
            difficulties=difficulty.astype(np.float32),
            score_uncertainty=ability_std[order],
            difficulty_uncertainty=difficulty_std,
            discriminations=discriminations,
            discrimination_uncertainty=discrimination_uncertainty,
            best_loss=best_loss,
            gamma_loc=gamma_loc_out,
            gamma_scale=gamma_scale_out,
            pi0_loc=pi0_loc_out,
            pi0_scale=pi0_scale_out,
            pi1_loc=pi1_loc_out,
            pi1_scale=pi1_scale_out,
        )


def _build_natural_alpha_beta(
    theta: np.ndarray,
    delta: np.ndarray,
    gamma_loc: np.ndarray,
    gamma_per_item: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Beta3 alpha/beta on the natural scale, used for the post-hoc NLL.

    gamma_loc is a 0-d array under global gamma and length-N under
    per-item gamma; broadcast accordingly.
    """
    t = np.clip(theta, _EPS, 1 - _EPS)[:, None]
    d = np.clip(delta, _EPS, 1 - _EPS)[None, :]
    if gamma_per_item:
        g = np.asarray(gamma_loc)[None, :]
    else:
        g = float(gamma_loc)
    alpha = np.maximum((t / d) ** g, _EPS)
    beta = np.maximum(((1 - t) / (1 - d)) ** g, _EPS)
    return alpha, beta


def _build_model(
    S: int,
    N: int,
    dev: torch.device,
    delta_prior_alpha: torch.Tensor,
    delta_prior_beta: torch.Tensor,
    gamma_per_item: bool,
    gamma_prior_loc: float,
    gamma_prior_scale: float,
) -> tuple[
    Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
    Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
]:
    """Beta3 ZOIB model and guide.

    Mirrors beta3_irt's theta/delta/gamma sampling and adds two
    Bernoulli-at-boundary branches with per-item pi0 / pi1. The
    likelihood is emitted via pyro.factor so the mixture log-prob is
    added to the trace directly without needing a custom Distribution.
    """

    def model(data: torch.Tensor, is_zero: torch.Tensor, is_one: torch.Tensor) -> None:
        theta = pyro.sample(
            "theta",
            dist.Beta(torch.ones(S, device=dev), torch.ones(S, device=dev)).to_event(1),
        )
        delta = pyro.sample(
            "delta",
            dist.Beta(delta_prior_alpha, delta_prior_beta).to_event(1),
        )
        gamma = _sample_gamma(
            dev, gamma_per_item, N, gamma_prior_loc, gamma_prior_scale
        )
        logit_pi0 = _sample_logit("logit_pi0", dev, N)
        logit_pi1 = _sample_logit("logit_pi1", dev, N)
        _emit_likelihood(
            theta,
            delta,
            gamma,
            logit_pi0,
            logit_pi1,
            data,
            is_zero,
            is_one,
            gamma_per_item,
        )

    def guide(data: torch.Tensor, is_zero: torch.Tensor, is_one: torch.Tensor) -> None:
        _logit_normal_guide(S, N, dev)
        _gamma_guide(dev, gamma_per_item, N, gamma_prior_loc)
        _inflation_logit_guide("logit_pi0", N, dev)
        _inflation_logit_guide("logit_pi1", N, dev)

    return model, guide


def _sample_gamma(
    dev: torch.device,
    gamma_per_item: bool,
    N: int,
    gamma_prior_loc: float,
    gamma_prior_scale: float,
) -> torch.Tensor:
    """Sample the discrimination exponent under its Normal prior."""
    loc = torch.tensor(gamma_prior_loc, device=dev)
    scale = torch.tensor(gamma_prior_scale, device=dev)
    if gamma_per_item:
        return pyro.sample(
            "gamma",
            dist.Normal(loc, scale).expand([N]).to_event(1),
        )
    return pyro.sample("gamma", dist.Normal(loc, scale))


def _sample_logit(site_name: str, dev: torch.device, N: int) -> torch.Tensor:
    """Sample logit_pi0 / logit_pi1 [N] under a fixed Normal(0, 1) prior."""
    loc = torch.tensor(0.0, device=dev)
    scale = torch.tensor(1.0, device=dev)
    return pyro.sample(site_name, dist.Normal(loc, scale).expand([N]).to_event(1))


def _gamma_guide(
    dev: torch.device, gamma_per_item: bool, N: int, gamma_prior_loc: float
) -> None:
    """Mean-field Normal posterior on the discrimination exponent."""
    init_scale = float(F.softplus(torch.tensor(0.5)))
    if gamma_per_item:
        gamma_loc = pyro.param(
            "gamma_loc", torch.full((N,), gamma_prior_loc, device=dev)
        )
        gamma_scale = pyro.param(
            "gamma_scale",
            torch.full((N,), init_scale, device=dev),
            constraint=dist.constraints.positive,
        )
        pyro.sample("gamma", dist.Normal(gamma_loc, gamma_scale).to_event(1))
        return
    gamma_loc = pyro.param("gamma_loc", torch.tensor(gamma_prior_loc, device=dev))
    gamma_scale = pyro.param(
        "gamma_scale",
        torch.tensor(init_scale, device=dev),
        constraint=dist.constraints.positive,
    )
    pyro.sample("gamma", dist.Normal(gamma_loc, gamma_scale))


def _inflation_logit_guide(site_name: str, N: int, dev: torch.device) -> None:
    """Mean-field Normal posterior on logit_pi0 / logit_pi1 [N]."""
    loc_name = f"{site_name}_loc"
    scale_name = f"{site_name}_scale"
    loc = pyro.param(loc_name, torch.zeros(N, device=dev))
    scale = pyro.param(
        scale_name,
        torch.full((N,), 0.1, device=dev),
        constraint=dist.constraints.positive,
    )
    pyro.sample(site_name, dist.Normal(loc, scale).to_event(1))


def _emit_likelihood(
    theta: torch.Tensor,
    delta: torch.Tensor,
    gamma: torch.Tensor,
    logit_pi0: torch.Tensor,
    logit_pi1: torch.Tensor,
    data: torch.Tensor,
    is_zero: torch.Tensor,
    is_one: torch.Tensor,
    gamma_per_item: bool,
) -> None:
    """Zero-and-one-inflated Beta3 likelihood emitted via pyro.factor.

    Per-cell log-lik (Ospina-Ferrari ZOIB):
        z0 * log(pi0)                            (zero-spike branch)
      + z1 * (log(1 - pi0) + log(pi1))            (one-spike branch)
      + (1 - z0 - z1) * (log(1 - pi0) + log(1 - pi1) + log Beta(x; alpha, beta))
                                                  (continuous branch)
    where alpha = (theta/delta)**gamma and beta = ((1-theta)/(1-delta))**gamma.
    Lower-clamps the post-power concentrations strictly positive; the
    (_EPS, 1 - _EPS) clipping on theta and delta caps the pre-power
    ratio at (1 - _EPS) / _EPS.
    """
    t = theta.unsqueeze(-1).clamp(_EPS, 1 - _EPS)
    d = delta.unsqueeze(-2).clamp(_EPS, 1 - _EPS)
    if gamma_per_item:
        g = gamma.unsqueeze(-2)
    else:
        g = gamma[..., None, None]
    alpha = (t / d).pow(g).clamp(min=_EPS)
    beta_param = ((1 - t) / (1 - d)).pow(g).clamp(min=_EPS)

    logit_pi0_b = logit_pi0.unsqueeze(-2)
    logit_pi1_b = logit_pi1.unsqueeze(-2)
    log_pi0 = F.logsigmoid(logit_pi0_b)
    log_1m_pi0 = F.logsigmoid(-logit_pi0_b)
    log_pi1 = F.logsigmoid(logit_pi1_b)
    log_1m_pi1 = F.logsigmoid(-logit_pi1_b)

    log_beta = dist.Beta(alpha, beta_param).log_prob(data)
    is_cont = 1.0 - is_zero - is_one
    log_lik = (
        is_zero * log_pi0
        + is_one * (log_1m_pi0 + log_pi1)
        + is_cont * (log_1m_pi0 + log_1m_pi1 + log_beta)
    )
    pyro.factor("obs", log_lik.sum(dim=(-2, -1)))


def _logit_normal_guide(S: int, N: int, dev: torch.device) -> None:
    """Mean-field logit-Normal posterior on theta and delta.

    Same recipe as beta3_irt: small random init on the logit-space loc
    and softplus(1) on the scale, both surfaced for tail averaging.
    """
    theta_loc = pyro.param("theta_loc", torch.randn(S, device=dev) * 0.01)
    theta_scale = pyro.param(
        "theta_scale",
        F.softplus(torch.ones(S, device=dev)),
        constraint=dist.constraints.positive,
    )
    pyro.sample(
        "theta",
        dist.TransformedDistribution(
            dist.Normal(theta_loc, theta_scale).to_event(1),
            [dist.transforms.SigmoidTransform()],
        ),
    )
    delta_loc = pyro.param("delta_loc", torch.randn(N, device=dev) * 0.01)
    delta_scale = pyro.param(
        "delta_scale",
        F.softplus(torch.ones(N, device=dev)),
        constraint=dist.constraints.positive,
    )
    pyro.sample(
        "delta",
        dist.TransformedDistribution(
            dist.Normal(delta_loc, delta_scale).to_event(1),
            [dist.transforms.SigmoidTransform()],
        ),
    )
