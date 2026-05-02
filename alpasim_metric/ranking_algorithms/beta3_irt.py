"""Beta3-IRT ranking using Pyro variational inference."""

from __future__ import annotations

import logging
from collections.abc import Callable

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pyro
import pyro.distributions as dist
import torch
from beartype import beartype
from pyro.infer import SVI, JitTrace_ELBO

from alpasim_metric.common.help import set_seed
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)

log = logging.getLogger(__name__)

_EPS = 1e-6
_PRIORS = ("vague", "hierarchical")
# Surfaced guide params eligible for tail averaging. Hyperprior guide
# params (loc_mu_*, scale_mu_*, alpha_*_h, beta_*_h) are global scalars
# that converge fast and are intentionally excluded; gamma_loc /
# gamma_scale are surfaced because the discrimination posterior moves
# slowly under the Beta likelihood and benefits from tail averaging.
_SURFACED = (
    "theta_loc",
    "theta_scale",
    "delta_loc",
    "delta_scale",
    "gamma_loc",
    "gamma_scale",
)


class Beta3Irt(RankingAlgorithm):
    """Rank subjects using the Beta^3-IRT model.

    Continuous scores in (0, 1) are modelled directly, with no
    binarization step. Per-item discrimination is collapsed to a single
    global gamma shared across all items (a scaled-down version of the
    AISTATS paper's per-item gamma_n, identifiable at moderate S even
    when per-item gamma is not).

    Args:
        epochs: Number of SVI iterations.
        lr: Initial learning rate for the Adam optimizer.
        lr_decay: Per-epoch exponential decay factor (gamma in
            pyro.optim.ExponentialLR), applied via ClippedAdam's `lrd`.
            Set to 1.0 for no decay.
        priors: Prior family. "vague" uses uniform Beta(1, 1) on both
            theta and delta. "hierarchical" puts a Normal(0, 1e6)
            hyperprior on the logit-space population mean and Gamma(1, 1)
            on the inverse-scale of each axis, then samples logit(theta)
            and logit(delta) from the pooled Normal and squashes back
            to (0, 1) via SigmoidTransform.
        log_every: Log training progress every N epochs.
        seed: Random seed for reproducibility.
        device: Torch device string, e.g. "cpu" or "cuda".
        num_particles: MC samples per ELBO gradient. Higher reduces
            gradient noise (and seed-to-seed scatter) at linear cost.
        vectorize_particles: Vectorize the num_particles samples into a
            batch dimension instead of a Python loop. Faster when
            num_particles > 1; ignored when num_particles == 1.
        clip_norm: Per-step gradient-norm clip applied by ClippedAdam.
            Loose values (e.g. 10) only kick in on rare exploding-gradient
            draws; tight values (e.g. 1) regularize every step.
        average_iterate_tail_percentage: If set in (0, 1], take the
            iterate average of the surfaced guide params over the last
            fraction of epochs instead of snapshotting the lowest-ELBO
            step. Tail averaging cancels SVI gradient noise; the
            lowest-ELBO step is just the luckiest noise draw under
            stochastic ELBO. Typical values: 0.1-0.2. None preserves
            py-irt's best-loss snapshot.
        gamma_prior_loc: Prior mean of the single global discrimination
            exponent. The paper's recipe is 1.0; positive prior mean
            breaks the (theta, delta, gamma) sign symmetry. Set
            gamma_prior_scale very small to effectively pin gamma at
            this value.
        gamma_prior_scale: Prior std of the global discrimination
            exponent under Normal(gamma_prior_loc, gamma_prior_scale).
            Must be > 0; the paper uses 1.0.
    """

    @beartype
    def __init__(
        self,
        epochs: int,
        lr: float,
        lr_decay: float,
        priors: str,
        log_every: int,
        seed: int,
        device: str,
        num_particles: int,
        vectorize_particles: bool,
        clip_norm: float,
        average_iterate_tail_percentage: float | None,
        gamma_prior_loc: float,
        gamma_prior_scale: float,
    ) -> None:
        if priors not in _PRIORS:
            raise ValueError(f"priors must be one of {_PRIORS}, got {priors!r}")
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
        self.priors = priors
        self.log_every = log_every
        self.seed = seed
        self.device = device
        self.num_particles = num_particles
        self.vectorize_particles = vectorize_particles
        self.clip_norm = clip_norm
        self.average_iterate_tail_percentage = average_iterate_tail_percentage
        self.gamma_prior_loc = gamma_prior_loc
        self.gamma_prior_scale = gamma_prior_scale

    @jt.jaxtyped(typechecker=beartype)
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> RankingResult:
        """Fit Beta3-IRT and rank subjects by latent ability.

        response_matrix entries must lie in [0, 1] (the Beta likelihood
        is undefined outside that range). Returns subjects best-first;
        difficulties are in caller-provided item_ids order. Both
        score_uncertainty and difficulty_uncertainty are populated from
        the Pyro guide's posterior std.
        """
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        assert ((response_matrix >= 0.0) & (response_matrix <= 1.0)).all(), (
            "response_matrix entries must lie in [0, 1] for the Beta likelihood"
        )

        # Reset Pyro state. Param names are reused across runs, so any
        # stale tensors from a previous fit would otherwise leak in.
        set_seed(self.seed)
        pyro.clear_param_store()
        dev = torch.device(self.device)

        S, N = response_matrix.shape
        # Clamp away from {0, 1} to keep the Beta likelihood finite.
        data = torch.tensor(
            np.clip(response_matrix, _EPS, 1.0 - _EPS),
            dtype=torch.float32,
            device=dev,
        )

        if self.priors == "vague":
            model_fn, guide_fn = _build_vague(
                S, N, dev, self.gamma_prior_loc, self.gamma_prior_scale
            )
        else:
            model_fn, guide_fn = _build_hierarchical(
                S, N, dev, self.gamma_prior_loc, self.gamma_prior_scale
            )

        # ClippedAdam: plain Adam (matches the original Beta3-IRT recipe)
        # plus gradient-norm clipping before each update, guarding against
        # the rare exploding-gradient draws the Beta likelihood can produce.
        optim = pyro.optim.ClippedAdam(
            {"lr": self.lr, "lrd": self.lr_decay, "clip_norm": self.clip_norm}
        )
        elbo = JitTrace_ELBO(
            num_particles=self.num_particles,
            vectorize_particles=self.vectorize_particles,
        )
        svi = SVI(model_fn, guide_fn, optim, loss=elbo)

        # Touch the guide once so every param is registered before we
        # start snapshotting params.
        guide_fn(data)

        # tail_start = first epoch index whose params join the iterate
        # average. ceil so a tiny fraction still includes >=1 step.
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
            loss = svi.step(data)

            if loss < best_loss:
                best_loss = loss
                if tail_start is None:
                    # Match py-irt: the SVI step with lowest training loss
                    # wins, not the last. Detach + clone so subsequent steps
                    # do not mutate the snapshot in place.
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
                log.info(f"Beta3-IRT epoch {epoch + 1}/{self.epochs}  loss: {loss:.4f}")

        self.min_train_loss = best_loss

        if tail_start is not None:
            final_params = {name: sum_params[name] / tail_count for name in _SURFACED}

            # When tail averaging is enabled, the returned parameters are not
            # the parameters from the minimum-loss training step. Evaluate the
            # loss at the averaged parameters so self.best_loss matches the
            # returned fit, while still preserving the optimization minimum
            # separately in self.min_train_loss.
            original_params = {
                name: pyro.param(name).detach().clone() for name in _SURFACED
            }
            with torch.no_grad():
                for name in _SURFACED:
                    current = pyro.param(name)
                    current.copy_(final_params[name].to(current))
            try:
                self.best_loss = svi.evaluate_loss(data)
            finally:
                with torch.no_grad():
                    for name in _SURFACED:
                        pyro.param(name).copy_(original_params[name])
        else:
            final_params = best_params
            self.best_loss = best_loss

        # Surface the discrimination posterior so callers (and the
        # downstream __main__ saver) can persist it. gamma lives on the
        # real line, so no transform; the posterior std is gamma_scale.
        self.gamma_posterior_loc = float(final_params["gamma_loc"])
        self.gamma_posterior_scale = float(final_params["gamma_scale"])
        log.info(
            f"Beta3-IRT fitted gamma: "
            f"loc={self.gamma_posterior_loc:.4f}, "
            f"scale={self.gamma_posterior_scale:.4f}"
        )

        # Point estimates: push the posterior means through sigmoid to
        # land back in the (0, 1) space the model uses.
        abilities = torch.sigmoid(final_params["theta_loc"]).numpy()
        difficulty = torch.sigmoid(final_params["delta_loc"]).numpy()

        # Posterior std. theta and delta live in logit space (pre-sigmoid
        # Normal). Propagate to the (0, 1) display space via the delta
        # method: std(sigmoid(x)) ~= sigmoid(x) * (1 - sigmoid(x)) * std(x).
        theta_scale = final_params["theta_scale"].numpy()
        delta_scale = final_params["delta_scale"].numpy()
        ability_std = (abilities * (1.0 - abilities) * theta_scale).astype(np.float32)
        difficulty_std = (difficulty * (1.0 - difficulty) * delta_scale).astype(
            np.float32
        )

        # Best subjects first.
        order = np.argsort(-abilities)

        return RankingResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order],
            item_ids=list(item_ids),
            difficulties=difficulty.astype(np.float32),
            score_uncertainty=ability_std[order],
            difficulty_uncertainty=difficulty_std,
        )


def _build_vague(
    S: int,
    N: int,
    dev: torch.device,
    gamma_prior_loc: float,
    gamma_prior_scale: float,
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Vague-prior beta3: independent Beta(1, 1) on each theta_s and delta_n.

    No pooling across subjects or items. Matches the paper's default
    setting modulo collapsing per-item gamma_n to a single global gamma.
    """

    def model(data: torch.Tensor) -> None:
        theta = pyro.sample(
            "theta",
            dist.Beta(torch.ones(S, device=dev), torch.ones(S, device=dev)).to_event(1),
        )
        delta = pyro.sample(
            "delta",
            dist.Beta(torch.ones(N, device=dev), torch.ones(N, device=dev)).to_event(1),
        )
        gamma = _sample_gamma(dev, gamma_prior_loc, gamma_prior_scale)
        _emit_likelihood(theta, delta, gamma, data)

    def guide(data: torch.Tensor) -> None:
        _logit_normal_guide(S, N, dev)
        _gamma_guide(dev, gamma_prior_loc)

    return model, guide


def _build_hierarchical(
    S: int,
    N: int,
    dev: torch.device,
    gamma_prior_loc: float,
    gamma_prior_scale: float,
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Hierarchical beta3: logit-space Normal pool over each axis.

    Mirrors 1PL's hierarchical recipe with Normal(0, 1e6) on each
    population mean and Gamma(1, 1) on the inverse-scale. Sigma is taken
    as 1/u (matching py-irt parity with 1PL), not 1/sqrt(u). theta and
    delta are sampled in logit space via Normal(mu, sigma) and squashed
    back to (0, 1) by SigmoidTransform so the downstream Beta likelihood
    sees valid (0, 1) values.
    """

    def model(data: torch.Tensor) -> None:
        zero = torch.tensor(0.0, device=dev)
        big = torch.tensor(1.0e6, device=dev)
        one = torch.tensor(1.0, device=dev)

        mu_theta = pyro.sample("mu_theta", dist.Normal(zero, big))
        u_theta = pyro.sample("u_theta", dist.Gamma(one, one))
        mu_delta = pyro.sample("mu_delta", dist.Normal(zero, big))
        u_delta = pyro.sample("u_delta", dist.Gamma(one, one))

        # Unsqueeze so the broadcast preserves any leading particle dim
        # that vectorize_particles=True introduces; .expand collapses
        # the K batch into K x S without erroring when K != S.
        mu_t = mu_theta.unsqueeze(-1)
        sigma_t = (1.0 / u_theta).unsqueeze(-1)
        theta = pyro.sample(
            "theta",
            dist.TransformedDistribution(
                dist.Normal(mu_t, sigma_t).expand(mu_theta.shape + (S,)).to_event(1),
                [dist.transforms.SigmoidTransform()],
            ),
        )
        mu_d = mu_delta.unsqueeze(-1)
        sigma_d = (1.0 / u_delta).unsqueeze(-1)
        delta = pyro.sample(
            "delta",
            dist.TransformedDistribution(
                dist.Normal(mu_d, sigma_d).expand(mu_delta.shape + (N,)).to_event(1),
                [dist.transforms.SigmoidTransform()],
            ),
        )
        gamma = _sample_gamma(dev, gamma_prior_loc, gamma_prior_scale)
        _emit_likelihood(theta, delta, gamma, data)

    def guide(data: torch.Tensor) -> None:
        # Hyperposteriors are global scalars and not surfaced for tail
        # averaging; they typically converge well before the tail window.
        loc_mu_theta = pyro.param("loc_mu_theta", torch.tensor(0.0, device=dev))
        scale_mu_theta = pyro.param(
            "scale_mu_theta",
            torch.tensor(1.0e2, device=dev),
            constraint=dist.constraints.positive,
        )
        alpha_theta_h = pyro.param(
            "alpha_theta_h",
            torch.tensor(1.0, device=dev),
            constraint=dist.constraints.positive,
        )
        beta_theta_h = pyro.param(
            "beta_theta_h",
            torch.tensor(1.0, device=dev),
            constraint=dist.constraints.positive,
        )
        loc_mu_delta = pyro.param("loc_mu_delta", torch.tensor(0.0, device=dev))
        scale_mu_delta = pyro.param(
            "scale_mu_delta",
            torch.tensor(1.0e2, device=dev),
            constraint=dist.constraints.positive,
        )
        alpha_delta_h = pyro.param(
            "alpha_delta_h",
            torch.tensor(1.0, device=dev),
            constraint=dist.constraints.positive,
        )
        beta_delta_h = pyro.param(
            "beta_delta_h",
            torch.tensor(1.0, device=dev),
            constraint=dist.constraints.positive,
        )
        pyro.sample("mu_theta", dist.Normal(loc_mu_theta, scale_mu_theta))
        pyro.sample("u_theta", dist.Gamma(alpha_theta_h, beta_theta_h))
        pyro.sample("mu_delta", dist.Normal(loc_mu_delta, scale_mu_delta))
        pyro.sample("u_delta", dist.Gamma(alpha_delta_h, beta_delta_h))

        _logit_normal_guide(S, N, dev)
        _gamma_guide(dev, gamma_prior_loc)

    return model, guide


def _sample_gamma(
    dev: torch.device, gamma_prior_loc: float, gamma_prior_scale: float
) -> torch.Tensor:
    """Sample the global discrimination exponent under its Normal prior."""
    return pyro.sample(
        "gamma",
        dist.Normal(
            torch.tensor(gamma_prior_loc, device=dev),
            torch.tensor(gamma_prior_scale, device=dev),
        ),
    )


def _gamma_guide(dev: torch.device, gamma_prior_loc: float) -> None:
    """Mean-field Normal posterior on the global gamma scalar.

    Initializing gamma_loc at the prior mean lets the posterior settle
    near the paper's gamma = 1 starting point and keeps the (theta,
    delta, gamma) sign-symmetry broken from epoch 0.
    """
    gamma_loc = pyro.param("gamma_loc", torch.tensor(gamma_prior_loc, device=dev))
    gamma_scale = pyro.param(
        "gamma_scale",
        torch.tensor(0.1, device=dev),
        constraint=dist.constraints.positive,
    )
    pyro.sample("gamma", dist.Normal(gamma_loc, gamma_scale))


def _emit_likelihood(
    theta: torch.Tensor,
    delta: torch.Tensor,
    gamma: torch.Tensor,
    data: torch.Tensor,
) -> None:
    """Beta likelihood with a single global discrimination exponent.

    `gamma` is broadcast to match the (..., S, N) ratio shape via two
    trailing axes. Lower-clamps the post-power concentrations strictly
    positive; the (_EPS, 1 - _EPS) clipping on theta and delta caps the
    pre-power ratio at (1 - _EPS) / _EPS.
    """
    t = theta.unsqueeze(-1).clamp(_EPS, 1 - _EPS)  # [..., S, 1]
    d = delta.unsqueeze(-2).clamp(_EPS, 1 - _EPS)  # [..., 1, N]
    g = gamma[..., None, None]
    alpha = (t / d).pow(g).clamp(min=_EPS)
    beta = ((1 - t) / (1 - d)).pow(g).clamp(min=_EPS)
    pyro.sample("obs", dist.Beta(alpha, beta).to_event(2), obs=data)


def _logit_normal_guide(S: int, N: int, dev: torch.device) -> None:
    """Mean-field logit-Normal posterior on theta and delta.

    Used by both vague and hierarchical guides; the per-subject and
    per-item params land in `_SURFACED` for tail averaging.
    """
    theta_loc = pyro.param("theta_loc", torch.randn(S, device=dev) * 0.01)
    theta_scale = pyro.param(
        "theta_scale",
        torch.nn.functional.softplus(torch.ones(S, device=dev)),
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
        torch.nn.functional.softplus(torch.ones(N, device=dev)),
        constraint=dist.constraints.positive,
    )
    pyro.sample(
        "delta",
        dist.TransformedDistribution(
            dist.Normal(delta_loc, delta_scale).to_event(1),
            [dist.transforms.SigmoidTransform()],
        ),
    )
