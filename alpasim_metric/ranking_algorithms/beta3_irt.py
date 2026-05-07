"""Beta3-IRT ranking using Pyro variational inference."""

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
from beartype import beartype
from pyro.infer import SVI, JitTrace_ELBO

from alpasim_metric.common.help import set_seed
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)

log = logging.getLogger(__name__)


@jt.jaxtyped(typechecker=beartype)
@dataclass
class Beta3IrtResult(RankingResult):
    """RankingResult specialization for Beta3-IRT.

    Adds the global discrimination posterior. Both ``gamma_loc`` and
    ``gamma_scale`` are None under per-item gamma (the per-item vector
    rides on ``RankingResult.discriminations``); they are floats on the
    real line under the global override and persist as ``gamma.txt``.
    """

    gamma_loc: float | None = None
    gamma_scale: float | None = None

    def save(self, directory: Path) -> None:
        super().save(directory)
        directory = Path(directory)
        if self.gamma_loc is not None:
            (directory / "gamma.txt").write_text(
                f"loc={self.gamma_loc:.6f}\nscale={self.gamma_scale:.6f}\n"
            )

    @classmethod
    def _base_kwargs(cls, directory: Path) -> dict[str, Any]:
        kwargs = super()._base_kwargs(directory)
        gamma_path = Path(directory) / "gamma.txt"
        if gamma_path.exists():
            kv = dict(
                line.strip().split("=")
                for line in gamma_path.read_text().splitlines()
                if "=" in line
            )
            kwargs["gamma_loc"] = float(kv["loc"])
            kwargs["gamma_scale"] = float(kv["scale"])
        return kwargs


_EPS = 1e-6
# Surfaced guide params eligible for tail averaging. gamma_loc /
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

    Continuous scores in (0, 1) are modelled directly. Following the
    AISTATS paper's reference implementation (yc14600/beta3_IRT), each
    theta_s gets a uniform Beta(1, 1) prior and each delta_n gets a
    data-informed Beta(sum_s(1 - r_sn), sum_s(r_sn)) prior whose mean
    is the per-item average error rate. The discrimination exponent
    gamma can be either a single global scalar shared across items (an
    identifiability-friendly variant at NavHard scale) or the paper's
    default per-item vector gamma_n.

    Attributes:
        RESULT_CLS: Typed result class returned by ``fit`` and used by
            ``RESULT_CLS.load(dir)`` to deserialize a run.

    Args:
        epochs: Number of SVI iterations.
        lr: Initial learning rate for the Adam optimizer.
        lr_decay: Per-epoch exponential decay factor (gamma in
            pyro.optim.ExponentialLR), applied via ClippedAdam's `lrd`.
            Set to 1.0 for no decay.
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
        gamma_per_item: If True, fit a per-item gamma_n vector matching
            the original AISTATS paper. Each gamma_n is iid
            Normal(gamma_prior_loc, gamma_prior_scale) under the prior.
            The fitted posterior surfaces on the result as
            ``discriminations`` / ``discrimination_uncertainty``. If
            False, fit a single global gamma scalar shared across items;
            the posterior is carried on the result as ``gamma_loc`` /
            ``gamma_scale`` (persisted as ``gamma.txt``).
        gamma_prior_loc: Prior mean of the discrimination exponent
            (shared by every gamma_n when ``gamma_per_item=True``). The
            paper's recipe is 1.0; positive prior mean breaks the
            (theta, delta, gamma) sign symmetry. Set gamma_prior_scale
            very small to effectively pin gamma at this value.
        gamma_prior_scale: Prior std of the discrimination exponent
            under Normal(gamma_prior_loc, gamma_prior_scale). Must be
            > 0; the paper uses 1.0.
    """

    RESULT_CLS = Beta3IrtResult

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
    ) -> Beta3IrtResult:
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

        # Data-informed Beta prior on delta_n: alpha_n = sum_s(1 - r_sn),
        # beta_n = sum_s(r_sn). Prior mean = mean error rate on item n.
        # Mirrors the reference impl's `Beta(sum(1-x), sum(x))` on delta.
        # The data clip above keeps every entry in [eps, 1-eps], so both
        # alpha and beta stay strictly positive even on all-pass / all-fail
        # columns and the Beta is non-degenerate.
        delta_prior_alpha = (1.0 - data).sum(dim=0)
        delta_prior_beta = data.sum(dim=0)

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
            # loss at the averaged parameters so best_loss matches the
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
                final_best_loss = float(svi.evaluate_loss(data))
            finally:
                with torch.no_grad():
                    for name in _SURFACED:
                        pyro.param(name).copy_(original_params[name])
        else:
            final_params = best_params
            final_best_loss = float(best_loss)

        # Surface the discrimination posterior. gamma lives on the real
        # line, so no transform; the posterior std is gamma_scale. With
        # per-item gamma_n it rides on Beta3IrtResult.discriminations
        # (matching 2PL's convention); with the global scalar, it lands
        # on gamma_loc / gamma_scale and is persisted as gamma.txt.
        if self.gamma_per_item:
            discriminations = final_params["gamma_loc"].numpy().astype(np.float32)
            discrimination_uncertainty = (
                final_params["gamma_scale"].numpy().astype(np.float32)
            )
            gamma_loc_out: float | None = None
            gamma_scale_out: float | None = None
            log.info(
                f"Beta3-IRT fitted per-item gamma: "
                f"mean loc={float(discriminations.mean()):.4f}, "
                f"mean scale={float(discrimination_uncertainty.mean()):.4f}"
            )
        else:
            gamma_loc_out = float(final_params["gamma_loc"])
            gamma_scale_out = float(final_params["gamma_scale"])
            discriminations = None
            discrimination_uncertainty = None
            log.info(
                f"Beta3-IRT fitted gamma: "
                f"loc={gamma_loc_out:.4f}, scale={gamma_scale_out:.4f}"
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

        return Beta3IrtResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order],
            item_ids=list(item_ids),
            difficulties=difficulty.astype(np.float32),
            score_uncertainty=ability_std[order],
            difficulty_uncertainty=difficulty_std,
            discriminations=discriminations,
            discrimination_uncertainty=discrimination_uncertainty,
            best_loss=final_best_loss,
            gamma_loc=gamma_loc_out,
            gamma_scale=gamma_scale_out,
        )


def _build_model(
    S: int,
    N: int,
    dev: torch.device,
    delta_prior_alpha: torch.Tensor,
    delta_prior_beta: torch.Tensor,
    gamma_per_item: bool,
    gamma_prior_loc: float,
    gamma_prior_scale: float,
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Beta3-IRT model and guide.

    Matches the AISTATS paper's reference implementation: uniform
    Beta(1, 1) on each theta_s, a data-informed Beta(failures, successes)
    on each delta_n, and a Normal(gamma_prior_loc, gamma_prior_scale) on
    the discrimination, either as a single global scalar or as a per-item
    vector depending on ``gamma_per_item``.
    """

    def model(data: torch.Tensor) -> None:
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
        _emit_likelihood(theta, delta, gamma, data, gamma_per_item)

    def guide(data: torch.Tensor) -> None:
        _logit_normal_guide(S, N, dev)
        _gamma_guide(dev, gamma_per_item, N, gamma_prior_loc)

    return model, guide


def _sample_gamma(
    dev: torch.device,
    gamma_per_item: bool,
    N: int,
    gamma_prior_loc: float,
    gamma_prior_scale: float,
) -> torch.Tensor:
    """Sample the discrimination exponent under its Normal prior.

    Returns a scalar when ``gamma_per_item`` is False, or a length-N iid
    Normal vector (one gamma_n per item) otherwise.
    """
    loc = torch.tensor(gamma_prior_loc, device=dev)
    scale = torch.tensor(gamma_prior_scale, device=dev)
    if gamma_per_item:
        return pyro.sample(
            "gamma",
            dist.Normal(loc, scale).expand([N]).to_event(1),
        )
    return pyro.sample("gamma", dist.Normal(loc, scale))


def _gamma_guide(
    dev: torch.device, gamma_per_item: bool, N: int, gamma_prior_loc: float
) -> None:
    """Mean-field Normal posterior on the discrimination exponent.

    Initializing gamma_loc at the prior mean lets the posterior settle
    near the paper's gamma = 1 starting point and keeps the (theta,
    delta, gamma) sign-symmetry broken from epoch 0. The 0.974 scale
    init mirrors the reference impl's ``softplus(0.5)`` on ``qa.scale``;
    a wider init helps the optimizer escape the gamma = 1 basin when the
    data prefer a different slope. The shape matches the model: a
    scalar under global gamma, a length-N vector under per-item gamma_n.
    """
    init_scale = float(torch.nn.functional.softplus(torch.tensor(0.5)))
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


def _emit_likelihood(
    theta: torch.Tensor,
    delta: torch.Tensor,
    gamma: torch.Tensor,
    data: torch.Tensor,
    gamma_per_item: bool,
) -> None:
    """Beta likelihood with global or per-item discrimination exponent.

    `gamma` is broadcast to match the (..., S, N) ratio shape: a scalar
    is unsqueezed twice to a [1, 1] tail, and a per-item [..., N] vector
    is unsqueezed once to a [1, N] tail so each item gets its own slope.
    Lower-clamps the post-power concentrations strictly positive; the
    (_EPS, 1 - _EPS) clipping on theta and delta caps the pre-power ratio
    at (1 - _EPS) / _EPS.
    """
    t = theta.unsqueeze(-1).clamp(_EPS, 1 - _EPS)  # [..., S, 1]
    d = delta.unsqueeze(-2).clamp(_EPS, 1 - _EPS)  # [..., 1, N]
    if gamma_per_item:
        g = gamma.unsqueeze(-2)  # [..., N] -> [..., 1, N]
    else:
        g = gamma[..., None, None]
    alpha = (t / d).pow(g).clamp(min=_EPS)
    beta = ((1 - t) / (1 - d)).pow(g).clamp(min=_EPS)
    pyro.sample("obs", dist.Beta(alpha, beta).to_event(2), obs=data)


def _logit_normal_guide(S: int, N: int, dev: torch.device) -> None:
    """Mean-field logit-Normal posterior on theta and delta.

    The per-subject and per-item params land in `_SURFACED` for tail
    averaging.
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
