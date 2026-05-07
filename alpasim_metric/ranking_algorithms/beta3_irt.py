"""Beta3-IRT ranking using Pyro variational inference."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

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

    Empty subclass: per-item discrimination alpha_n rides on
    RankingResult.discriminations (matching 2PL's convention), so no
    extra fields are needed. Kept as a named type so typed loaders can
    dispatch via Beta3IrtResult.load(dir).
    """


_EPS = 1e-6
# Paper-faithful Normal(1, 1) prior on the per-item discrimination
# exponent alpha_n (the AISTATS paper calls this gamma; we call it
# alpha to match this codebase's docs convention). Hardcoded because
# every prior run on this codebase has used the AISTATS recipe; nudging
# this would be an ablation, not a routine config knob, and is easier
# to do by editing here than by threading two Hydra args through every
# call site.
_ALPHA_PRIOR_LOC = 1.0
_ALPHA_PRIOR_SCALE = 1.0
# Surfaced guide params eligible for tail averaging. alpha_loc /
# alpha_scale are surfaced because the discrimination posterior moves
# slowly under the Beta likelihood and benefits from tail averaging.
_SURFACED = (
    "theta_loc",
    "theta_scale",
    "beta_loc",
    "beta_scale",
    "alpha_loc",
    "alpha_scale",
)
# Local / global parameter split mirroring the reference Hierarchy_SVI
# protocol in yc14600/beta3_IRT. The per-cell expectation
# E[X | theta, beta] is sensitive to (theta, beta), and the reference
# updates that block local_iter times for every one update of the
# per-item discrimination alpha. Guides land in `local` if they own a
# block of theta or beta parameters, in `global` if they own the
# discrimination block.
_LOCAL_PARAMS = ("theta_loc", "theta_scale", "beta_loc", "beta_scale")
_GLOBAL_PARAMS = ("alpha_loc", "alpha_scale")


class Beta3Irt(RankingAlgorithm):
    """Rank subjects using the Beta^3-IRT model.

    Continuous scores in (0, 1) are modelled directly. Following the
    AISTATS paper's reference implementation (yc14600/beta3_IRT), each
    theta_s gets a uniform Beta(1, 1) prior and each difficulty beta_n
    gets a data-informed Beta(sum_s(1 - r_sn), sum_s(r_sn)) prior whose
    mean is the per-item average error rate. The discrimination
    exponent alpha_n is a per-item vector, one per item, matching the
    paper's recipe (the paper calls this exponent gamma; we follow this
    codebase's docs convention and use alpha).

    Attributes:
        RESULT_CLS: Typed result class returned by fit and used by
            RESULT_CLS.load(dir) to deserialize a run.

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
        local_iter: Per outer epoch, run this many SVI steps that update
            only `_LOCAL_PARAMS` (theta and beta) before running one
            SVI step that updates only `_GLOBAL_PARAMS` (alpha). Mirrors
            yc14600/beta3_IRT's Hierarchy_SVI(local_iter=..., n_iter=...)
            protocol: theta and beta need many updates to converge from
            their near-uniform init while alpha settles fast from its
            prior mean of 1, so joint SVI under-trains theta / beta on
            data with weak per-subject signal. Set to 1 for plain joint
            SVI.

    The discrimination exponent alpha_n carries a fixed Normal(1, 1)
    prior (paper recipe); see the module-level _ALPHA_PRIOR_* constants
    if you ever need to ablate it.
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
        local_iter: int,
    ) -> None:
        if average_iterate_tail_percentage is not None and not (
            0.0 < average_iterate_tail_percentage <= 1.0
        ):
            raise ValueError(
                "average_iterate_tail_percentage must be in (0, 1] or None, "
                f"got {average_iterate_tail_percentage!r}"
            )
        if local_iter < 1:
            raise ValueError(f"local_iter must be >= 1, got {local_iter}")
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
        self.local_iter = local_iter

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

        # Data-informed Beta prior on beta_n (difficulty):
        # concentration1 = sum_s(1 - r_sn), concentration0 = sum_s(r_sn).
        # Prior mean = mean error rate on item n. Mirrors the reference
        # impl's `Beta(sum(1-x), sum(x))` on the difficulty. The data
        # clip above keeps every entry in [eps, 1-eps], so both
        # concentrations stay strictly positive even on all-pass /
        # all-fail columns and the Beta is non-degenerate.
        beta_prior_c1 = (1.0 - data).sum(dim=0)
        beta_prior_c0 = data.sum(dim=0)

        model_fn, guide_fn = _build_model(
            S,
            N,
            dev,
            beta_prior_c1,
            beta_prior_c0,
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
            # Reference (yc14600/beta3_IRT, Beta_IRT.fit): per outer
            # iteration, run local_iter SVI updates with the
            # discrimination block frozen, then one update with the
            # theta and beta block frozen. Toggling requires_grad on
            # the underlying leaf tensor stops Adam from stepping that
            # parameter while keeping it in the model and guide forward
            # pass, so the ELBO stays well-defined.
            _set_grad_enabled(_GLOBAL_PARAMS, False)
            for _ in range(self.local_iter):
                svi.step(data)
            _set_grad_enabled(_GLOBAL_PARAMS, True)
            _set_grad_enabled(_LOCAL_PARAMS, False)
            loss = svi.step(data)
            _set_grad_enabled(_LOCAL_PARAMS, True)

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

        # Surface the per-item alpha_n posterior on
        # Beta3IrtResult.discriminations (matching 2PL's convention).
        # alpha lives on the real line, so no transform; the posterior
        # std is alpha_scale.
        discriminations = final_params["alpha_loc"].numpy().astype(np.float32)
        discrimination_uncertainty = (
            final_params["alpha_scale"].numpy().astype(np.float32)
        )
        log.info(
            f"Beta3-IRT fitted per-item alpha: "
            f"mean loc={float(discriminations.mean()):.4f}, "
            f"mean scale={float(discrimination_uncertainty.mean()):.4f}"
        )

        # Point estimates: push the posterior means through sigmoid to
        # land back in the (0, 1) space the model uses.
        abilities = torch.sigmoid(final_params["theta_loc"]).numpy()
        difficulty = torch.sigmoid(final_params["beta_loc"]).numpy()

        # Posterior std. theta and beta live in logit space (pre-sigmoid
        # Normal). Propagate to the (0, 1) display space via the delta
        # method: std(sigmoid(x)) ~= sigmoid(x) * (1 - sigmoid(x)) * std(x).
        theta_scale = final_params["theta_scale"].numpy()
        beta_scale = final_params["beta_scale"].numpy()
        ability_std = (abilities * (1.0 - abilities) * theta_scale).astype(np.float32)
        difficulty_std = (difficulty * (1.0 - difficulty) * beta_scale).astype(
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
        )


def _set_grad_enabled(names: tuple[str, ...], enabled: bool) -> None:
    """Toggle requires_grad on the underlying unconstrained leaf tensors.

    `pyro.param(name)` returns a (possibly non-leaf) constrained tensor
    when `constraint=` is set; the actual leaf that the optimizer steps
    is exposed via `pyro.get_param_store().named_parameters()`. Touching
    requires_grad on that leaf is enough to make Adam skip the parameter
    on backward (param.grad stays None, optimizer ignores it) while
    leaving the parameter in the model and guide forward pass.
    """
    store = pyro.get_param_store()
    targets = set(names)
    for name, param in store.named_parameters():
        if name in targets:
            param.requires_grad_(enabled)


def _build_model(
    S: int,
    N: int,
    dev: torch.device,
    beta_prior_c1: torch.Tensor,
    beta_prior_c0: torch.Tensor,
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Beta3-IRT model and guide.

    Matches the AISTATS paper's reference implementation: uniform
    Beta(1, 1) on each theta_s, a data-informed Beta(failures, successes)
    on each beta_n (difficulty), and a Normal(_ALPHA_PRIOR_LOC,
    _ALPHA_PRIOR_SCALE) per-item prior on the discrimination exponent
    alpha_n.
    """

    def model(data: torch.Tensor) -> None:
        theta = pyro.sample(
            "theta",
            dist.Beta(torch.ones(S, device=dev), torch.ones(S, device=dev)).to_event(1),
        )
        beta = pyro.sample(
            "beta",
            dist.Beta(beta_prior_c1, beta_prior_c0).to_event(1),
        )
        alpha = _sample_alpha(dev, N)
        _emit_likelihood(theta, beta, alpha, data)

    def guide(data: torch.Tensor) -> None:
        _logit_normal_guide(S, N, dev)
        _alpha_guide(dev, N)

    return model, guide


def _sample_alpha(dev: torch.device, N: int) -> torch.Tensor:
    """Sample a length-N iid Normal vector alpha_n under the fixed prior."""
    loc = torch.tensor(_ALPHA_PRIOR_LOC, device=dev)
    scale = torch.tensor(_ALPHA_PRIOR_SCALE, device=dev)
    return pyro.sample(
        "alpha",
        dist.Normal(loc, scale).expand([N]).to_event(1),
    )


def _alpha_guide(dev: torch.device, N: int) -> None:
    """Mean-field Normal posterior on the per-item discrimination vector.

    Initializing alpha_loc at the prior mean lets the posterior settle
    near the paper's gamma = 1 starting point and keeps the (theta,
    beta, alpha) sign-symmetry broken from epoch 0. The 0.974 scale
    init mirrors the reference impl's softplus(0.5) on qa.scale;
    a wider init helps the optimizer escape the alpha = 1 basin when
    the data prefer a different slope.
    """
    init_scale = float(torch.nn.functional.softplus(torch.tensor(0.5)))
    alpha_loc = pyro.param("alpha_loc", torch.full((N,), _ALPHA_PRIOR_LOC, device=dev))
    alpha_scale = pyro.param(
        "alpha_scale",
        torch.full((N,), init_scale, device=dev),
        constraint=dist.constraints.positive,
    )
    pyro.sample("alpha", dist.Normal(alpha_loc, alpha_scale).to_event(1))


def _emit_likelihood(
    theta: torch.Tensor,
    beta: torch.Tensor,
    alpha: torch.Tensor,
    data: torch.Tensor,
) -> None:
    """Beta likelihood with per-item discrimination exponent.

    `alpha` is broadcast to match the (..., S, N) ratio shape: a
    per-item [..., N] vector is unsqueezed once to a [1, N] tail so each
    item gets its own slope. Lower-clamps the post-power Beta
    concentrations strictly positive; the (_EPS, 1 - _EPS) clipping on
    theta and beta caps the pre-power ratio at (1 - _EPS) / _EPS.
    """
    t = theta.unsqueeze(-1).clamp(_EPS, 1 - _EPS)  # [..., S, 1]
    b = beta.unsqueeze(-2).clamp(_EPS, 1 - _EPS)  # [..., 1, N]
    a = alpha.unsqueeze(-2)  # [..., N] -> [..., 1, N]
    c1 = (t / b).pow(a).clamp(min=_EPS)
    c0 = ((1 - t) / (1 - b)).pow(a).clamp(min=_EPS)
    pyro.sample("obs", dist.Beta(c1, c0).to_event(2), obs=data)


def _logit_normal_guide(S: int, N: int, dev: torch.device) -> None:
    """Mean-field logit-Normal posterior on theta and beta.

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
    beta_loc = pyro.param("beta_loc", torch.randn(N, device=dev) * 0.01)
    beta_scale = pyro.param(
        "beta_scale",
        torch.nn.functional.softplus(torch.ones(N, device=dev)),
        constraint=dist.constraints.positive,
    )
    pyro.sample(
        "beta",
        dist.TransformedDistribution(
            dist.Normal(beta_loc, beta_scale).to_event(1),
            [dist.transforms.SigmoidTransform()],
        ),
    )
