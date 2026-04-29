"""Beta3-IRT ranking using Pyro variational inference."""

from __future__ import annotations

import logging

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
_AB_MAX = 50.0
# Surfaced guide params eligible for tail averaging. _LOCAL is always
# present; _GLOBAL only when discrimination is learned.
_LOCAL_SURFACED = ("theta_loc", "theta_scale", "delta_loc", "delta_scale")
_GLOBAL_SURFACED = ("a_loc", "a_scale")


class Beta3Irt(RankingAlgorithm):
    """Rank subjects using the Beta^3-IRT model.

    Continuous scores in (0, 1) are modelled directly, with no
    binarization step.

    Args:
        a_prior_mean: Prior mean for discrimination parameters.
        a_prior_std: Prior standard deviation for discrimination parameters.
        fixed_a: If True, fix discrimination at a_prior_mean (no learning).
        epochs: Number of SVI iterations.
        local_iter: Local VI updates per global step. Only used when
            fixed_a is False.
        lr: Learning rate for the Adam optimizer.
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
    """

    @beartype
    def __init__(
        self,
        a_prior_mean: float,
        a_prior_std: float,
        fixed_a: bool,
        epochs: int,
        local_iter: int,
        lr: float,
        log_every: int,
        seed: int,
        device: str,
        num_particles: int,
        vectorize_particles: bool,
        clip_norm: float,
        average_iterate_tail_percentage: float | None,
    ) -> None:
        if average_iterate_tail_percentage is not None and not (
            0.0 < average_iterate_tail_percentage <= 1.0
        ):
            raise ValueError(
                "average_iterate_tail_percentage must be in (0, 1] or None, "
                f"got {average_iterate_tail_percentage!r}"
            )
        self.a_prior_mean = a_prior_mean
        self.a_prior_std = a_prior_std
        self.fixed_a = fixed_a
        self.epochs = epochs
        self.local_iter = local_iter
        self.lr = lr
        self.log_every = log_every
        self.seed = seed
        self.device = device
        self.num_particles = num_particles
        self.vectorize_particles = vectorize_particles
        self.clip_norm = clip_norm
        self.average_iterate_tail_percentage = average_iterate_tail_percentage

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

        # Data-informed prior for difficulty: per item, Beta(#fail, #pass)
        # roughly centers delta on the empirical fraction of failures.
        # clamp(min=_EPS) avoids degenerate Beta(0, .) shapes.
        col_sum = response_matrix.sum(axis=0).astype(np.float32)
        delta_a = torch.tensor(S - col_sum, dtype=torch.float32, device=dev).clamp(
            min=_EPS
        )
        delta_b = torch.tensor(col_sum, dtype=torch.float32, device=dev).clamp(min=_EPS)

        def model(data: torch.Tensor) -> None:
            # theta_s in (0, 1): subject ability. Uniform Beta(1, 1) prior
            # since we have no prior belief about subject quality.
            theta = pyro.sample(
                "theta",
                dist.Beta(
                    torch.ones(S, device=dev), torch.ones(S, device=dev)
                ).to_event(1),
            )
            # delta_n in (0, 1): item difficulty, with the data-informed
            # prior built above.
            delta = pyro.sample("delta", dist.Beta(delta_a, delta_b).to_event(1))

            # a_n: discrimination. Either fixed for ablations or learned.
            if self.fixed_a:
                a = torch.full((N,), self.a_prior_mean, device=dev)
            else:
                a = pyro.sample(
                    "a",
                    dist.Normal(
                        torch.full((N,), self.a_prior_mean, device=dev),
                        torch.full((N,), self.a_prior_std, device=dev),
                    ).to_event(1),
                )

            # Broadcast theta over items and delta over subjects so
            # alpha and beta both get full [S, N] shape.
            t = theta.unsqueeze(-1).clamp(_EPS, 1 - _EPS)  # [S, 1]
            d = delta.unsqueeze(-2).clamp(_EPS, 1 - _EPS)  # [1, N]
            # Beta likelihood with the Beta3-IRT parameterization.
            # Clamp the powered ratios to avoid NaN/Inf during training.
            alpha = ((t / d) ** a).clamp(_EPS, _AB_MAX)  # [S, N]
            beta = (((1 - t) / (1 - d)) ** a).clamp(_EPS, _AB_MAX)

            pyro.sample("obs", dist.Beta(alpha, beta).to_event(2), obs=data)

        def guide(data: torch.Tensor) -> None:
            # Variational posterior for theta. We work in unconstrained
            # logit space (Normal) and push through a SigmoidTransform to
            # get back into (0, 1), matching the model's Beta support.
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

            # Same logit-space parameterization for difficulty.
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

            # Discrimination is real-valued, so no transform needed.
            if not self.fixed_a:
                a_loc = pyro.param("a_loc", torch.ones(N, device=dev))
                # Original implementation uses softplus(0.5) (~0.97) as
                # the initial scale. We replicate that here.
                a_scale = pyro.param(
                    "a_scale",
                    torch.nn.functional.softplus(torch.ones(N, device=dev) * 0.5),
                    constraint=dist.constraints.positive,
                )
                pyro.sample("a", dist.Normal(a_loc, a_scale).to_event(1))

        # ClippedAdam: plain Adam (matches the original Beta3-IRT recipe)
        # plus gradient-norm clipping before each update, guarding against
        # the rare exploding-gradient draws that the powered Beta likelihood
        # can produce.
        optim = pyro.optim.ClippedAdam({"lr": self.lr, "clip_norm": self.clip_norm})
        elbo = JitTrace_ELBO(
            num_particles=self.num_particles,
            vectorize_particles=self.vectorize_particles,
        )
        svi = SVI(model, guide, optim, loss=elbo)

        # Parameter groups for hierarchical updates (the Hierarchy_SVI
        # idea from the original paper). _LOCAL_SURFACED holds per-subject
        # and per-item params; _GLOBAL_SURFACED holds the shared
        # discrimination params, updated less often than the locals.
        surfaced = _LOCAL_SURFACED + (() if self.fixed_a else _GLOBAL_SURFACED)

        def _set_requires_grad(names: tuple[str, ...], value: bool) -> None:
            # Access the unconstrained leaf tensor so requires_grad_
            # works even for constrained params (positive scales).
            store = pyro.get_param_store()
            for n in names:
                store._params[n].requires_grad_(value)

        # Touch the guide once so every param is registered before we
        # start flipping requires_grad flags or snapshotting params.
        guide(data)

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
            if not self.fixed_a:
                # Local phase: update ability and difficulty, freeze
                # discrimination. Repeated local_iter times so the
                # local posterior tracks the current global params.
                _set_requires_grad(_GLOBAL_SURFACED, False)
                _set_requires_grad(_LOCAL_SURFACED, True)
                for _ in range(self.local_iter):
                    svi.step(data)

                # Global phase: one step on discrimination only.
                _set_requires_grad(_LOCAL_SURFACED, False)
                _set_requires_grad(_GLOBAL_SURFACED, True)
                loss = svi.step(data)
            else:
                # When discrimination is fixed there is no hierarchy:
                # plain SVI on the local params is enough.
                loss = svi.step(data)

            if loss < best_loss:
                best_loss = loss
                if tail_start is None:
                    # Match py-irt: the SVI step with lowest training loss
                    # wins, not the last. Detach + clone so subsequent steps
                    # do not mutate the snapshot in place.
                    for name in surfaced:
                        best_params[name] = pyro.param(name).detach().cpu().clone()
            if tail_start is not None and epoch >= tail_start:
                for name in surfaced:
                    p = pyro.param(name).detach().cpu().clone()
                    if name in sum_params:
                        sum_params[name].add_(p)
                    else:
                        sum_params[name] = p
                tail_count += 1
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                log.info(f"Beta3-IRT epoch {epoch + 1}/{self.epochs}  loss: {loss:.4f}")

        if not self.fixed_a:
            # Restore grads on every param so downstream introspection
            # (e.g. logging) works without surprises.
            _set_requires_grad((*_LOCAL_SURFACED, *_GLOBAL_SURFACED), True)

        self.min_train_loss = best_loss

        if tail_start is not None:
            final_params = {name: sum_params[name] / tail_count for name in surfaced}

            # When tail averaging is enabled, the returned parameters are not
            # the parameters from the minimum-loss training step. Evaluate the
            # loss at the averaged parameters so self.best_loss matches the
            # returned fit, while still preserving the optimization minimum
            # separately in self.min_train_loss.
            original_params = {
                name: pyro.param(name).detach().clone() for name in surfaced
            }
            with torch.no_grad():
                for name in surfaced:
                    current = pyro.param(name)
                    current.copy_(final_params[name].to(current))
            try:
                self.best_loss = svi.evaluate_loss(data)
            finally:
                with torch.no_grad():
                    for name in surfaced:
                        pyro.param(name).copy_(original_params[name])
        else:
            final_params = best_params
            self.best_loss = best_loss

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
