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
from pyro.optim import Adam

from alpasim_metric.common.help import set_seed
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)

log = logging.getLogger(__name__)

_EPS = 1e-6
_AB_MAX = 50.0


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
    ) -> None:
        self.a_prior_mean = a_prior_mean
        self.a_prior_std = a_prior_std
        self.fixed_a = fixed_a
        self.epochs = epochs
        self.local_iter = local_iter
        self.lr = lr
        self.log_every = log_every
        self.seed = seed
        self.device = device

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

        svi = SVI(model, guide, Adam({"lr": self.lr}), loss=JitTrace_ELBO())

        # Parameter groups for hierarchical updates (the Hierarchy_SVI
        # idea from the original paper). _LOCAL holds per-subject and
        # per-item params; _GLOBAL holds the shared discrimination
        # params, updated less often than the locals.
        _LOCAL = ("theta_loc", "theta_scale", "delta_loc", "delta_scale")
        _GLOBAL = ("a_loc", "a_scale")

        def _set_requires_grad(names: tuple[str, ...], value: bool) -> None:
            # Access the unconstrained leaf tensor so requires_grad_
            # works even for constrained params (positive scales).
            store = pyro.get_param_store()
            for n in names:
                store._params[n].requires_grad_(value)

        if not self.fixed_a:
            # Touching guide() once registers every param in the store
            # before we start flipping their requires_grad flags below.
            guide(data)

        best_loss = float("inf")
        for epoch in range(self.epochs):
            if not self.fixed_a:
                # Local phase: update ability and difficulty, freeze
                # discrimination. Repeated local_iter times so the
                # local posterior tracks the current global params.
                _set_requires_grad(_GLOBAL, False)
                _set_requires_grad(_LOCAL, True)
                for _ in range(self.local_iter):
                    svi.step(data)

                # Global phase: one step on discrimination only.
                _set_requires_grad(_LOCAL, False)
                _set_requires_grad(_GLOBAL, True)
                loss = svi.step(data)
            else:
                # When discrimination is fixed there is no hierarchy:
                # plain SVI on the local params is enough.
                loss = svi.step(data)

            if loss < best_loss:
                best_loss = loss
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                log.info(f"Beta3-IRT epoch {epoch + 1}/{self.epochs}  loss: {loss:.4f}")

        if not self.fixed_a:
            # Restore grads on every param so downstream introspection
            # (e.g. logging) works without surprises.
            _set_requires_grad((*_LOCAL, *_GLOBAL), True)

        self.best_loss = best_loss

        # Point estimates: push the posterior means through sigmoid to
        # land back in the (0, 1) space the model uses.
        abilities = torch.sigmoid(pyro.param("theta_loc")).detach().cpu().numpy()
        difficulty = torch.sigmoid(pyro.param("delta_loc")).detach().cpu().numpy()

        # Posterior std. theta and delta live in logit space (pre-sigmoid
        # Normal). Propagate to the (0, 1) display space via the delta
        # method: std(sigmoid(x)) ~= sigmoid(x) * (1 - sigmoid(x)) * std(x).
        theta_scale = pyro.param("theta_scale").detach().cpu().numpy()
        delta_scale = pyro.param("delta_scale").detach().cpu().numpy()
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
