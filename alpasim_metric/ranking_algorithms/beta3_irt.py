"""Beta3-IRT ranking using Pyro variational inference.

Implements the Beta^3-IRT model from Chen et al. (AISTATS 2019):
"Beta^3-IRT: A New Item Response Model and its Applications"
https://arxiv.org/abs/1903.04016

Mirrors the original TensorFlow/Edward implementation at
https://github.com/yc14600/beta3_IRT, ported to Pyro.  Uses hierarchical
SVI (``Hierarchy_SVI`` equivalent): local variables (ability, difficulty)
are updated ``local_iter`` times per global variable (discrimination) update.

Unlike standard IRT which requires binary responses, Beta3-IRT models
continuous responses in (0, 1) directly via a Beta likelihood:

    x_{s,n} ~ Beta(alpha_{s,n}, beta_{s,n})

where:
    alpha = (theta_s / delta_n) ^ a_n
    beta  = ((1 - theta_s) / (1 - delta_n)) ^ a_n

- theta_s: ability of submission s, in (0, 1)
- delta_n: difficulty of scene n, in (0, 1)
- a_n:     discrimination of scene n, real-valued
"""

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
    """Rank submissions using the Beta^3-IRT model.

    Continuous scores in (0, 1) are modelled directly — no binarization.

    Args:
        a_prior_mean: Prior mean for discrimination parameters.
        a_prior_std: Prior standard deviation for discrimination parameters.
        fixed_a: If True, fix discrimination to ``a_prior_mean`` (no learning).
        epochs: Number of SVI iterations.
        local_iter: Local VI updates per global step (only when ``fixed_a=False``).
        lr: Learning rate for Adam optimizer.
        log_every: Log training progress every N epochs.
        seed: Random seed for reproducibility.
        device: Torch device string ("cpu" or "cuda").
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
        submission_ids: list[str],
        scene_tokens: list[str],
    ) -> RankingResult:
        """Fit Beta3-IRT and rank by latent ability.

        Args:
            response_matrix: Per-submission per-scene float scores in [0, 1].
            submission_ids: Submission directory names.
            scene_tokens: Scene token strings.

        Returns:
            Ranking ordered by ability (best first). item_params contains
            "difficulty" and "discrimination" in scene_tokens order.
        """
        set_seed(self.seed)
        pyro.clear_param_store()
        dev = torch.device(self.device)

        S, N = response_matrix.shape
        data = torch.tensor(
            np.clip(response_matrix, _EPS, 1.0 - _EPS),
            dtype=torch.float32,
            device=dev,
        )

        # Data-informed prior for difficulty: Beta(sum(1-x), sum(x)) per scene
        col_sum = response_matrix.sum(axis=0).astype(np.float32)
        delta_a = torch.tensor(S - col_sum, dtype=torch.float32, device=dev).clamp(
            min=_EPS
        )
        delta_b = torch.tensor(col_sum, dtype=torch.float32, device=dev).clamp(min=_EPS)

        def model(data: torch.Tensor) -> None:
            theta = pyro.sample(
                "theta",
                dist.Beta(
                    torch.ones(S, device=dev), torch.ones(S, device=dev)
                ).to_event(1),
            )
            delta = pyro.sample("delta", dist.Beta(delta_a, delta_b).to_event(1))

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

            t = theta.unsqueeze(-1).clamp(_EPS, 1 - _EPS)  # [S, 1]
            d = delta.unsqueeze(-2).clamp(_EPS, 1 - _EPS)  # [1, N]
            alpha = ((t / d) ** a).clamp(_EPS, _AB_MAX)  # [S, N]
            beta = (((1 - t) / (1 - d)) ** a).clamp(_EPS, _AB_MAX)

            pyro.sample("obs", dist.Beta(alpha, beta).to_event(2), obs=data)

        def guide(data: torch.Tensor) -> None:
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

            if not self.fixed_a:
                a_loc = pyro.param("a_loc", torch.ones(N, device=dev))
                # Original uses softplus(0.5) ≈ 0.97 as initial scale
                a_scale = pyro.param(
                    "a_scale",
                    torch.nn.functional.softplus(torch.ones(N, device=dev) * 0.5),
                    constraint=dist.constraints.positive,
                )
                pyro.sample("a", dist.Normal(a_loc, a_scale).to_event(1))

        svi = SVI(model, guide, Adam({"lr": self.lr}), loss=JitTrace_ELBO())

        # Parameter groups for hierarchical updates (mirrors Hierarchy_SVI)
        _LOCAL = ("theta_loc", "theta_scale", "delta_loc", "delta_scale")
        _GLOBAL = ("a_loc", "a_scale")

        def _set_requires_grad(names: tuple[str, ...], value: bool) -> None:
            store = pyro.get_param_store()
            for n in names:
                # Access the unconstrained leaf tensor so requires_grad_ works
                # even for constrained params (e.g. positive scale parameters).
                store._params[n].requires_grad_(value)

        if not self.fixed_a:
            # Run guide once to register all params before the loop
            guide(data)

        best_loss = float("inf")
        for epoch in range(self.epochs):
            if not self.fixed_a:
                # Local updates: optimize ability + difficulty, freeze discrimination
                _set_requires_grad(_GLOBAL, False)
                _set_requires_grad(_LOCAL, True)
                for _ in range(self.local_iter):
                    svi.step(data)

                # Global update: optimize discrimination, freeze ability + difficulty
                _set_requires_grad(_LOCAL, False)
                _set_requires_grad(_GLOBAL, True)
                loss = svi.step(data)
            else:
                loss = svi.step(data)

            if loss < best_loss:
                best_loss = loss
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                log.info(f"Beta3-IRT epoch {epoch + 1}/{self.epochs}  loss: {loss:.4f}")

        if not self.fixed_a:
            _set_requires_grad((*_LOCAL, *_GLOBAL), True)

        self.best_loss = best_loss

        # Extract point estimates from guide parameters
        abilities = torch.sigmoid(pyro.param("theta_loc")).detach().cpu().numpy()
        difficulty = torch.sigmoid(pyro.param("delta_loc")).detach().cpu().numpy()
        if self.fixed_a:
            discrimination = np.full(N, self.a_prior_mean, dtype=np.float32)
        else:
            discrimination = pyro.param("a_loc").detach().cpu().numpy()

        # Posterior std. theta/delta live in logit space (pre-sigmoid Normal);
        # propagate to the displayed (0,1)-space via delta method:
        # std(sigmoid(x)) ≈ sigmoid(x) * (1 - sigmoid(x)) * std(x).
        theta_scale = pyro.param("theta_scale").detach().cpu().numpy()
        delta_scale = pyro.param("delta_scale").detach().cpu().numpy()
        ability_std = (abilities * (1.0 - abilities) * theta_scale).astype(np.float32)
        difficulty_std = (difficulty * (1.0 - difficulty) * delta_scale).astype(
            np.float32
        )
        item_param_uncertainty = {"difficulty": difficulty_std}
        if not self.fixed_a:
            item_param_uncertainty["discrimination"] = (
                pyro.param("a_scale").detach().cpu().numpy().astype(np.float32)
            )

        order = np.argsort(-abilities)

        return RankingResult(
            submission_ids=[submission_ids[i] for i in order],
            scores=abilities[order],
            item_params={"difficulty": difficulty, "discrimination": discrimination},
            score_uncertainty=ability_std[order],
            item_param_uncertainty=item_param_uncertainty,
        )
