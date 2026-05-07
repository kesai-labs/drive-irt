"""Poisson IRT ranking via Pyro variational inference.

Models response_matrix entries as integer counts of bad events
(infractions, failures, etc.) where higher counts mean a worse subject.
The latent rate is

    lambda_{s, n} = exp(b_n - theta_s)

so higher ability ``theta`` shrinks the rate and higher difficulty ``b``
inflates it. Counts then follow ``Poisson(lambda)``. The zero-count case
is a regular Poisson outcome with probability ``exp(-lambda)``, so no
censoring branch is needed.

Equal-route-length assumption: the design (docs/preliminary/09_unbounded_response.md)
formulates the rate as ``mu_{s,n} = L_n * exp(b_n - theta_s)`` with route
length ``L_n`` as a Poisson exposure offset. This implementation drops
``L_n``, which is equivalent to assuming all routes have equal length
(any constant length is absorbed into ``b_n`` without changing rankings).
The ``route_lengths`` argument to ``fit`` is reserved for the variable-
length extension and currently raises if provided.
"""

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
from pyro.infer import SVI, Trace_ELBO

from alpasim_metric.common.help import set_seed
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)

log = logging.getLogger(__name__)

# Surfaced guide params eligible for tail averaging. Same names as 1PL so
# downstream tools that introspect the param store can share code.
_SURFACED = ("loc_ability", "scale_ability", "loc_diff", "scale_diff")

# Clamp the log-rate before exponentiation. Without this, an unlucky SVI
# draw can push exp(b - theta) to inf and NaN the gradient. The bounds are
# generous: rate in [exp(-30), exp(15)] ~= [9e-14, 3.3e6] covers any
# realistic infraction-count regime.
_LOG_RATE_MIN = -30.0
_LOG_RATE_MAX = 15.0


class PoissonIrt(RankingAlgorithm):
    """Rank subjects using a Poisson IRT model on count responses.

    Response matrix entries must be non-negative counts (stored as
    float32). Higher count = worse, so the model orients ability with
    higher theta = better (= lower expected count).

    Args:
        epochs: Number of SVI iterations.
        lr: Initial learning rate for the Adam optimizer.
        lr_decay: Per-epoch exponential decay factor (gamma in
            pyro.optim.ClippedAdam's lrd).
        log_every: Log training progress every N epochs.
        seed: Random seed for reproducibility.
        device: Torch device string, e.g. "cpu" or "cuda".
        num_particles: MC samples per ELBO gradient. Higher reduces
            gradient noise (and seed-to-seed scatter) at linear cost.
        vectorize_particles: Vectorize the num_particles samples into a
            batch dimension instead of a Python loop. Faster when
            num_particles > 1; ignored when num_particles == 1.
        clip_norm: Per-step gradient-norm clip applied by ClippedAdam.
            Guards against the rare exploding-gradient draws that the
            Poisson likelihood can produce when the rate spikes.
        average_iterate_tail_percentage: If set in (0, 1], take the
            iterate average of the surfaced guide params over the last
            fraction of epochs instead of snapshotting the lowest-ELBO
            step. Tail averaging cancels SVI gradient noise. Typical
            values: 0.1-0.2. None preserves the best-loss snapshot.
    """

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
    ) -> None:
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

    @jt.jaxtyped(typechecker=beartype)
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
        route_lengths: jt.Float[npt.NDArray, " N"] | None = None,
    ) -> RankingResult:
        """Fit Poisson IRT and rank subjects by latent ability.

        response_matrix entries must be non-negative integer counts
        (stored as float32; the Poisson likelihood is undefined for
        negative or non-integer values). Returns subjects best-first
        (highest theta = fewest expected infractions). Difficulties are
        in caller-provided item_ids order. Both score_uncertainty and
        difficulty_uncertainty are populated from the Pyro guide.

        route_lengths is reserved for the variable-exposure extension
        (mu = L_n * exp(b_n - theta_s)) and must be None for now: this
        implementation assumes all routes have equal length, so a length
        offset would only rescale b_n without changing the ranking.
        """
        if route_lengths is not None:
            raise NotImplementedError(
                "route_lengths is not yet supported. Poisson IRT currently "
                "assumes equal-length routes; pass route_lengths=None."
            )
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        assert (response_matrix >= 0.0).all(), (
            "response_matrix entries must be non-negative for the Poisson likelihood"
        )
        assert np.all(response_matrix == np.floor(response_matrix)), (
            "response_matrix entries must be integer counts (Poisson likelihood)"
        )

        # Reset Pyro state. Param names are reused across runs, so any
        # stale tensors from a previous fit would otherwise leak in.
        set_seed(self.seed)
        pyro.clear_param_store()

        dev = torch.device(self.device)
        S, N = response_matrix.shape
        data = torch.tensor(response_matrix, dtype=torch.float32, device=dev)

        model_fn, guide_fn = _build_model(S, N, dev)

        abilities, ability_std, diff, diff_std = self._fit_svi(model_fn, guide_fn, data)

        # Highest theta first: under lambda = exp(b - theta), higher theta
        # = smaller expected count = better planner.
        order = np.argsort(-abilities)

        # Negative log-likelihood under the fitted means. Clamp the
        # log-rate so the exponent does not overflow on very-able-or-easy
        # combinations; the same clamp is applied inside the model.
        log_rate = np.clip(
            diff[None, :] - abilities[:, None], _LOG_RATE_MIN, _LOG_RATE_MAX
        )
        rate = np.exp(log_rate)
        # Drop the constant lgamma(y+1) term: it does not depend on the
        # parameters and so does not affect cross-fit comparisons.
        log_lik = response_matrix * log_rate - rate

        return RankingResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order].astype(np.float32),
            item_ids=list(item_ids),
            difficulties=diff.astype(np.float32),
            score_uncertainty=ability_std[order].astype(np.float32),
            difficulty_uncertainty=diff_std.astype(np.float32),
            best_loss=-float(log_lik.sum()),
        )

    def _fit_svi(
        self,
        model_fn: Callable[[torch.Tensor], None],
        guide_fn: Callable[[torch.Tensor], None],
        data: torch.Tensor,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
        """Run Pyro SVI and return (ability, ability_std, diff, diff_std)."""
        # ClippedAdam: Adam plus gradient-norm clipping before each update.
        # lrd handles per-step lr decay (lr_t = lr * lrd**t) internally.
        optim = pyro.optim.ClippedAdam(
            {"lr": self.lr, "lrd": self.lr_decay, "clip_norm": self.clip_norm}
        )
        elbo = Trace_ELBO(
            num_particles=self.num_particles,
            vectorize_particles=self.vectorize_particles,
        )
        svi = SVI(model_fn, guide_fn, optim, loss=elbo)

        # Touch the guide once so every param is registered before we
        # start snapshotting params below.
        guide_fn(data)

        # tail_start = first epoch index whose params join the iterate
        # average. ceil so a tiny fraction still includes >=1 step.
        if self.average_iterate_tail_percentage is not None:
            tail_len = int(np.ceil(self.epochs * self.average_iterate_tail_percentage))
            tail_start: int | None = self.epochs - tail_len
        else:
            tail_start = None

        best_train_loss = float("inf")
        best_params: dict[str, torch.Tensor] = {}
        sum_params: dict[str, torch.Tensor] = {}
        tail_count = 0
        for epoch in range(self.epochs):
            loss = svi.step(data)
            if tail_start is not None:
                if epoch >= tail_start:
                    for name in _SURFACED:
                        p = pyro.param(name).detach().cpu().clone()
                        if name in sum_params:
                            sum_params[name].add_(p)
                        else:
                            sum_params[name] = p
                    tail_count += 1
            elif loss < best_train_loss:
                best_train_loss = loss
                # Detach + clone so subsequent steps do not mutate the
                # snapshot in place.
                for name in _SURFACED:
                    best_params[name] = pyro.param(name).detach().cpu().clone()
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                log.info(
                    f"Poisson IRT epoch {epoch + 1}/{self.epochs}  loss: {loss:.4f}"
                )

        if tail_start is not None:
            final_params = {name: sum_params[name] / tail_count for name in _SURFACED}
        else:
            final_params = best_params

        return (
            final_params["loc_ability"].numpy(),
            final_params["scale_ability"].numpy(),
            final_params["loc_diff"].numpy(),
            final_params["scale_diff"].numpy(),
        )


def _build_model(
    S: int, N: int, dev: torch.device
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Build (model, guide) for Poisson IRT with vague Normal priors.

    Both ability and difficulty get Normal(0, 1) priors. The unit-scale
    prior matches the synthetic Poisson generator and is regularising
    enough to keep the log-rate (b - theta) in a finite range.
    """

    def model(data: torch.Tensor) -> None:
        ability = pyro.sample(
            "theta",
            dist.Normal(torch.zeros(S, device=dev), torch.ones(S, device=dev)).to_event(
                1
            ),
        )
        diff = pyro.sample(
            "b",
            dist.Normal(torch.zeros(N, device=dev), torch.ones(N, device=dev)).to_event(
                1
            ),
        )
        # log lambda_{s, n} = b_n - theta_s. Broadcast and clamp before
        # the exp so an unlucky particle does not poison the gradient.
        log_rate = (diff.unsqueeze(-2) - ability.unsqueeze(-1)).clamp(
            _LOG_RATE_MIN, _LOG_RATE_MAX
        )
        rate = log_rate.exp()
        pyro.sample("obs", dist.Poisson(rate).to_event(2), obs=data)

    def guide(data: torch.Tensor) -> None:
        loc_ability = pyro.param("loc_ability", torch.zeros(S, device=dev))
        scale_ability = pyro.param(
            "scale_ability",
            torch.ones(S, device=dev),
            constraint=dist.constraints.positive,
        )
        loc_diff = pyro.param("loc_diff", torch.zeros(N, device=dev))
        scale_diff = pyro.param(
            "scale_diff",
            torch.ones(N, device=dev),
            constraint=dist.constraints.positive,
        )
        pyro.sample("theta", dist.Normal(loc_ability, scale_ability).to_event(1))
        pyro.sample("b", dist.Normal(loc_diff, scale_diff).to_event(1))

    return model, guide
