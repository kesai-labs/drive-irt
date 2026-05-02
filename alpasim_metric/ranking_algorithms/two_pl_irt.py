"""2PL Item Response Theory ranking via Pyro variational inference.

Extends the 1PL (Rasch) model with a per-item discrimination ``a_n``,
giving the standard 2PL likelihood

    P(correct | s, n) = sigmoid(a_n * (theta_s - b_n)).

``a_n`` must be positive, so it is sampled in log space: the model
samples ``log_a_n`` from a Normal and exponentiates inside the
likelihood. The guide therefore puts a mean-field Normal on
``log_a_n``; the implied posterior on ``a_n`` is LogNormal.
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
from scipy.special import expit

from alpasim_metric.common.help import set_seed
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)

log = logging.getLogger(__name__)

_PRIORS = ("vague", "hierarchical")
# Surfaced guide params eligible for tail averaging. Includes the
# per-item discrimination posterior so it benefits from the same
# noise-cancelling tail average as theta and b.
_SURFACED = (
    "loc_ability",
    "scale_ability",
    "loc_diff",
    "scale_diff",
    "loc_disc",
    "scale_disc",
)


class TwoPLIrt(RankingAlgorithm):
    @beartype
    def __init__(
        self,
        threshold: float,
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
    ) -> None:
        """Rank subjects using a 2PL IRT model.

        Continuous scores are binarized before fitting: pass = score >=
        threshold. Each item gets its own discrimination ``a_n``, sampled
        in log space so the implied posterior on ``a_n`` is LogNormal.

        Args:
            threshold: Binarization cutoff for pass/fail responses.
            epochs: Number of variational inference iterations.
            lr: Initial learning rate for the Adam optimizer.
            lr_decay: Per-epoch exponential decay factor (gamma in
                pyro.optim.ClippedAdam's lrd).
            priors: Prior family. "vague" uses Normal(0, 1) on ability,
                Normal(0, 1e3) on difficulty, and Normal(0, 1) on the
                log-discrimination. "hierarchical" adds a Normal-Gamma
                hyperprior over the population mean and inverse-scale of
                each axis.
            log_every: Log training progress every N epochs.
            seed: Random seed for reproducibility.
            device: Torch device string, e.g. "cpu" or "cuda".
            num_particles: MC samples per ELBO gradient. Higher reduces
                gradient noise (and seed-to-seed scatter) at linear cost.
            vectorize_particles: Vectorize the num_particles samples into
                a batch dimension instead of a Python loop.
            clip_norm: Per-step gradient-norm clip applied by ClippedAdam.
                Guards against the rare exploding-gradient draws that an
                unlucky discrimination sample can produce when
                ``a_n * (theta - b)`` spikes.
            average_iterate_tail_percentage: If set in (0, 1], take the
                iterate average of the surfaced guide params over the
                last fraction of epochs instead of snapshotting the
                lowest-ELBO step. Tail averaging cancels SVI gradient
                noise. Typical values: 0.1-0.2. None preserves the
                best-loss snapshot.
        """
        if priors not in _PRIORS:
            raise ValueError(f"priors must be one of {_PRIORS}, got {priors!r}")
        if average_iterate_tail_percentage is not None and not (
            0.0 < average_iterate_tail_percentage <= 1.0
        ):
            raise ValueError(
                "average_iterate_tail_percentage must be in (0, 1] or None, "
                f"got {average_iterate_tail_percentage!r}"
            )
        self.threshold = threshold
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

    @jt.jaxtyped(typechecker=beartype)
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> RankingResult:
        """Fit a 2PL IRT model and rank subjects by latent ability.

        Returns subjects in best-first order. Difficulties and
        per-item discriminations are in caller-provided item_ids order.
        Discriminations are reported on the natural ``a_n`` scale (not
        log space) via ``RankingResult.discriminations`` /
        ``discrimination_uncertainty``.
        """
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        assert ((response_matrix >= 0.0) & (response_matrix <= 1.0)).all(), (
            "response_matrix entries must lie in [0, 1] before binarization"
        )

        # Reset Pyro state. Param names are reused across runs, so any
        # stale tensors from a previous fit would otherwise leak in.
        set_seed(self.seed)
        pyro.clear_param_store()

        dev = torch.device(self.device)
        S, N = response_matrix.shape
        binary = (response_matrix >= self.threshold).astype(np.float32)
        data = torch.tensor(binary, dtype=torch.float32, device=dev)

        if self.priors == "vague":
            model_fn, guide_fn = _build_vague(S, N, dev)
        else:
            model_fn, guide_fn = _build_hierarchical(S, N, dev)

        (
            abilities,
            ability_std,
            diff,
            diff_std,
            disc_loc,
            disc_scale,
        ) = self._fit_svi(model_fn, guide_fn, data)

        # Sort subjects descending by latent ability.
        order = np.argsort(-abilities)

        # Discrimination posterior on the natural a_n scale. The guide
        # is Normal on log_a, so a_n is LogNormal: median = exp(loc_disc),
        # and the delta-method std ~ exp(loc_disc) * scale_disc is the
        # leading-order propagation of the log-space std.
        disc = np.exp(disc_loc).astype(np.float32)
        disc_std = (disc * disc_scale).astype(np.float32)

        # Negative log-likelihood under fitted means. logits = a * (theta - b);
        # 1e-12 keeps log(0) finite.
        logits = disc[None, :] * (abilities[:, None] - diff[None, :])
        prob = expit(logits)
        log_lik = np.where(binary, np.log(prob + 1e-12), np.log(1 - prob + 1e-12))
        self.best_loss = -float(log_lik.sum())

        return RankingResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order],
            item_ids=list(item_ids),
            difficulties=diff.astype(np.float32),
            score_uncertainty=ability_std[order].astype(np.float32),
            difficulty_uncertainty=diff_std.astype(np.float32),
            discriminations=disc,
            discrimination_uncertainty=disc_std,
        )

    def _fit_svi(
        self,
        model_fn: Callable[[torch.Tensor], None],
        guide_fn: Callable[[torch.Tensor], None],
        data: torch.Tensor,
    ) -> tuple[
        npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray
    ]:
        """Run Pyro SVI and return the six surfaced posterior arrays.

        Returns (ability, ability_std, diff, diff_std, disc_loc,
        disc_scale), where the disc fields are still in log space.
        """
        # ClippedAdam: Adam plus gradient-norm clipping before each
        # update. lrd handles per-step lr decay (lr_t = lr * lrd**t)
        # internally, replacing an ExponentialLR wrapper.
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
                log.info(f"2PL IRT epoch {epoch + 1}/{self.epochs}  loss: {loss:.4f}")

        if tail_start is not None:
            final_params = {name: sum_params[name] / tail_count for name in _SURFACED}
        else:
            final_params = best_params

        return (
            final_params["loc_ability"].numpy(),
            final_params["scale_ability"].numpy(),
            final_params["loc_diff"].numpy(),
            final_params["scale_diff"].numpy(),
            final_params["loc_disc"].numpy(),
            final_params["scale_disc"].numpy(),
        )


def _build_vague(
    S: int, N: int, dev: torch.device
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Vague-prior 2PL.

    Normal(0, 1) on ability, Normal(0, 1e3) on difficulty (matching the
    1PL vague prior), and Normal(0, 1) on log-discrimination so a_n is
    centered at exp(0) = 1 with a unit-scale spread in log space.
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
            dist.Normal(
                torch.zeros(N, device=dev),
                torch.full((N,), 1.0e3, device=dev),
            ).to_event(1),
        )
        log_a = pyro.sample(
            "log_a",
            dist.Normal(torch.zeros(N, device=dev), torch.ones(N, device=dev)).to_event(
                1
            ),
        )
        _emit_likelihood(ability, diff, log_a, data)

    def guide(data: torch.Tensor) -> None:
        _logits_guide(S, N, dev, init_diff_scale=1.0e3)

    return model, guide


def _build_hierarchical(
    S: int, N: int, dev: torch.device
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Hierarchical 2PL: Normal-Gamma hyperprior on each latent axis.

    Mirrors the 1PL hierarchical recipe (Normal(0, 1e6) on each
    population mean and Gamma(1, 1) on the inverse-scale, with sigma
    taken as 1/u for parity with py-irt) and extends it to the
    log-discrimination axis.
    """

    def model(data: torch.Tensor) -> None:
        zero = torch.tensor(0.0, device=dev)
        big = torch.tensor(1.0e6, device=dev)
        one = torch.tensor(1.0, device=dev)

        mu_b = pyro.sample("mu_b", dist.Normal(zero, big))
        u_b = pyro.sample("u_b", dist.Gamma(one, one))
        mu_theta = pyro.sample("mu_theta", dist.Normal(zero, big))
        u_theta = pyro.sample("u_theta", dist.Gamma(one, one))
        mu_log_a = pyro.sample("mu_log_a", dist.Normal(zero, big))
        u_log_a = pyro.sample("u_log_a", dist.Gamma(one, one))

        # Unsqueeze so the broadcast preserves any leading particle dim
        # that vectorize_particles=True introduces; .expand([S]) alone
        # collapses the [K] batch into [S] and errors when K != S.
        mu_t = mu_theta.unsqueeze(-1)
        sigma_t = (1.0 / u_theta).unsqueeze(-1)
        ability = pyro.sample(
            "theta",
            dist.Normal(mu_t, sigma_t).expand(mu_theta.shape + (S,)).to_event(1),
        )
        mu_b_b = mu_b.unsqueeze(-1)
        sigma_b_b = (1.0 / u_b).unsqueeze(-1)
        diff = pyro.sample(
            "b",
            dist.Normal(mu_b_b, sigma_b_b).expand(mu_b.shape + (N,)).to_event(1),
        )
        mu_a = mu_log_a.unsqueeze(-1)
        sigma_a = (1.0 / u_log_a).unsqueeze(-1)
        log_a = pyro.sample(
            "log_a",
            dist.Normal(mu_a, sigma_a).expand(mu_log_a.shape + (N,)).to_event(1),
        )
        _emit_likelihood(ability, diff, log_a, data)

    def guide(data: torch.Tensor) -> None:
        loc_mu_b = pyro.param("loc_mu_b", torch.tensor(0.0, device=dev))
        scale_mu_b = pyro.param(
            "scale_mu_b",
            torch.tensor(1.0e2, device=dev),
            constraint=dist.constraints.positive,
        )
        loc_mu_theta = pyro.param("loc_mu_theta", torch.tensor(0.0, device=dev))
        scale_mu_theta = pyro.param(
            "scale_mu_theta",
            torch.tensor(1.0e2, device=dev),
            constraint=dist.constraints.positive,
        )
        loc_mu_log_a = pyro.param("loc_mu_log_a", torch.tensor(0.0, device=dev))
        scale_mu_log_a = pyro.param(
            "scale_mu_log_a",
            torch.tensor(1.0e2, device=dev),
            constraint=dist.constraints.positive,
        )
        alpha_b = pyro.param(
            "alpha_b",
            torch.tensor(1.0, device=dev),
            constraint=dist.constraints.positive,
        )
        beta_b = pyro.param(
            "beta_b",
            torch.tensor(1.0, device=dev),
            constraint=dist.constraints.positive,
        )
        alpha_theta = pyro.param(
            "alpha_theta",
            torch.tensor(1.0, device=dev),
            constraint=dist.constraints.positive,
        )
        beta_theta = pyro.param(
            "beta_theta",
            torch.tensor(1.0, device=dev),
            constraint=dist.constraints.positive,
        )
        alpha_log_a = pyro.param(
            "alpha_log_a",
            torch.tensor(1.0, device=dev),
            constraint=dist.constraints.positive,
        )
        beta_log_a = pyro.param(
            "beta_log_a",
            torch.tensor(1.0, device=dev),
            constraint=dist.constraints.positive,
        )

        pyro.sample("mu_b", dist.Normal(loc_mu_b, scale_mu_b))
        pyro.sample("u_b", dist.Gamma(alpha_b, beta_b))
        pyro.sample("mu_theta", dist.Normal(loc_mu_theta, scale_mu_theta))
        pyro.sample("u_theta", dist.Gamma(alpha_theta, beta_theta))
        pyro.sample("mu_log_a", dist.Normal(loc_mu_log_a, scale_mu_log_a))
        pyro.sample("u_log_a", dist.Gamma(alpha_log_a, beta_log_a))

        _logits_guide(S, N, dev, init_diff_scale=1.0)

    return model, guide


def _emit_likelihood(
    theta: torch.Tensor,
    diff: torch.Tensor,
    log_a: torch.Tensor,
    data: torch.Tensor,
) -> None:
    """2PL Bernoulli likelihood: logits[s, n] = a_n * (theta_s - b_n).

    Operates on the dense [S, N] grid via to_event(2). All three
    parameter tensors may carry a leading particle batch under
    vectorize_particles=True; the broadcast preserves it.
    """
    a = log_a.exp()
    logits = a.unsqueeze(-2) * (theta.unsqueeze(-1) - diff.unsqueeze(-2))
    pyro.sample("obs", dist.Bernoulli(logits=logits).to_event(2), obs=data)


def _logits_guide(S: int, N: int, dev: torch.device, init_diff_scale: float) -> None:
    """Mean-field Normal posterior on theta, b, and log_a.

    init_diff_scale matches the prior's diff scale: 1e3 under vague
    priors, 1.0 under the hierarchical recipe. log_a starts centered at
    0 (a_n = 1) with a tight unit-scale guide so the discrimination does
    not blow up before theta and b have settled.
    """
    loc_ability = pyro.param("loc_ability", torch.zeros(S, device=dev))
    scale_ability = pyro.param(
        "scale_ability",
        torch.ones(S, device=dev),
        constraint=dist.constraints.positive,
    )
    loc_diff = pyro.param("loc_diff", torch.zeros(N, device=dev))
    scale_diff = pyro.param(
        "scale_diff",
        torch.full((N,), init_diff_scale, device=dev),
        constraint=dist.constraints.positive,
    )
    loc_disc = pyro.param("loc_disc", torch.zeros(N, device=dev))
    scale_disc = pyro.param(
        "scale_disc",
        torch.full((N,), 0.1, device=dev),
        constraint=dist.constraints.positive,
    )
    pyro.sample("theta", dist.Normal(loc_ability, scale_ability).to_event(1))
    pyro.sample("b", dist.Normal(loc_diff, scale_diff).to_event(1))
    pyro.sample("log_a", dist.Normal(loc_disc, scale_disc).to_event(1))
