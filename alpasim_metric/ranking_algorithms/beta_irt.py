"""1PL-style IRT with a Beta likelihood for continuous responses in [0, 1].

Same latent structure as the 1PL Rasch model in ``one_pl_irt.py``: each
subject gets a single ability ``theta_s`` and each item gets a single
difficulty ``b_n``. Where 1PL binarizes the response and emits a
Bernoulli at ``sigmoid(theta_s - b_n)``, this model keeps the response
on its native [0, 1] scale and emits a Beta whose mean equals that same
sigmoid. A precision ``phi`` controls how concentrated the Beta is
around its mean and is sampled in log space for stability.

    mu_{s, n} = sigmoid(theta_s - b_n)
    obs_{s, n} ~ Beta(alpha = mu * phi, beta = (1 - mu) * phi)

``phi`` is a per-item vector ``phi_n`` so each route gets its own
dispersion shape (analogous to how Beta3-IRT uses a per-item ``gamma_n``
exponent). This handles data with item-specific dispersion, e.g.
zero-inflated routes.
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
import pandas as pd
import pyro
import pyro.distributions as dist
import torch
from beartype import beartype
from pyro.infer import SVI, Trace_ELBO
from scipy.special import betaln, expit

from alpasim_metric.common.help import set_seed
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)

log = logging.getLogger(__name__)


@jt.jaxtyped(typechecker=beartype)
@dataclass
class BetaIrtResult(RankingResult):
    """RankingResult specialization for Beta-1PL IRT.

    Adds the per-item Beta precision posterior (``phi_n``), which controls
    how concentrated each item's response is around its predicted mean.
    Precision is a Beta-likelihood concept (not a 2PL-style slope), so it
    lives here rather than on the base ``RankingResult``. Persisted as
    ``precision.csv`` keyed by item_id.
    """

    precision: jt.Float[npt.NDArray, " N"] | None = None
    precision_uncertainty: jt.Float[npt.NDArray, " N"] | None = None

    def save(self, directory: Path) -> None:
        super().save(directory)
        if self.precision is None:
            return
        directory = Path(directory)
        cols: dict[str, object] = {
            "item_id": list(self.item_ids),
            "precision": self.precision,
        }
        if self.precision_uncertainty is not None:
            cols["precision_std"] = self.precision_uncertainty
        pd.DataFrame(cols).to_csv(directory / "precision.csv", index=False)

    @classmethod
    def _base_kwargs(cls, directory: Path) -> dict[str, Any]:
        kwargs = super()._base_kwargs(directory)
        directory = Path(directory)
        path = directory / "precision.csv"
        if path.exists():
            df = pd.read_csv(path)
            df = df.set_index(df["item_id"].astype(str)).reindex(kwargs["item_ids"])
            kwargs["precision"] = df["precision"].to_numpy(dtype=np.float32)
            kwargs["precision_uncertainty"] = (
                df["precision_std"].to_numpy(dtype=np.float32)
                if "precision_std" in df.columns
                else None
            )
        return kwargs


_PRIORS = ("vague", "hierarchical")
# Clamp the response to keep the Beta likelihood finite at the (0, 1)
# boundaries; matches beta3_irt's _EPS.
_EPS = 1e-6
# Surfaced guide params eligible for tail averaging. Same names as the
# 1PL guide for the latent axes so external code that reads them does
# not need to change.
_SURFACED = (
    "loc_ability",
    "scale_ability",
    "loc_diff",
    "scale_diff",
    "loc_log_phi",
    "scale_log_phi",
)


class BetaIrt(RankingAlgorithm):
    RESULT_CLS = BetaIrtResult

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
    ) -> None:
        """Rank subjects using a 1PL IRT model with a Beta likelihood.

        Continuous responses in [0, 1] are modelled directly: the mean of
        the Beta is sigmoid(theta - b), exactly the 1PL probability, and
        a per-item precision vector phi_n controls dispersion.

        Args:
            epochs: Number of variational inference iterations.
            lr: Initial learning rate for the Adam optimizer.
            lr_decay: Per-epoch exponential decay factor (gamma in
                pyro.optim.ExponentialLR).
            priors: Prior family for the (theta, b) axes. "vague" uses
                Normal(0, 1) on ability and Normal(0, 1e3) on difficulty.
                "hierarchical" adds a Normal-Gamma hyperprior over the
                population mean and scale of each axis. The log-precision
                always carries a fixed Normal(0, 1) prior so phi is
                centered at 1 with unit-scale spread in log space.
            log_every: Log training progress every N epochs.
            seed: Random seed for reproducibility.
            device: Torch device string, e.g. "cpu" or "cuda".
            num_particles: MC samples per ELBO gradient. Higher reduces
                gradient noise (and seed-to-seed scatter) at linear cost.
            vectorize_particles: Vectorize the num_particles samples into a
                batch dimension instead of a Python loop. Faster when
                num_particles > 1; ignored when num_particles == 1.
            clip_norm: Per-step gradient-norm clip applied by ClippedAdam.
                Guards against the rare exploding-gradient draws the Beta
                likelihood can produce when the mean approaches 0 or 1.
            average_iterate_tail_percentage: If set in (0, 1], take the
                iterate average of the surfaced guide params over the last
                fraction of epochs instead of snapshotting the lowest-ELBO
                step. Tail averaging cancels SVI gradient noise. Typical
                values: 0.1-0.2. None preserves py-irt's best-loss
                snapshot.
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
    ) -> BetaIrtResult:
        """Fit the Beta-1PL model and rank subjects by latent ability.

        Returns subjects in best-first order. Difficulties are in the
        caller's item_ids order. Uncertainty fields hold the variational
        guide's posterior std. The per-item precision posterior rides on
        ``BetaIrtResult.precision``.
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
        # Clip away from {0, 1} so the Beta log-pdf stays finite on
        # exact-pass / exact-fail cells. _EPS matches beta3_irt.
        clipped = np.clip(response_matrix, _EPS, 1.0 - _EPS).astype(np.float32)
        data = torch.tensor(clipped, dtype=torch.float32, device=dev)

        if self.priors == "vague":
            model_fn, guide_fn = _build_vague(S, N, dev)
        else:
            model_fn, guide_fn = _build_hierarchical(S, N, dev)

        (
            abilities,
            ability_std,
            diff,
            diff_std,
            phi_loc,
            phi_scale,
        ) = self._fit_svi(model_fn, guide_fn, data)

        # Sort subjects descending by latent ability.
        order = np.argsort(-abilities)

        # Negative log-likelihood under the fitted means:
        # mu = sigmoid(theta - b), Beta(mu * phi, (1 - mu) * phi). phi
        # is broadcast across rows as a length-N vector.
        mu = expit(abilities[:, None] - diff[None, :])
        phi_broadcast = phi_loc[None, :]
        alpha = mu * phi_broadcast
        beta_param = (1.0 - mu) * phi_broadcast
        log_lik = (
            (alpha - 1.0) * np.log(clipped)
            + (beta_param - 1.0) * np.log(1.0 - clipped)
            - betaln(alpha, beta_param)
        )
        best_loss = -float(log_lik.sum())

        # Surface the per-item precision posterior on RankingResult.precision.
        # phi controls Beta concentration, not slope, so it lives on its own
        # field rather than borrowing the discrimination slot.
        precision = phi_loc.astype(np.float32)
        precision_uncertainty = phi_scale.astype(np.float32)
        log.info(
            f"Beta IRT fitted per-item phi: "
            f"mean loc={float(precision.mean()):.4f}, "
            f"mean scale={float(precision_uncertainty.mean()):.4f}"
        )

        return BetaIrtResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order],
            item_ids=list(item_ids),
            difficulties=diff.astype(np.float32),
            score_uncertainty=ability_std[order].astype(np.float32),
            difficulty_uncertainty=diff_std.astype(np.float32),
            precision=precision,
            precision_uncertainty=precision_uncertainty,
            best_loss=best_loss,
        )

    def _fit_svi(
        self,
        model_fn: Callable[[torch.Tensor], None],
        guide_fn: Callable[[torch.Tensor], None],
        data: torch.Tensor,
    ) -> tuple[
        npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray
    ]:
        """Run Pyro SVI and return surfaced posterior arrays + phi arrays.

        Returns (ability, ability_std, diff, diff_std, phi_loc, phi_scale)
        where phi_loc is on the natural (post-exp) scale and phi_scale is
        the delta-method-propagated std on that scale. Both are length-N
        arrays of per-item phi_n.
        """
        # ClippedAdam: plain Adam plus per-step gradient-norm clipping.
        # lrd handles per-step lr decay (lr_t = lr * lrd**t) internally,
        # replacing the ExponentialLR wrapper.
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
                # Match py-irt: the SVI step with lowest training loss
                # wins. Detach + clone so subsequent steps do not mutate
                # the snapshot in place.
                for name in _SURFACED:
                    best_params[name] = pyro.param(name).detach().cpu().clone()
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                log.info(f"Beta IRT epoch {epoch + 1}/{self.epochs}  loss: {loss:.4f}")

        if tail_start is not None:
            final_params = {name: sum_params[name] / tail_count for name in _SURFACED}
        else:
            final_params = best_params

        # phi lives in log space inside the guide. Push the loc through
        # exp to land on the natural scale; propagate the std via the
        # delta method (std(exp(x)) ~= exp(x) * std(x)).
        loc_log_phi = final_params["loc_log_phi"].numpy()
        scale_log_phi = final_params["scale_log_phi"].numpy()
        phi_loc = np.exp(loc_log_phi)
        phi_scale = phi_loc * scale_log_phi
        return (
            final_params["loc_ability"].numpy(),
            final_params["scale_ability"].numpy(),
            final_params["loc_diff"].numpy(),
            final_params["scale_diff"].numpy(),
            phi_loc,
            phi_scale,
        )


def _build_vague(
    S: int, N: int, dev: torch.device
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Vague-prior 1PL Beta: Normal(0, 1) ability, Normal(0, 1e3) difficulty.

    Mirrors one_pl_irt._build_vague but emits a Beta likelihood whose mean
    is sigmoid(theta - b). The precision is sampled in log space under a
    fixed Normal(0, 1) prior as an iid length-N vector.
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
        log_phi = _sample_log_phi(dev, N)
        _emit_likelihood(ability, diff, log_phi, data)

    def guide(data: torch.Tensor) -> None:
        _logits_guide(S, N, dev, init_diff_scale=1.0e3)

    return model, guide


def _build_hierarchical(
    S: int, N: int, dev: torch.device
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Hierarchical 1PL Beta: Normal-Gamma hyperprior on theta and b.

    Mirrors one_pl_irt._build_hierarchical: Normal(0, 1e6) hyperpriors on
    the population means, Gamma(1, 1) on the precisions, and 1/u as the
    Normal std on theta and b (kept this way for parity with py-irt). The
    log-precision phi keeps a fixed Normal(0, 1) prior (no hyperprior on
    phi itself, matching how Beta3-IRT handles per-item gamma).
    """

    def model(data: torch.Tensor) -> None:
        mu_b = pyro.sample(
            "mu_b",
            dist.Normal(torch.tensor(0.0, device=dev), torch.tensor(1.0e6, device=dev)),
        )
        u_b = pyro.sample(
            "u_b",
            dist.Gamma(torch.tensor(1.0, device=dev), torch.tensor(1.0, device=dev)),
        )
        mu_theta = pyro.sample(
            "mu_theta",
            dist.Normal(torch.tensor(0.0, device=dev), torch.tensor(1.0e6, device=dev)),
        )
        u_theta = pyro.sample(
            "u_theta",
            dist.Gamma(torch.tensor(1.0, device=dev), torch.tensor(1.0, device=dev)),
        )
        # Unsqueeze so the broadcast preserves any leading particle dim
        # vectorize_particles=True introduces; .expand([S]) alone collapses
        # the [K] batch into [S] and errors when K != S.
        mu_theta_b = mu_theta.unsqueeze(-1)
        sigma_theta_b = (1.0 / u_theta).unsqueeze(-1)
        ability = pyro.sample(
            "theta",
            dist.Normal(mu_theta_b, sigma_theta_b)
            .expand(mu_theta.shape + (S,))
            .to_event(1),
        )
        mu_b_b = mu_b.unsqueeze(-1)
        sigma_b_b = (1.0 / u_b).unsqueeze(-1)
        diff = pyro.sample(
            "b",
            dist.Normal(mu_b_b, sigma_b_b).expand(mu_b.shape + (N,)).to_event(1),
        )
        log_phi = _sample_log_phi(dev, N)
        _emit_likelihood(ability, diff, log_phi, data)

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

        pyro.sample("mu_b", dist.Normal(loc_mu_b, scale_mu_b))
        pyro.sample("u_b", dist.Gamma(alpha_b, beta_b))
        pyro.sample("mu_theta", dist.Normal(loc_mu_theta, scale_mu_theta))
        pyro.sample("u_theta", dist.Gamma(alpha_theta, beta_theta))

        _logits_guide(S, N, dev, init_diff_scale=1.0)

    return model, guide


def _sample_log_phi(dev: torch.device, N: int) -> torch.Tensor:
    """Sample a length-N iid log_phi vector under a Normal(0, 1) prior."""
    loc = torch.tensor(0.0, device=dev)
    scale = torch.tensor(1.0, device=dev)
    return pyro.sample(
        "log_phi",
        dist.Normal(loc, scale).expand([N]).to_event(1),
    )


def _emit_likelihood(
    theta: torch.Tensor,
    diff: torch.Tensor,
    log_phi: torch.Tensor,
    data: torch.Tensor,
) -> None:
    """Beta likelihood with mean sigmoid(theta - b) and per-item precision.

    Operates on the dense [S, N] grid via to_event(2). All parameter
    tensors may carry a leading particle batch under
    vectorize_particles=True; the broadcast preserves it. The per-item
    [..., N] phi vector is unsqueezed once to a [1, N] tail so each item
    contributes its own dispersion. Concentrations are lower-clamped to
    keep the Beta non-degenerate even when mu is near 0 or 1 on extreme
    (theta - b) draws.
    """
    mu = torch.sigmoid(theta.unsqueeze(-1) - diff.unsqueeze(-2))
    phi = log_phi.exp().unsqueeze(-2)  # [..., N] -> [..., 1, N]
    alpha = (mu * phi).clamp(min=_EPS)
    beta_param = ((1.0 - mu) * phi).clamp(min=_EPS)
    pyro.sample("obs", dist.Beta(alpha, beta_param).to_event(2), obs=data)


def _logits_guide(S: int, N: int, dev: torch.device, init_diff_scale: float) -> None:
    """Mean-field Normal posterior on theta, b, and log_phi.

    init_diff_scale matches the prior's diff scale: 1e3 under vague priors,
    1.0 under the hierarchical recipe. log_phi starts centered at 0 (phi
    = 1) with a tight unit-scale guide so the precision does not blow up
    before theta and b have settled. The log_phi posterior is a length-N
    vector matching the model's per-item prior.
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
    pyro.sample("theta", dist.Normal(loc_ability, scale_ability).to_event(1))
    pyro.sample("b", dist.Normal(loc_diff, scale_diff).to_event(1))
    loc_log_phi = pyro.param("loc_log_phi", torch.zeros(N, device=dev))
    scale_log_phi = pyro.param(
        "scale_log_phi",
        torch.full((N,), 0.1, device=dev),
        constraint=dist.constraints.positive,
    )
    pyro.sample("log_phi", dist.Normal(loc_log_phi, scale_log_phi).to_event(1))
