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

``phi`` may be a single global scalar shared across all cells (the
parsimonious 1PL flavour) or a per-item vector ``phi_n`` so each route
gets its own dispersion shape (analogous to how Beta3-IRT uses a
per-item ``gamma_n`` exponent). Per-item phi is the better fit on data
with item-specific dispersion, e.g. zero-inflated routes.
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
from pyro.infer.mcmc import MCMC, NUTS
from scipy.special import betaln, expit

from alpasim_metric.common.help import set_seed
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)

log = logging.getLogger(__name__)

_PRIORS = ("vague", "hierarchical")
_INFERENCE = ("svi", "mcmc")
# Clamp the response to keep the Beta likelihood finite at the (0, 1)
# boundaries; matches beta3_irt's _EPS.
_EPS = 1e-6
# Surfaced guide params eligible for tail averaging. Same names as the
# 1PL guide for the latent axes so external code that reads them does
# not need to change; phi rides along as a scalar.
_SURFACED = (
    "loc_ability",
    "scale_ability",
    "loc_diff",
    "scale_diff",
    "loc_log_phi",
    "scale_log_phi",
)


class BetaIrt(RankingAlgorithm):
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
        inference: str,
        num_samples: int,
        warmup_steps: int,
        phi_per_item: bool,
    ) -> None:
        """Rank subjects using a 1PL IRT model with a Beta likelihood.

        Continuous responses in [0, 1] are modelled directly: the mean of
        the Beta is sigmoid(theta - b), exactly the 1PL probability, and
        a precision phi (global scalar or per-item vector) controls
        dispersion.

        Args:
            epochs: Number of variational inference iterations. Ignored
                when inference == "mcmc".
            lr: Initial learning rate for the Adam optimizer. SVI only.
            lr_decay: Per-epoch exponential decay factor (gamma in
                pyro.optim.ExponentialLR). SVI only.
            priors: Prior family for the (theta, b) axes. "vague" uses
                Normal(0, 1) on ability and Normal(0, 1e3) on difficulty.
                "hierarchical" adds a Normal-Gamma hyperprior over the
                population mean and scale of each axis. The log-precision
                always carries a fixed Normal(0, 1) prior so phi is
                centered at 1 with unit-scale spread in log space.
            log_every: Log training progress every N epochs. SVI only.
            seed: Random seed for reproducibility.
            device: Torch device string, e.g. "cpu" or "cuda".
            num_particles: MC samples per ELBO gradient. Higher reduces
                gradient noise (and seed-to-seed scatter) at linear cost.
                SVI only.
            vectorize_particles: Vectorize the num_particles samples into a
                batch dimension instead of a Python loop. Faster when
                num_particles > 1; ignored when num_particles == 1.
                SVI only.
            clip_norm: Per-step gradient-norm clip applied by ClippedAdam.
                Guards against the rare exploding-gradient draws the Beta
                likelihood can produce when the mean approaches 0 or 1.
                SVI only.
            average_iterate_tail_percentage: If set in (0, 1], take the
                iterate average of the surfaced guide params over the last
                fraction of epochs instead of snapshotting the lowest-ELBO
                step. Tail averaging cancels SVI gradient noise. Typical
                values: 0.1-0.2. None preserves py-irt's best-loss
                snapshot. SVI only.
            inference: "svi" runs Pyro variational inference. "mcmc" runs
                NUTS on the same model and reports posterior sample mean
                as the point estimate and posterior sample std as the
                uncertainty.
            num_samples: Post-warmup NUTS draws. MCMC only.
            warmup_steps: NUTS warmup iterations. MCMC only.
            phi_per_item: If True, fit a per-item phi_n vector so each
                route gets its own dispersion shape. The fitted posterior
                surfaces on the result as ``discriminations`` /
                ``discrimination_uncertainty`` (matching Beta3-IRT's
                convention for per-item shape parameters). If False, fit
                a single global phi scalar shared across items; the
                posterior is exposed via ``phi_posterior_loc`` /
                ``phi_posterior_scale`` on the algorithm instance.
        """
        if priors not in _PRIORS:
            raise ValueError(f"priors must be one of {_PRIORS}, got {priors!r}")
        if inference not in _INFERENCE:
            raise ValueError(
                f"inference must be one of {_INFERENCE}, got {inference!r}"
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
        self.inference = inference
        self.num_samples = num_samples
        self.warmup_steps = warmup_steps
        self.phi_per_item = phi_per_item

    @jt.jaxtyped(typechecker=beartype)
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> RankingResult:
        """Fit the Beta-1PL model and rank subjects by latent ability.

        Returns subjects in best-first order. Difficulties are in the
        caller's item_ids order. Uncertainty fields hold the variational
        guide's posterior std under inference="svi", or the posterior
        sample std across NUTS draws under inference="mcmc". The fitted
        global precision is exposed on the algorithm instance as
        ``phi_posterior_loc`` / ``phi_posterior_scale``.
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
            model_fn, guide_fn = _build_vague(S, N, dev, self.phi_per_item)
        else:
            model_fn, guide_fn = _build_hierarchical(S, N, dev, self.phi_per_item)

        if self.inference == "mcmc":
            (
                abilities,
                ability_std,
                diff,
                diff_std,
                phi_loc,
                phi_scale,
            ) = self._fit_mcmc(model_fn, data)
        else:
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
        # is broadcast across rows whether it is a scalar (global) or a
        # length-N vector (per-item).
        mu = expit(abilities[:, None] - diff[None, :])
        phi_broadcast = phi_loc[None, :] if self.phi_per_item else phi_loc
        alpha = mu * phi_broadcast
        beta_param = (1.0 - mu) * phi_broadcast
        log_lik = (
            (alpha - 1.0) * np.log(clipped)
            + (beta_param - 1.0) * np.log(1.0 - clipped)
            - betaln(alpha, beta_param)
        )
        self.best_loss = -float(log_lik.sum())

        # Surface the precision posterior. With per-item phi, ride the
        # discriminations field on RankingResult (matches Beta3-IRT's
        # convention for per-item shape parameters); with global phi,
        # expose the scalar on the algo instance so __main__ can persist
        # it as phi.txt.
        if self.phi_per_item:
            discriminations = phi_loc.astype(np.float32)
            discrimination_uncertainty = phi_scale.astype(np.float32)
            log.info(
                f"Beta IRT fitted per-item phi: "
                f"mean loc={float(discriminations.mean()):.4f}, "
                f"mean scale={float(discrimination_uncertainty.mean()):.4f}"
            )
        else:
            self.phi_posterior_loc = float(phi_loc)
            self.phi_posterior_scale = float(phi_scale)
            discriminations = None
            discrimination_uncertainty = None
            log.info(
                f"Beta IRT fitted phi: loc={self.phi_posterior_loc:.4f}, "
                f"scale={self.phi_posterior_scale:.4f}"
            )

        return RankingResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order],
            item_ids=list(item_ids),
            difficulties=diff.astype(np.float32),
            score_uncertainty=ability_std[order].astype(np.float32),
            difficulty_uncertainty=diff_std.astype(np.float32),
            discriminations=discriminations,
            discrimination_uncertainty=discrimination_uncertainty,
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
        the delta-method-propagated std on that scale. phi_loc / phi_scale
        are 0-d arrays under global phi and length-N arrays under
        ``phi_per_item=True``.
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
        # delta method (std(exp(x)) ~= exp(x) * std(x)). Both branches
        # return numpy arrays so downstream code does not need to fork
        # on phi shape: a scalar comes back as a 0-d array.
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

    def _fit_mcmc(
        self,
        model_fn: Callable[[torch.Tensor], None],
        data: torch.Tensor,
    ) -> tuple[
        npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray
    ]:
        """Run NUTS and return posterior summaries on the natural scales.

        Mirrors OnePLIrt._fit_mcmc: NUTS with adapt_step_size=True over the
        same model_fn used by SVI. Posterior sample mean of theta/b becomes
        the point estimate; posterior sample std becomes the uncertainty.
        log_phi is summarized in log space; the natural-scale phi is
        reported as the mean of exp(samples) with std taken across the
        same samples. phi summaries come back as 0-d arrays under global
        phi and length-N arrays under per-item phi.
        """
        nuts_kernel = NUTS(model_fn, adapt_step_size=True)
        mcmc = MCMC(
            nuts_kernel,
            num_samples=self.num_samples,
            warmup_steps=self.warmup_steps,
        )
        mcmc.run(data)
        _log_mcmc_diagnostics(mcmc)
        samples = mcmc.get_samples()
        theta = samples["theta"]
        b = samples["b"]
        log_phi = samples["log_phi"]
        phi_samples = log_phi.exp()
        # Reduce the leading sample dim only; under per-item phi the
        # remaining dim is the [N] item axis.
        phi_loc = phi_samples.mean(dim=0).cpu().numpy()
        phi_scale = phi_samples.std(dim=0).cpu().numpy()
        return (
            theta.mean(0).cpu().numpy(),
            theta.std(0).cpu().numpy(),
            b.mean(0).cpu().numpy(),
            b.std(0).cpu().numpy(),
            phi_loc,
            phi_scale,
        )


def _log_mcmc_diagnostics(mcmc: MCMC) -> None:
    """Log per-site n_eff and r_hat plus total divergences and acceptance.

    Mirrors one_pl_irt._log_mcmc_diagnostics.
    """
    diag = mcmc.diagnostics()

    div = diag.get("divergences", {})
    n_div = sum(len(v) for v in div.values()) if isinstance(div, dict) else 0
    acc = diag.get("acceptance rate", {})
    acc_vals = list(acc.values()) if isinstance(acc, dict) else []
    acc_avg = sum(acc_vals) / len(acc_vals) if acc_vals else float("nan")
    log.info(f"NUTS diagnostics: divergences={n_div}, acceptance={acc_avg:.3f}")

    for site, stats in diag.items():
        if not isinstance(stats, dict) or "n_eff" not in stats:
            continue
        n_eff = stats["n_eff"]
        r_hat = stats["r_hat"]
        log.info(
            f"  {site}: n_eff min={float(n_eff.min()):.0f} "
            f"mean={float(n_eff.mean()):.0f}, "
            f"r_hat max={float(r_hat.max()):.3f}"
        )


def _build_vague(
    S: int, N: int, dev: torch.device, phi_per_item: bool
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Vague-prior 1PL Beta: Normal(0, 1) ability, Normal(0, 1e3) difficulty.

    Mirrors one_pl_irt._build_vague but emits a Beta likelihood whose mean
    is sigmoid(theta - b). The precision is sampled in log space under a
    fixed Normal(0, 1) prior, either as a single global scalar
    (``phi_per_item=False``) or as an iid length-N vector
    (``phi_per_item=True``).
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
        log_phi = _sample_log_phi(dev, phi_per_item, N)
        _emit_likelihood(ability, diff, log_phi, data, phi_per_item)

    def guide(data: torch.Tensor) -> None:
        _logits_guide(S, N, dev, init_diff_scale=1.0e3, phi_per_item=phi_per_item)

    return model, guide


def _build_hierarchical(
    S: int, N: int, dev: torch.device, phi_per_item: bool
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Hierarchical 1PL Beta: Normal-Gamma hyperprior on theta and b.

    Mirrors one_pl_irt._build_hierarchical: Normal(0, 1e6) hyperpriors on
    the population means, Gamma(1, 1) on the precisions, and 1/u as the
    Normal std on theta and b (kept this way for parity with py-irt). The
    log-precision phi keeps a fixed Normal(0, 1) prior (no hyperprior on
    phi itself even when per-item, matching how Beta3-IRT handles
    per-item gamma).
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
        log_phi = _sample_log_phi(dev, phi_per_item, N)
        _emit_likelihood(ability, diff, log_phi, data, phi_per_item)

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

        _logits_guide(S, N, dev, init_diff_scale=1.0, phi_per_item=phi_per_item)

    return model, guide


def _sample_log_phi(dev: torch.device, phi_per_item: bool, N: int) -> torch.Tensor:
    """Sample log_phi under a fixed Normal(0, 1) prior.

    Returns a scalar when ``phi_per_item`` is False, or a length-N iid
    Normal vector (one phi_n per item) otherwise.
    """
    loc = torch.tensor(0.0, device=dev)
    scale = torch.tensor(1.0, device=dev)
    if phi_per_item:
        return pyro.sample(
            "log_phi",
            dist.Normal(loc, scale).expand([N]).to_event(1),
        )
    return pyro.sample("log_phi", dist.Normal(loc, scale))


def _emit_likelihood(
    theta: torch.Tensor,
    diff: torch.Tensor,
    log_phi: torch.Tensor,
    data: torch.Tensor,
    phi_per_item: bool,
) -> None:
    """Beta likelihood with mean sigmoid(theta - b) and precision phi.

    Operates on the dense [S, N] grid via to_event(2). All parameter
    tensors may carry a leading particle batch under
    vectorize_particles=True; the broadcast preserves it. ``phi`` is
    broadcast to match the (..., S, N) cell grid: a scalar gets two
    trailing 1s appended, and a per-item [..., N] vector is unsqueezed
    once to a [1, N] tail so each item contributes its own dispersion.
    Concentrations are lower-clamped to keep the Beta non-degenerate
    even when mu is near 0 or 1 on extreme (theta - b) draws.
    """
    mu = torch.sigmoid(theta.unsqueeze(-1) - diff.unsqueeze(-2))
    phi = log_phi.exp()
    if phi_per_item:
        phi = phi.unsqueeze(-2)  # [..., N] -> [..., 1, N]
    else:
        phi = phi[..., None, None]
    alpha = (mu * phi).clamp(min=_EPS)
    beta_param = ((1.0 - mu) * phi).clamp(min=_EPS)
    pyro.sample("obs", dist.Beta(alpha, beta_param).to_event(2), obs=data)


def _logits_guide(
    S: int, N: int, dev: torch.device, init_diff_scale: float, phi_per_item: bool
) -> None:
    """Mean-field Normal posterior on theta, b, and log_phi.

    init_diff_scale matches the prior's diff scale: 1e3 under vague priors,
    1.0 under the hierarchical recipe. log_phi starts centered at 0 (phi
    = 1) with a tight unit-scale guide so the precision does not blow up
    before theta and b have settled. With ``phi_per_item=True`` the
    log_phi posterior is a length-N vector with the same per-item shape
    as the model's prior; with False it is a scalar.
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
    if phi_per_item:
        loc_log_phi = pyro.param("loc_log_phi", torch.zeros(N, device=dev))
        scale_log_phi = pyro.param(
            "scale_log_phi",
            torch.full((N,), 0.1, device=dev),
            constraint=dist.constraints.positive,
        )
        pyro.sample("log_phi", dist.Normal(loc_log_phi, scale_log_phi).to_event(1))
        return
    loc_log_phi = pyro.param("loc_log_phi", torch.tensor(0.0, device=dev))
    scale_log_phi = pyro.param(
        "scale_log_phi",
        torch.tensor(0.1, device=dev),
        constraint=dist.constraints.positive,
    )
    pyro.sample("log_phi", dist.Normal(loc_log_phi, scale_log_phi))
