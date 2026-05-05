"""Zero-and-one-inflated Beta-1PL IRT for continuous responses with 0/1 spikes.

Same latent ranking structure as ``beta_irt.py`` (per-subject ability
``theta_s``, per-item difficulty ``b_n``, mean ``mu = sigmoid(theta_s -
b_n)``), but the likelihood is a hierarchical Ospina-Ferrari (2010)
ZOIB mixture with separate spikes at 0 and 1:

    P(X = 0)              = pi0_n
    P(X = 1 | X > 0)       = pi1_n
    P(X = x | 0 < x < 1)   = (1 - pi0_n) * (1 - pi1_n) * Beta(x; mu * phi, (1 - mu) * phi)

This decouples three failure modes: "did the planner crash?" (zero
spike), "did it land at the boundary instead of in the middle?" (one
spike), and "given an interior score, how well did it do?" (continuous
Beta). On data with mass at exactly 0 and at exactly 1 (NavSim-style
EPDMS scores: ~15% at 0 and a meaningful one-spike), a plain Beta is
forced to choose between fitting the spikes (pulls phi down, U-shape
everywhere) or fitting the interior (smooth, but mis-fits the spikes);
separating both spikes removes that conflict and removes the downstream
inflation bias on theta and b.

``phi``, ``pi0``, and ``pi1`` may each be a global scalar or a per-item
vector. ``inflation_per_item`` controls both pi0 and pi1 jointly. The
defaults are per-item for both flags, matching the spirit of Beta3-IRT's
per-item gamma.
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
import torch.nn.functional as F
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
# boundaries. The spike branches absorb the boundary mass, so EPS only
# matters for cells in the open (0, 1) interval; the conventional 1e-6
# matches beta_irt / beta3_irt.
_EPS = 1e-6
# Cells with X <= _ZERO_CUTOFF route through the zero spike; cells with
# X >= 1 - _ZERO_CUTOFF route through the one spike. The generous cutoff
# is so post-clip values from upstream (also clamped to _EPS) still land
# on the spike side; raw 0s and 1s are exact and well below / above the
# cutoff respectively.
_ZERO_CUTOFF = 1e-4
_ONE_CUTOFF = 1.0 - _ZERO_CUTOFF
_SURFACED = (
    "loc_ability",
    "scale_ability",
    "loc_diff",
    "scale_diff",
    "loc_log_phi",
    "scale_log_phi",
    "loc_logit_pi0",
    "scale_logit_pi0",
    "loc_logit_pi1",
    "scale_logit_pi1",
)


class Zoib(RankingAlgorithm):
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
        inflation_per_item: bool,
    ) -> None:
        """Rank subjects using a zero-and-one-inflated Beta IRT model.

        Args mirror ``beta_irt.BetaIrt`` plus per-item inflation flags.
        The Beta branch's mean is sigmoid(theta - b); two boundary
        branches carry per-item or global zero / one inflation
        probabilities (``pi0``, ``pi1``) sampled in logit space under
        fixed Normal(0, 1) priors. The mixture follows Ospina-Ferrari:
        pi1 is conditional on not being a zero, so pi0 and pi1 are each
        free in (0, 1) without a joint simplex constraint.

        Args:
            epochs: SVI iterations. Ignored under inference="mcmc".
            lr: Initial Adam learning rate. SVI only.
            lr_decay: ClippedAdam ``lrd`` (per-step lr_t = lr * lrd**t).
            priors: "vague" or "hierarchical" on theta and b. Same recipe
                as 1PL / Beta-1PL: vague uses Normal(0, 1) on ability and
                Normal(0, 1e3) on difficulty; hierarchical adds a
                Normal-Gamma hyperprior over each axis.
            log_every: Log SVI loss every N epochs.
            seed: RNG seed.
            device: Torch device string.
            num_particles: ELBO MC samples per gradient step. SVI only.
            vectorize_particles: Vectorize particles over a batch dim.
                SVI only.
            clip_norm: Per-step gradient-norm clip applied by ClippedAdam.
            average_iterate_tail_percentage: If set, replace the
                lowest-loss snapshot with the iterate average over the
                last fraction of epochs. SVI only.
            inference: "svi" runs Pyro variational inference. "mcmc"
                runs NUTS over the same model and reports posterior
                sample mean / std.
            num_samples: Post-warmup NUTS draws. MCMC only.
            warmup_steps: NUTS warmup iterations. MCMC only.
            phi_per_item: If True, fit a per-item phi_n vector. The
                fitted posterior surfaces on the result as
                ``discriminations`` / ``discrimination_uncertainty``;
                with False, the global scalar lands on
                ``phi_posterior_loc`` / ``phi_posterior_scale``.
            inflation_per_item: If True, fit per-item zero- and one-
                inflation vectors pi0_n, pi1_n; with False, single
                global scalars. The fitted posteriors are exposed on
                the algorithm instance as ``pi0_loc`` / ``pi0_scale``
                and ``pi1_loc`` / ``pi1_scale`` (numpy arrays of length
                N under per-item, 0-d arrays under global).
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
        self.inflation_per_item = inflation_per_item

    @jt.jaxtyped(typechecker=beartype)
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> RankingResult:
        """Fit zero-and-one-inflated Beta-1PL and rank subjects by latent ability.

        Returns subjects best-first. Difficulties are in caller-provided
        item order. Per-item phi (when ``phi_per_item=True``) rides on
        ``RankingResult.discriminations``; pi0 and pi1 are exposed on
        the algo instance via ``pi0_loc`` / ``pi0_scale`` and
        ``pi1_loc`` / ``pi1_scale`` regardless of mode.
        """
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        assert ((response_matrix >= 0.0) & (response_matrix <= 1.0)).all(), (
            "response_matrix entries must lie in [0, 1] for the Beta likelihood"
        )

        set_seed(self.seed)
        pyro.clear_param_store()

        dev = torch.device(self.device)
        S, N = response_matrix.shape
        # Cells at or near 0 route through the zero spike; cells at or
        # near 1 route through the one spike; the rest go through the
        # Beta. The Beta branch also clips to (_EPS, 1-_EPS) so an
        # exact-1 score does not blow up the log pdf if it sneaks past
        # _ONE_CUTOFF (it can't, but guard anyway).
        is_zero_np = (response_matrix <= _ZERO_CUTOFF).astype(np.float32)
        is_one_np = (response_matrix >= _ONE_CUTOFF).astype(np.float32)
        clipped = np.clip(response_matrix, _EPS, 1.0 - _EPS).astype(np.float32)
        data = torch.tensor(clipped, dtype=torch.float32, device=dev)
        is_zero = torch.tensor(is_zero_np, dtype=torch.float32, device=dev)
        is_one = torch.tensor(is_one_np, dtype=torch.float32, device=dev)

        if self.priors == "vague":
            model_fn, guide_fn = _build_vague(
                S, N, dev, self.phi_per_item, self.inflation_per_item
            )
        else:
            model_fn, guide_fn = _build_hierarchical(
                S, N, dev, self.phi_per_item, self.inflation_per_item
            )

        if self.inference == "mcmc":
            (
                abilities,
                ability_std,
                diff,
                diff_std,
                phi_loc,
                phi_scale,
                pi0_loc,
                pi0_scale,
                pi1_loc,
                pi1_scale,
            ) = self._fit_mcmc(model_fn, data, is_zero, is_one)
        else:
            (
                abilities,
                ability_std,
                diff,
                diff_std,
                phi_loc,
                phi_scale,
                pi0_loc,
                pi0_scale,
                pi1_loc,
                pi1_scale,
            ) = self._fit_svi(model_fn, guide_fn, data, is_zero, is_one)

        order = np.argsort(-abilities)

        # Negative log-likelihood under the fitted point estimates,
        # mirroring the ZOIB likelihood used at training time. Cells
        # near 0 contribute log(pi0); cells near 1 contribute
        # log(1 - pi0) + log(pi1); the rest contribute
        # log(1 - pi0) + log(1 - pi1) + Beta log-pdf at the (clipped)
        # value.
        mu = expit(abilities[:, None] - diff[None, :])
        phi_b = phi_loc[None, :] if self.phi_per_item else phi_loc
        pi0_b = pi0_loc[None, :] if self.inflation_per_item else pi0_loc
        pi1_b = pi1_loc[None, :] if self.inflation_per_item else pi1_loc
        alpha = np.maximum(mu * phi_b, _EPS)
        beta_param = np.maximum((1.0 - mu) * phi_b, _EPS)
        pi0_clipped = np.clip(pi0_b, 1e-12, 1.0 - 1e-12)
        pi1_clipped = np.clip(pi1_b, 1e-12, 1.0 - 1e-12)
        log_pi0 = np.log(pi0_clipped)
        log_1m_pi0 = np.log1p(-pi0_clipped)
        log_pi1 = np.log(pi1_clipped)
        log_1m_pi1 = np.log1p(-pi1_clipped)
        beta_log_pdf = (
            (alpha - 1.0) * np.log(clipped)
            + (beta_param - 1.0) * np.log(1.0 - clipped)
            - betaln(alpha, beta_param)
        )
        is_cont_np = 1.0 - is_zero_np - is_one_np
        log_lik = (
            is_zero_np * log_pi0
            + is_one_np * (log_1m_pi0 + log_pi1)
            + is_cont_np * (log_1m_pi0 + log_1m_pi1 + beta_log_pdf)
        )
        self.best_loss = -float(log_lik.sum())

        # Surface the phi posterior. With per-item phi, ride
        # RankingResult.discriminations (matches Beta3 / BetaIrt).
        if self.phi_per_item:
            discriminations = phi_loc.astype(np.float32)
            discrimination_uncertainty = phi_scale.astype(np.float32)
            log.info(
                f"Zoib fitted per-item phi: "
                f"mean loc={float(discriminations.mean()):.4f}, "
                f"mean scale={float(discrimination_uncertainty.mean()):.4f}"
            )
        else:
            self.phi_posterior_loc = float(phi_loc)
            self.phi_posterior_scale = float(phi_scale)
            discriminations = None
            discrimination_uncertainty = None
            log.info(
                f"Zoib fitted phi: "
                f"loc={self.phi_posterior_loc:.4f}, "
                f"scale={self.phi_posterior_scale:.4f}"
            )

        # pi0 / pi1 cannot share the discriminations slot, so always
        # expose them on the algo instance as numpy arrays (length N
        # when per-item, 0-d when global). __main__.py persists them as
        # pi0.csv / pi1.csv.
        self.pi0_loc = pi0_loc.astype(np.float32)
        self.pi0_scale = pi0_scale.astype(np.float32)
        self.pi1_loc = pi1_loc.astype(np.float32)
        self.pi1_scale = pi1_scale.astype(np.float32)
        if self.inflation_per_item:
            log.info(
                f"Zoib fitted per-item pi0: "
                f"mean={float(self.pi0_loc.mean()):.4f}, "
                f"min={float(self.pi0_loc.min()):.4f}, "
                f"max={float(self.pi0_loc.max()):.4f}"
            )
            log.info(
                f"Zoib fitted per-item pi1: "
                f"mean={float(self.pi1_loc.mean()):.4f}, "
                f"min={float(self.pi1_loc.min()):.4f}, "
                f"max={float(self.pi1_loc.max()):.4f}"
            )
        else:
            log.info(
                f"Zoib fitted pi0: "
                f"loc={float(self.pi0_loc):.4f}, "
                f"scale={float(self.pi0_scale):.4f}"
            )
            log.info(
                f"Zoib fitted pi1: "
                f"loc={float(self.pi1_loc):.4f}, "
                f"scale={float(self.pi1_scale):.4f}"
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
        model_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
        guide_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
        data: torch.Tensor,
        is_zero: torch.Tensor,
        is_one: torch.Tensor,
    ) -> tuple[
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
    ]:
        """Run Pyro SVI and return surfaced posterior arrays.

        Returns (ability, ability_std, diff, diff_std, phi_loc, phi_scale,
        pi0_loc, pi0_scale, pi1_loc, pi1_scale). phi / pi0 / pi1 are
        0-d arrays in global mode and length-N arrays in per-item mode.
        """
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
        guide_fn(data, is_zero, is_one)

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
            loss = svi.step(data, is_zero, is_one)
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
                for name in _SURFACED:
                    best_params[name] = pyro.param(name).detach().cpu().clone()
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                log.info(f"Zoib epoch {epoch + 1}/{self.epochs}  loss: {loss:.4f}")

        if tail_start is not None:
            final_params = {name: sum_params[name] / tail_count for name in _SURFACED}
        else:
            final_params = best_params

        loc_log_phi = final_params["loc_log_phi"].numpy()
        scale_log_phi = final_params["scale_log_phi"].numpy()
        phi_loc = np.exp(loc_log_phi)
        phi_scale = phi_loc * scale_log_phi

        loc_logit_pi0 = final_params["loc_logit_pi0"].numpy()
        scale_logit_pi0 = final_params["scale_logit_pi0"].numpy()
        pi0_loc = expit(loc_logit_pi0)
        pi0_scale = pi0_loc * (1.0 - pi0_loc) * scale_logit_pi0

        loc_logit_pi1 = final_params["loc_logit_pi1"].numpy()
        scale_logit_pi1 = final_params["scale_logit_pi1"].numpy()
        pi1_loc = expit(loc_logit_pi1)
        pi1_scale = pi1_loc * (1.0 - pi1_loc) * scale_logit_pi1

        return (
            final_params["loc_ability"].numpy(),
            final_params["scale_ability"].numpy(),
            final_params["loc_diff"].numpy(),
            final_params["scale_diff"].numpy(),
            phi_loc,
            phi_scale,
            pi0_loc,
            pi0_scale,
            pi1_loc,
            pi1_scale,
        )

    def _fit_mcmc(
        self,
        model_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
        data: torch.Tensor,
        is_zero: torch.Tensor,
        is_one: torch.Tensor,
    ) -> tuple[
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
    ]:
        """Run NUTS and return posterior summaries on natural scales."""
        nuts_kernel = NUTS(model_fn, adapt_step_size=True)
        mcmc = MCMC(
            nuts_kernel,
            num_samples=self.num_samples,
            warmup_steps=self.warmup_steps,
        )
        mcmc.run(data, is_zero, is_one)
        _log_mcmc_diagnostics(mcmc)
        samples = mcmc.get_samples()
        theta = samples["theta"]
        b = samples["b"]
        phi_samples = samples["log_phi"].exp()
        pi0_samples = torch.sigmoid(samples["logit_pi0"])
        pi1_samples = torch.sigmoid(samples["logit_pi1"])
        return (
            theta.mean(0).cpu().numpy(),
            theta.std(0).cpu().numpy(),
            b.mean(0).cpu().numpy(),
            b.std(0).cpu().numpy(),
            phi_samples.mean(dim=0).cpu().numpy(),
            phi_samples.std(dim=0).cpu().numpy(),
            pi0_samples.mean(dim=0).cpu().numpy(),
            pi0_samples.std(dim=0).cpu().numpy(),
            pi1_samples.mean(dim=0).cpu().numpy(),
            pi1_samples.std(dim=0).cpu().numpy(),
        )


def _log_mcmc_diagnostics(mcmc: MCMC) -> None:
    """Mirror beta_irt._log_mcmc_diagnostics."""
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
    S: int, N: int, dev: torch.device, phi_per_item: bool, inflation_per_item: bool
) -> tuple[
    Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
    Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
]:
    """Vague-prior ZOIB-1PL: Normal(0, 1) ability, Normal(0, 1e3) difficulty."""

    def model(data: torch.Tensor, is_zero: torch.Tensor, is_one: torch.Tensor) -> None:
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
        logit_pi0 = _sample_logit("logit_pi0", dev, inflation_per_item, N)
        logit_pi1 = _sample_logit("logit_pi1", dev, inflation_per_item, N)
        _emit_likelihood(
            ability,
            diff,
            log_phi,
            logit_pi0,
            logit_pi1,
            data,
            is_zero,
            is_one,
            phi_per_item,
            inflation_per_item,
        )

    def guide(data: torch.Tensor, is_zero: torch.Tensor, is_one: torch.Tensor) -> None:
        _logits_guide(
            S,
            N,
            dev,
            init_diff_scale=1.0e3,
            phi_per_item=phi_per_item,
            inflation_per_item=inflation_per_item,
        )

    return model, guide


def _build_hierarchical(
    S: int, N: int, dev: torch.device, phi_per_item: bool, inflation_per_item: bool
) -> tuple[
    Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
    Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
]:
    """Hierarchical ZOIB-1PL: Normal-Gamma hyperprior on theta and b.

    phi, pi0, pi1 keep their fixed Normal(0, 1) priors (in log / logit
    space respectively) even under hierarchical mode, mirroring how
    Beta3-IRT treats per-item gamma.
    """

    def model(data: torch.Tensor, is_zero: torch.Tensor, is_one: torch.Tensor) -> None:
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
        logit_pi0 = _sample_logit("logit_pi0", dev, inflation_per_item, N)
        logit_pi1 = _sample_logit("logit_pi1", dev, inflation_per_item, N)
        _emit_likelihood(
            ability,
            diff,
            log_phi,
            logit_pi0,
            logit_pi1,
            data,
            is_zero,
            is_one,
            phi_per_item,
            inflation_per_item,
        )

    def guide(data: torch.Tensor, is_zero: torch.Tensor, is_one: torch.Tensor) -> None:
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

        _logits_guide(
            S,
            N,
            dev,
            init_diff_scale=1.0,
            phi_per_item=phi_per_item,
            inflation_per_item=inflation_per_item,
        )

    return model, guide


def _sample_log_phi(dev: torch.device, phi_per_item: bool, N: int) -> torch.Tensor:
    """Sample log_phi under a fixed Normal(0, 1) prior (scalar or [N])."""
    loc = torch.tensor(0.0, device=dev)
    scale = torch.tensor(1.0, device=dev)
    if phi_per_item:
        return pyro.sample("log_phi", dist.Normal(loc, scale).expand([N]).to_event(1))
    return pyro.sample("log_phi", dist.Normal(loc, scale))


def _sample_logit(
    site_name: str, dev: torch.device, per_item: bool, N: int
) -> torch.Tensor:
    """Sample logit_pi0 / logit_pi1 under a fixed Normal(0, 1) prior.

    A Normal(0, 1) prior on logit-pi corresponds to a roughly U-shaped
    prior on pi with mode 0.5 and reasonable mass throughout (0, 1);
    weakly informative enough to keep pi from collapsing to 0 or 1
    early in training.
    """
    loc = torch.tensor(0.0, device=dev)
    scale = torch.tensor(1.0, device=dev)
    if per_item:
        return pyro.sample(site_name, dist.Normal(loc, scale).expand([N]).to_event(1))
    return pyro.sample(site_name, dist.Normal(loc, scale))


def _emit_likelihood(
    theta: torch.Tensor,
    diff: torch.Tensor,
    log_phi: torch.Tensor,
    logit_pi0: torch.Tensor,
    logit_pi1: torch.Tensor,
    data: torch.Tensor,
    is_zero: torch.Tensor,
    is_one: torch.Tensor,
    phi_per_item: bool,
    inflation_per_item: bool,
) -> None:
    """Zero-and-one-inflated Beta likelihood emitted via pyro.factor.

    Per-cell log-lik (Ospina-Ferrari ZOIB):
        z0 * log(pi0)                           (zero-spike branch)
      + z1 * (log(1 - pi0) + log(pi1))           (one-spike branch)
      + (1 - z0 - z1) * (log(1 - pi0) + log(1 - pi1) + log Beta(x; alpha, beta))
                                                 (continuous branch)
    where z0 = 1 iff X_{s,n} <= _ZERO_CUTOFF, z1 = 1 iff X_{s,n} >=
    _ONE_CUTOFF. Beta concentrations are lower-clamped so the log-pdf
    stays finite even on extreme draws. pyro.factor adds the summed
    log-lik to the trace's joint density, which is what SVI / MCMC
    consume; ``data`` is constant across SVI steps so no obs= marker is
    needed.
    """
    mu = torch.sigmoid(theta.unsqueeze(-1) - diff.unsqueeze(-2))
    phi = log_phi.exp()
    if phi_per_item:
        phi = phi.unsqueeze(-2)
    else:
        phi = phi[..., None, None]
    alpha = (mu * phi).clamp(min=_EPS)
    beta_param = ((1.0 - mu) * phi).clamp(min=_EPS)

    if inflation_per_item:
        logit_pi0_b = logit_pi0.unsqueeze(-2)
        logit_pi1_b = logit_pi1.unsqueeze(-2)
    else:
        logit_pi0_b = logit_pi0[..., None, None]
        logit_pi1_b = logit_pi1[..., None, None]
    log_pi0 = F.logsigmoid(logit_pi0_b)
    log_1m_pi0 = F.logsigmoid(-logit_pi0_b)
    log_pi1 = F.logsigmoid(logit_pi1_b)
    log_1m_pi1 = F.logsigmoid(-logit_pi1_b)

    # Beta log-pdf at the (clipped) data; multiplied by is_cont so the
    # value at boundary cells does not contribute to the joint.
    log_beta = dist.Beta(alpha, beta_param).log_prob(data)
    is_cont = 1.0 - is_zero - is_one
    log_lik = (
        is_zero * log_pi0
        + is_one * (log_1m_pi0 + log_pi1)
        + is_cont * (log_1m_pi0 + log_1m_pi1 + log_beta)
    )
    pyro.factor("obs", log_lik.sum(dim=(-2, -1)))


def _logits_guide(
    S: int,
    N: int,
    dev: torch.device,
    init_diff_scale: float,
    phi_per_item: bool,
    inflation_per_item: bool,
) -> None:
    """Mean-field Normal posterior on theta, b, log_phi, logit_pi0, logit_pi1.

    init_diff_scale matches the prior on b: 1e3 under vague, 1.0 under
    hierarchical. log_phi, logit_pi0, logit_pi1 each start centered at 0
    (phi=1, pi0=pi1=0.5) with a tight 0.1 init scale so they do not blow
    up before theta and b have settled.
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
    else:
        loc_log_phi = pyro.param("loc_log_phi", torch.tensor(0.0, device=dev))
        scale_log_phi = pyro.param(
            "scale_log_phi",
            torch.tensor(0.1, device=dev),
            constraint=dist.constraints.positive,
        )
        pyro.sample("log_phi", dist.Normal(loc_log_phi, scale_log_phi))

    _inflation_logit_guide("logit_pi0", N, dev, inflation_per_item)
    _inflation_logit_guide("logit_pi1", N, dev, inflation_per_item)


def _inflation_logit_guide(
    site_name: str, N: int, dev: torch.device, per_item: bool
) -> None:
    """Mean-field Normal guide on a single logit_pi* site."""
    loc_name = f"loc_{site_name}"
    scale_name = f"scale_{site_name}"
    if per_item:
        loc = pyro.param(loc_name, torch.zeros(N, device=dev))
        scale = pyro.param(
            scale_name,
            torch.full((N,), 0.1, device=dev),
            constraint=dist.constraints.positive,
        )
        pyro.sample(site_name, dist.Normal(loc, scale).to_event(1))
    else:
        loc = pyro.param(loc_name, torch.tensor(0.0, device=dev))
        scale = pyro.param(
            scale_name,
            torch.tensor(0.1, device=dev),
            constraint=dist.constraints.positive,
        )
        pyro.sample(site_name, dist.Normal(loc, scale))
