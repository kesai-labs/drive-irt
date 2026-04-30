"""1PL Item Response Theory ranking via Pyro variational inference or NUTS MCMC."""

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
from scipy.special import expit

from alpasim_metric.common.help import set_seed
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)

log = logging.getLogger(__name__)

_PRIORS = ("vague", "hierarchical")
_INFERENCE = ("svi", "mcmc")
# Names of the four guide params we surface as point estimate + posterior std.
# Same names as py-irt's 1PL guide so external code that reads them does not
# need to change.
_SURFACED = ("loc_ability", "scale_ability", "loc_diff", "scale_diff")


class OnePLIrt(RankingAlgorithm):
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
        inference: str,
        num_samples: int,
        warmup_steps: int,
    ) -> None:
        """Rank subjects using a 1PL IRT model (Rasch).

        Continuous scores are binarized before fitting: pass = score >=
        threshold.

        Args:
            threshold: Binarization cutoff for pass/fail responses.
            epochs: Number of variational inference iterations. Ignored
                when inference == "mcmc".
            lr: Initial learning rate for the Adam optimizer. SVI only.
            lr_decay: Per-epoch exponential decay factor (gamma in
                pyro.optim.ExponentialLR). SVI only.
            priors: Prior family. "vague" uses Normal(0, 1) on ability and
                Normal(0, 1e3) on difficulty. "hierarchical" adds a
                Normal-Gamma hyperprior over the population mean and scale
                of each axis.
            log_every: Log training progress every N epochs. SVI only;
                MCMC progress is handled by Pyro's MCMC progress bar.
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
                Loose values (e.g. 10) only kick in on rare exploding-gradient
                draws under the hierarchical Gamma guide; tight values
                (e.g. 1) regularize every step. SVI only.
            average_iterate_tail_percentage: If set in (0, 1], take the
                iterate average of the surfaced guide params over the last
                fraction of epochs instead of snapshotting the lowest-ELBO
                step. Tail averaging cancels SVI gradient noise; the
                lowest-ELBO step is just the luckiest noise draw under
                stochastic ELBO. Typical values: 0.1-0.2. None preserves
                py-irt's best-loss snapshot. SVI only.
            inference: "svi" runs Pyro variational inference (the original
                py-irt path). "mcmc" runs NUTS on the same model and reports
                posterior sample mean as the point estimate and posterior
                sample std as the uncertainty.
            num_samples: Post-warmup NUTS draws. MCMC only.
            warmup_steps: NUTS warmup iterations. MCMC only.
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
        self.inference = inference
        self.num_samples = num_samples
        self.warmup_steps = warmup_steps

    @jt.jaxtyped(typechecker=beartype)
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> RankingResult:
        """Fit a 1PL IRT model and rank subjects by latent ability.

        Returns subjects in best-first order. Difficulties are in the
        caller's item_ids order. Uncertainty fields hold the variational
        guide's posterior std under inference="svi", or the posterior
        sample std across NUTS draws under inference="mcmc".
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

        if self.inference == "mcmc":
            abilities, ability_std, diff, diff_std = self._fit_mcmc(model_fn, data)
        else:
            abilities, ability_std, diff, diff_std = self._fit_svi(
                model_fn, guide_fn, data
            )

        # Sort subjects descending by latent ability.
        order = np.argsort(-abilities)

        # Negative log-likelihood under the fitted means:
        # P(correct) = sigmoid(ability - diff). 1e-12 keeps log(0) finite.
        prob = expit(abilities[:, None] - diff[None, :])
        log_lik = np.where(binary, np.log(prob + 1e-12), np.log(1 - prob + 1e-12))
        self.best_loss = -float(log_lik.sum())

        return RankingResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order],
            item_ids=list(item_ids),
            difficulties=diff.astype(np.float32),
            score_uncertainty=ability_std[order].astype(np.float32),
            difficulty_uncertainty=diff_std.astype(np.float32),
        )

    def _fit_svi(
        self,
        model_fn: Callable[[torch.Tensor], None],
        guide_fn: Callable[[torch.Tensor], None],
        data: torch.Tensor,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
        """Run Pyro SVI and return (ability, ability_std, diff, diff_std)."""
        # ClippedAdam: plain Adam (matches py-irt) plus gradient-norm clipping
        # before each update. Without clipping, the hierarchical Gamma guide
        # occasionally NaN-ed under wide hyperpriors when an unlucky ELBO
        # sample produced a huge score on alpha_*/beta_*. lrd handles the
        # per-step lr decay (lr_t = lr * lrd**t) internally, replacing the
        # ExponentialLR wrapper, so no scheduler.step() is needed below.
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
                # wins, not the last. Detach + clone so subsequent steps
                # do not mutate the snapshot in place.
                for name in _SURFACED:
                    best_params[name] = pyro.param(name).detach().cpu().clone()
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                log.info(f"1PL IRT epoch {epoch + 1}/{self.epochs}  loss: {loss:.4f}")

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

    def _fit_mcmc(
        self,
        model_fn: Callable[[torch.Tensor], None],
        data: torch.Tensor,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
        """Run NUTS and return (ability, ability_std, diff, diff_std).

        Mirrors py_irt.models.one_param_logistic.OneParamLog.fit_MCMC: NUTS
        with adapt_step_size=True over the same model_fn used by SVI.
        Posterior sample mean of theta/b becomes the point estimate;
        posterior sample std becomes the uncertainty.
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
        return (
            theta.mean(0).cpu().numpy(),
            theta.std(0).cpu().numpy(),
            b.mean(0).cpu().numpy(),
            b.std(0).cpu().numpy(),
        )


def _log_mcmc_diagnostics(mcmc: MCMC) -> None:
    """Log per-site n_eff and r_hat plus total divergences and acceptance.

    With num_chains=1, r_hat is Pyro's split-r-hat (chain split in halves),
    so it is still informative for within-chain mixing. Aggregates n_eff
    across coordinates so the line stays scannable; expand per-coordinate
    via mcmc.summary() if a parameter looks suspect.
    """
    diag = mcmc.diagnostics()

    div = diag.get("divergences", {})
    n_div = sum(len(v) for v in div.values()) if isinstance(div, dict) else 0
    acc = diag.get("acceptance rate", {})
    acc_vals = list(acc.values()) if isinstance(acc, dict) else []
    acc_avg = sum(acc_vals) / len(acc_vals) if acc_vals else float("nan")
    log.info(f"NUTS diagnostics: divergences={n_div}, acceptance={acc_avg:.3f}")

    for site, stats in diag.items():
        # Skip kernel-level entries ("divergences", "acceptance rate") that
        # share the top-level dict with per-site n_eff/r_hat.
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
    S: int, N: int, dev: torch.device
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Vague-prior 1PL: Normal(0, 1) ability, Normal(0, 1e3) difficulty.

    Mirrors py_irt.models.one_param_logistic.OneParamLog.{model,guide}_vague,
    but operates on the dense [S, N] response grid via to_event(2) instead
    of py-irt's long-format index tensors. Likelihood is identical.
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
        # ability[s] - diff[n] across the full grid via broadcasting.
        logits = ability.unsqueeze(-1) - diff.unsqueeze(-2)
        pyro.sample("obs", dist.Bernoulli(logits=logits).to_event(2), obs=data)

    def guide(data: torch.Tensor) -> None:
        loc_ability = pyro.param("loc_ability", torch.zeros(S, device=dev))
        scale_ability = pyro.param(
            "scale_ability",
            torch.ones(S, device=dev),
            constraint=dist.constraints.positive,
        )
        loc_diff = pyro.param("loc_diff", torch.zeros(N, device=dev))
        # Initial diff scale = 1e3 matches py-irt; relevant under the
        # equally-vague Normal(0, 1e3) prior on b.
        scale_diff = pyro.param(
            "scale_diff",
            torch.full((N,), 1.0e3, device=dev),
            constraint=dist.constraints.positive,
        )
        pyro.sample("theta", dist.Normal(loc_ability, scale_ability).to_event(1))
        pyro.sample("b", dist.Normal(loc_diff, scale_diff).to_event(1))

    return model, guide


def _build_hierarchical(
    S: int, N: int, dev: torch.device
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """Hierarchical 1PL: Normal-Gamma hyperprior on each latent axis.

    Mirrors py-irt's parameterization: Normal(0, 1e6) hyperpriors on the
    population means, Gamma(1, 1) on the precisions, and 1/u used as the
    Normal std on theta and b (not 1/sqrt(u) as a precision parameterization
    would imply). Kept this way for behavioral parity with py-irt.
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
        # Unsqueeze so the broadcast preserves any leading particle dim that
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
        logits = ability.unsqueeze(-1) - diff.unsqueeze(-2)
        pyro.sample("obs", dist.Bernoulli(logits=logits).to_event(2), obs=data)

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

        pyro.sample("mu_b", dist.Normal(loc_mu_b, scale_mu_b))
        pyro.sample("u_b", dist.Gamma(alpha_b, beta_b))
        pyro.sample("mu_theta", dist.Normal(loc_mu_theta, scale_mu_theta))
        pyro.sample("u_theta", dist.Gamma(alpha_theta, beta_theta))
        pyro.sample("theta", dist.Normal(loc_ability, scale_ability).to_event(1))
        pyro.sample("b", dist.Normal(loc_diff, scale_diff).to_event(1))

    return model, guide
