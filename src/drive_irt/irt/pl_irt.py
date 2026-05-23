"""Unified 1PL / 2PL Item Response Theory ranking via Pyro variational inference.

A single model with a per-item discrimination a_n:

    P(correct | s, n) = sigmoid(a_n * (theta_s - b_n)).

``fix_a`` selects the parameterization:

- ``fix_a=True`` holds a_n = 1 for every item (the 1PL / Rasch model).
- ``fix_a=False`` gives each item its own discrimination a_n, sampled in
  log space (the 2PL model).

1PL and 2PL share the same priors, guide, and training loop; they differ
only in whether the discrimination a_n is sampled and surfaced.
"""

from __future__ import annotations

from collections.abc import Callable

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pyro
import pyro.distributions as dist
import torch
from scipy.special import expit

from drive_irt.common.help import set_seed
from drive_irt.irt.abstract_irt import (
    IRTResult,
    SviIrtAlgorithm,
)
from drive_irt.irt.help import (
    guide_mean_field_normal,
    guide_normal_gamma_axis,
    sample_normal_gamma_axis,
)

# Guide params returned from training; the discrimination pair only under 2PL.
_SURFACED_1PL = ("loc_ability", "scale_ability", "loc_diff", "scale_diff")
_SURFACED_2PL = (*_SURFACED_1PL, "loc_disc", "scale_disc")


class PLIrt(SviIrtAlgorithm):
    def __init__(
        self,
        threshold: float,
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
        fix_a: bool,
    ) -> None:
        """Rank subjects using a 1PL or 2PL IRT model.

        Continuous scores are binarized before fitting: pass = score >=
        threshold.

        Args:
            threshold: Binarization cutoff for pass/fail responses.
            epochs: Number of training iterations.
            lr: Initial learning rate for the Adam optimizer.
            lr_decay: Per-epoch learning-rate decay factor.
            log_every: Log training progress every N epochs.
            seed: Random seed for reproducibility.
            device: Torch device string, e.g. "cpu" or "cuda".
            num_particles: Monte Carlo samples per gradient step; more
                reduces noise but runs slower.
            vectorize_particles: Batch the particles instead of looping over
                them. Faster when num_particles > 1.
            clip_norm: Per-step gradient-norm clip applied by the optimizer.
            average_iterate_tail_percentage: If set in (0, 1], average the
                params over that final fraction of epochs to smooth out SVI
                noise. None keeps the single lowest-loss step instead.
            fix_a: If True, hold the per-item discrimination at a_n = 1
                (1PL). If False, learn a per-item discrimination a_n (2PL).
        """
        super().__init__(
            epochs=epochs,
            lr=lr,
            lr_decay=lr_decay,
            log_every=log_every,
            seed=seed,
            device=device,
            num_particles=num_particles,
            vectorize_particles=vectorize_particles,
            clip_norm=clip_norm,
            average_iterate_tail_percentage=average_iterate_tail_percentage,
        )
        self.threshold = threshold
        self.fix_a = fix_a

    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> IRTResult:
        """Fit the IRT model and rank subjects by latent ability.

        Returns subjects in best-first order. Difficulties (and, under 2PL,
        per-item discriminations) are in caller-provided item_ids order.
        Discriminations are reported on the natural a_n scale (not log
        space) via IRTResult.discriminations / discrimination_uncertainty,
        and are None when fix_a is True.
        """
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        assert ((response_matrix >= 0.0) & (response_matrix <= 1.0)).all(), (
            "response_matrix entries must lie in [0, 1] before binarization"
        )

        # Reset Pyro's param store so a previous fit doesn't leak in.
        set_seed(self.seed)
        pyro.clear_param_store()

        dev = torch.device(self.device)
        S, N = response_matrix.shape
        binary = (response_matrix >= self.threshold).astype(np.float32)
        data = torch.tensor(binary, dtype=torch.float32, device=dev)

        model_fn, guide_fn = _build_model(S, N, dev, self.fix_a)

        surfaced = _SURFACED_1PL if self.fix_a else _SURFACED_2PL
        label = "1PL IRT" if self.fix_a else "2PL IRT"
        params = self._fit_svi(model_fn, guide_fn, surfaced, label, data)

        abilities = params["loc_ability"]
        ability_std = params["scale_ability"]
        diff = params["loc_diff"]
        diff_std = params["scale_diff"]

        # Sort subjects descending by latent ability.
        order = np.argsort(-abilities)

        if self.fix_a:
            disc = None
            disc_std = None
            # 1PL logits: a_n == 1, so logits = theta_s - b_n.
            logits = abilities[:, None] - diff[None, :]
        else:
            # Discrimination on the natural scale: a_n = exp(loc_disc), with
            # std propagated as exp(loc_disc) * scale_disc.
            disc = np.exp(params["loc_disc"]).astype(np.float32)
            disc_std = (disc * params["scale_disc"]).astype(np.float32)
            logits = disc[None, :] * (abilities[:, None] - diff[None, :])

        # Negative log-likelihood at the fitted means (1e-12 avoids log(0)).
        prob = expit(logits)
        log_lik = np.where(binary, np.log(prob + 1e-12), np.log(1 - prob + 1e-12))

        return IRTResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order],
            item_ids=list(item_ids),
            difficulties=diff.astype(np.float32),
            score_uncertainty=ability_std[order].astype(np.float32),
            difficulty_uncertainty=diff_std.astype(np.float32),
            discriminations=disc,
            discrimination_uncertainty=disc_std,
            best_loss=-float(log_lik.sum()),
        )


def _build_model(
    S: int, N: int, dev: torch.device, fix_a: bool
) -> tuple[Callable[[torch.Tensor], None], Callable[[torch.Tensor], None]]:
    """PL model/guide with a Normal-Gamma hyperprior on each latent axis.

    Normal(0, 1e6) priors on the population means, Gamma(1, 1) on the
    precisions, and 1/u as the Normal std. Under 2PL the same recipe extends
    to the log-discrimination axis.
    """

    def model(data: torch.Tensor) -> None:
        ability = sample_normal_gamma_axis("theta", S, dev)
        diff = sample_normal_gamma_axis("b", N, dev)
        log_a = sample_normal_gamma_axis("log_a", N, dev) if not fix_a else None
        _emit_likelihood(ability, diff, log_a, data)

    def guide(data: torch.Tensor) -> None:
        guide_normal_gamma_axis("b", dev)
        guide_normal_gamma_axis("theta", dev)
        if not fix_a:
            guide_normal_gamma_axis("log_a", dev)
        _logits_guide(S, N, dev, fix_a=fix_a)

    return model, guide


def _emit_likelihood(
    theta: torch.Tensor,
    diff: torch.Tensor,
    log_a: torch.Tensor | None,
    data: torch.Tensor,
) -> None:
    """Bernoulli likelihood on the [S, N] grid.

    logits[s, n] = a_n * (theta_s - b_n), with a_n = exp(log_a_n) under 2PL
    or a_n = 1 under 1PL.
    """
    delta = theta.unsqueeze(-1) - diff.unsqueeze(-2)
    logits = delta if log_a is None else log_a.exp().unsqueeze(-2) * delta
    pyro.sample("obs", dist.Bernoulli(logits=logits).to_event(2), obs=data)


def _logits_guide(S: int, N: int, dev: torch.device, fix_a: bool) -> None:
    """Mean-field Normal posterior on theta, b, and (under 2PL) log_a.

    Under 2PL, log_a starts at 0 (a_n = 1) with a tight guide so the
    discrimination doesn't blow up before theta and b settle.
    """
    guide_mean_field_normal("theta", "ability", S, dev)
    guide_mean_field_normal("b", "diff", N, dev)
    if not fix_a:
        guide_mean_field_normal("log_a", "disc", N, dev, scale_init=0.1)
