from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch.distributions as D
import torch.nn.functional as F
from scipy.special import betaln, expit
from torch import nn

from drive_irt.common.help import set_seed
from drive_irt.irt.abstract_irt import PosteriorSummary, VariationalIRT
from drive_irt.irt.guide import MeanFieldNormalGuide, NormalGammaGuide


@dataclass
class BetaIrtPosteriorSummary(PosteriorSummary):
    """Posterior summary for the Molenaar (2022) zero-and-one-inflated Beta-IRT model.

    Extras:
        precision: per-item precision (higher means responses cluster tighter).
        g0_*, g1_*: per-item thresholds controlling how often a response lands
            exactly at 0 or exactly at 1. Stored as signed numbers, not
            probabilities.
    """

    precision: jt.Float[npt.NDArray, " N"] | None = None
    precision_uncertainty: jt.Float[npt.NDArray, " N"] | None = None
    g0_loc: jt.Float[npt.NDArray, " N"] | None = None
    g0_scale: jt.Float[npt.NDArray, " N"] | None = None
    g1_loc: jt.Float[npt.NDArray, " N"] | None = None
    g1_scale: jt.Float[npt.NDArray, " N"] | None = None

    def posterior_predictive(self) -> jt.Float[npt.NDArray, "S N"]:
        """Predicted mean response per subject/item at fitted values, shape [S, N].

        Combines the chance of landing exactly at 0 or 1 with the mean of the
        continuous part in between.
        """
        assert self.discriminations is not None, (
            "BetaIrtPosteriorSummary.posterior_predictive needs discriminations"
        )
        assert self.g0_loc is not None and self.g1_loc is not None, (
            "BetaIrtPosteriorSummary.posterior_predictive needs g0_loc and g1_loc"
        )
        a_theta = self.discriminations[None, :] * self.scores[:, None]  # [S, N]
        eta = a_theta - self.difficulties[None, :]  # [S, N]
        p_zero = expit(self.g0_loc[None, :] - a_theta)
        p_one = expit(a_theta - self.g1_loc[None, :])
        # p_zero + p_one <= 1 by construction (g1 > g0), but clip defensively
        # in case rounding from disk reintroduces a tiny overshoot.
        p_cont = np.clip(1.0 - p_zero - p_one, 0.0, 1.0)
        return (p_one + p_cont * expit(eta)).astype(np.float32)

    def save(self, directory: Path) -> None:
        super().save(directory)
        directory = Path(directory)

        if self.precision is not None:
            cols: dict[str, object] = {
                "item_id": list(self.item_ids),
                "precision": self.precision,
            }
            if self.precision_uncertainty is not None:
                cols["precision_std"] = self.precision_uncertainty
            pd.DataFrame(cols).to_csv(directory / "precision.csv", index=False)

        for name in ("g0", "g1"):
            loc = getattr(self, f"{name}_loc")
            scale = getattr(self, f"{name}_scale")
            if loc is None:
                continue
            pd.DataFrame(
                {
                    "item_id": list(self.item_ids),
                    f"{name}_loc": loc,
                    f"{name}_scale": scale,
                }
            ).to_csv(directory / f"{name}.csv", index=False)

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

        for name in ("g0", "g1"):
            path = directory / f"{name}.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            df = df.set_index(df["item_id"].astype(str)).reindex(kwargs["item_ids"])
            kwargs[f"{name}_loc"] = df[f"{name}_loc"].to_numpy(dtype=np.float32)
            kwargs[f"{name}_scale"] = df[f"{name}_scale"].to_numpy(dtype=np.float32)
        return kwargs


_EPS = 1e-6
_ZERO_CUTOFF = 1e-4
_ONE_CUTOFF = 1.0 - _ZERO_CUTOFF
# Caps log_ratio < 0 so log1mexp stays finite when softplus(g1_raw) underflows.
_LOG_RATIO_CAP = -1e-6
# Bounds the exponent feeding the Beta shape params so alpha/beta stay in
# [_EPS, 1/_EPS]. Without an upper bound, a constant (all-zero/all-one) item
# lets a_theta = exp(log_a) * ability run to +inf, exp overflows to inf, and
# Beta(inf, .).log_prob is NaN. Clamping keeps the loss finite while still
# passing a gradient that pulls the runaway item back.
_LOG_SHAPE_CAP = -math.log(_EPS)


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    # Split at -log 2 picks the accurate branch on each side; clamping keeps
    # autograd from seeing inf/NaN in the unused branch.
    cutoff = -math.log(2.0)
    safe_lo = x.clamp(max=cutoff)
    safe_hi = x.clamp(min=cutoff)
    return torch.where(
        x < cutoff,
        torch.log1p(-torch.exp(safe_lo)),
        torch.log(-torch.expm1(safe_hi)),
    )


def _log1mexp_np(x: np.ndarray) -> np.ndarray:
    cutoff = -math.log(2.0)
    return np.where(
        x < cutoff,
        np.log1p(-np.exp(np.minimum(x, cutoff))),
        np.log(-np.expm1(np.maximum(x, cutoff))),
    )


def _log_sigmoid_np(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -x)


class _BetaGuide(nn.Module):
    def __init__(
        self,
        data: jt.Float[torch.Tensor, "S N"],
        is_zero: jt.Float[torch.Tensor, "S N"],
        is_one: jt.Float[torch.Tensor, "S N"],
        mask: jt.Float[torch.Tensor, "S N"],
        eps: float,
        fix_discrimination: bool,
    ) -> None:
        super().__init__()
        self.data = data
        self.is_zero = is_zero
        self.is_one = is_one
        self.mask = mask
        self.eps = eps
        S, N = data.shape
        dev = data.device
        self.ability = NormalGammaGuide(S, dev)
        self.difficulty = NormalGammaGuide(N, dev)
        self.log_a = (
            None if fix_discrimination else MeanFieldNormalGuide(N, dev, scale_init=0.1)
        )
        self.o = MeanFieldNormalGuide(N, dev, scale_init=0.1)
        self.g0 = MeanFieldNormalGuide(N, dev, scale_init=0.1)
        self.g1_raw = MeanFieldNormalGuide(N, dev, scale_init=0.1)

    def negative_elbo(self, num_particles: int) -> jt.Float[torch.Tensor, ""]:
        abilities, prior_reg_ability = self.ability.sample_with_prior_reg(num_particles)
        difficulties, prior_reg_difficulty = self.difficulty.sample_with_prior_reg(
            num_particles
        )
        o, prior_reg_o = self.o.sample_with_prior_reg(num_particles)
        g0, prior_reg_g0 = self.g0.sample_with_prior_reg(num_particles)
        g1_raw, prior_reg_g1 = self.g1_raw.sample_with_prior_reg(num_particles)

        if self.log_a is None:
            # a_n == 1; broadcasting handles the [P, S, 1] vs [P, 1, N] mix.
            a_theta = abilities.unsqueeze(-1)
            prior_reg_log_a: torch.Tensor | float = 0.0
        else:
            log_a, prior_reg_log_a = self.log_a.sample_with_prior_reg(num_particles)
            a_theta = log_a.exp().unsqueeze(-2) * abilities.unsqueeze(-1)
        eta = a_theta - difficulties.unsqueeze(-2)

        o_b = o.unsqueeze(-2)
        # Clamp the exponent (not just exp's output) so alpha/beta never reach
        # inf on constant items; see _LOG_SHAPE_CAP.
        alpha = ((eta + o_b) / 2.0).clamp(-_LOG_SHAPE_CAP, _LOG_SHAPE_CAP).exp()
        beta_param = ((-eta + o_b) / 2.0).clamp(-_LOG_SHAPE_CAP, _LOG_SHAPE_CAP).exp()

        # softplus keeps g1 > g0 without a truncated prior.
        g1 = g0 + F.softplus(g1_raw)
        z0 = g0.unsqueeze(-2) - a_theta
        z1 = g1.unsqueeze(-2) - a_theta
        log_p_zero = F.logsigmoid(z0)
        log_p_one = F.logsigmoid(-z1)
        log_ratio = (F.logsigmoid(z0) - F.logsigmoid(z1)).clamp(max=_LOG_RATIO_CAP)
        log_p_cont = F.logsigmoid(z1) + _log1mexp(log_ratio)

        log_beta = D.Beta(alpha, beta_param).log_prob(self.data)
        is_cont = 1.0 - self.is_zero - self.is_one
        log_lik_cell = (
            self.is_zero * log_p_zero
            + self.is_one * log_p_one
            + is_cont * (log_p_cont + log_beta)
        )
        log_lik = (log_lik_cell * self.mask).sum(dim=(-2, -1))
        elbo = (
            log_lik
            + prior_reg_ability
            + prior_reg_difficulty
            + prior_reg_log_a
            + prior_reg_o
            + prior_reg_g0
            + prior_reg_g1
        )
        return -elbo.mean()

    def surfaced_params(self) -> dict[str, torch.Tensor]:
        # log_a == None means a_n is held at 1; surface zeros so callers can
        # uniformly compute a = exp(loc_log_a) = 1 with zero posterior spread.
        if self.log_a is None:
            zero = torch.zeros_like(self.difficulty.loc)
            loc_log_a, scale_log_a = zero, zero
        else:
            loc_log_a, scale_log_a = self.log_a.loc, self.log_a.scale
        return {
            "loc_ability": self.ability.loc,
            "scale_ability": self.ability.scale,
            "loc_difficulty": self.difficulty.loc,
            "scale_difficulty": self.difficulty.scale,
            "loc_log_a": loc_log_a,
            "scale_log_a": scale_log_a,
            "loc_o": self.o.loc,
            "scale_o": self.o.scale,
            "loc_g0": self.g0.loc,
            "scale_g0": self.g0.scale,
            "loc_g1_raw": self.g1_raw.loc,
            "scale_g1_raw": self.g1_raw.scale,
        }


class BetaIrt(VariationalIRT):
    """Molenaar (2022) zero-and-one-inflated Beta-IRT.

    Models responses in [0, 1]: a continuous Beta part for values strictly
    inside the range, plus separate chances of landing exactly at 0 or exactly
    at 1. Each item has a precision (how tightly responses cluster) and two
    thresholds that set those zero/one chances.

    fix_discrimination=True holds discrimination at 1 for every item (1PL);
    False learns a per-item discrimination (default, 2PL).
    """

    POSTERIOR_CLS = BetaIrtPosteriorSummary

    def __init__(
        self,
        epochs: int = 500,
        lr: float = 0.1,
        lr_decay: float = 0.975,
        log_every: int = 100,
        seed: int = 42,
        device: str = "cpu",
        num_particles: int = 8,
        clip_norm: float = 10.0,
        average_iterate_tail_percentage: float | None = 0.025,
        fix_discrimination: bool = False,
    ) -> None:
        super().__init__(
            epochs=epochs,
            lr=lr,
            lr_decay=lr_decay,
            log_every=log_every,
            seed=seed,
            device=device,
            num_particles=num_particles,
            clip_norm=clip_norm,
            average_iterate_tail_percentage=average_iterate_tail_percentage,
        )
        self.fix_discrimination = fix_discrimination

    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> BetaIrtPosteriorSummary:
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        observed = ~np.isnan(response_matrix)
        finite_values = response_matrix[observed]
        assert ((finite_values >= 0.0) & (finite_values <= 1.0)).all(), (
            "response_matrix entries must lie in [0, 1] or be NaN (missing) "
            "for the Beta likelihood"
        )
        assert observed.any(axis=1).all(), (
            "every subject (row) must have at least one non-NaN response; "
            "drop empty subjects before fitting"
        )
        assert observed.any(axis=0).all(), (
            "every item (column) must have at least one non-NaN response; "
            "drop empty items before fitting"
        )
        # Per item: b, o, g0, g1_raw, plus log_a unless held at 1.
        S, N = response_matrix.shape
        n_params = S + (4 if self.fix_discrimination else 5) * N
        n_obs = int(observed.sum())
        assert n_obs >= n_params, (
            f"too few observations ({n_obs}) for the model size ({n_params} "
            f"parameters); add data or use a smaller model"
        )

        set_seed(self.seed)

        dev = torch.device(self.device)
        # NaN cells get a finite dummy so Beta.log_prob never sees NaN; the
        # mask zeros them out before the sum. is_zero/is_one stay 0 at NaN
        # since NaN <= x and NaN >= x are both False.
        is_zero_np = (response_matrix <= _ZERO_CUTOFF).astype(np.float32)
        is_one_np = (response_matrix >= _ONE_CUTOFF).astype(np.float32)
        safe = np.where(observed, response_matrix, 0.5)
        clipped = np.clip(safe, _EPS, 1.0 - _EPS).astype(np.float32)
        mask_np = observed.astype(np.float32)
        data = torch.tensor(clipped, dtype=torch.float32, device=dev)
        is_zero = torch.tensor(is_zero_np, dtype=torch.float32, device=dev)
        is_one = torch.tensor(is_one_np, dtype=torch.float32, device=dev)
        mask = torch.tensor(mask_np, dtype=torch.float32, device=dev)

        guide = _BetaGuide(data, is_zero, is_one, mask, _EPS, self.fix_discrimination)
        label = "Beta IRT (1PL)" if self.fix_discrimination else "Beta IRT (2PL)"
        params = self._fit_svi(guide, label)

        abilities = params["loc_ability"]
        ability_std = params["scale_ability"]
        difficulties = params["loc_difficulty"]
        difficulty_std = params["scale_difficulty"]
        a_loc = np.exp(params["loc_log_a"])
        a_scale = a_loc * params["scale_log_a"]
        precision = np.exp(params["loc_o"] / 2.0)
        precision_uncertainty = 0.5 * precision * params["scale_o"]
        g0_loc = params["loc_g0"]
        g0_scale = params["scale_g0"]
        g1_raw_loc = params["loc_g1_raw"]
        g1_raw_scale = params["scale_g1_raw"]
        # Stable softplus(x) = max(x, 0) + log1p(exp(-|x|)).
        softplus_g1 = np.log1p(np.exp(-np.abs(g1_raw_loc))) + np.maximum(
            g1_raw_loc, 0.0
        )
        g1_loc = g0_loc + softplus_g1
        # Mean-field independence + delta method on the softplus link.
        sig_g1_raw = expit(g1_raw_loc)
        g1_scale = np.sqrt(g0_scale**2 + (sig_g1_raw * g1_raw_scale) ** 2)

        order = np.argsort(-abilities)

        eta = a_loc[None, :] * abilities[:, None] - difficulties[None, :]
        a_theta_np = a_loc[None, :] * abilities[:, None]
        o_np = params["loc_o"][None, :]
        alpha = np.exp(np.clip((eta + o_np) / 2.0, -_LOG_SHAPE_CAP, _LOG_SHAPE_CAP))
        beta_param = np.exp(
            np.clip((-eta + o_np) / 2.0, -_LOG_SHAPE_CAP, _LOG_SHAPE_CAP)
        )
        z0 = g0_loc[None, :] - a_theta_np
        z1 = g1_loc[None, :] - a_theta_np
        log_p_zero = _log_sigmoid_np(z0)
        log_p_one = _log_sigmoid_np(-z1)
        log_ratio = np.minimum(
            _log_sigmoid_np(z0) - _log_sigmoid_np(z1), _LOG_RATIO_CAP
        )
        log_p_cont = _log_sigmoid_np(z1) + _log1mexp_np(log_ratio)
        beta_log_pdf = (
            (alpha - 1.0) * np.log(clipped)
            + (beta_param - 1.0) * np.log(1.0 - clipped)
            - betaln(alpha, beta_param)
        )
        is_cont_np = 1.0 - is_zero_np - is_one_np
        log_lik = (
            is_zero_np * log_p_zero
            + is_one_np * log_p_one
            + is_cont_np * (log_p_cont + beta_log_pdf)
        )
        best_loss = -float((log_lik * mask_np).sum())

        return BetaIrtPosteriorSummary(
            subject_ids=[subject_ids[i] for i in order],
            scores=abilities[order],
            item_ids=list(item_ids),
            difficulties=difficulties.astype(np.float32),
            score_uncertainty=ability_std[order].astype(np.float32),
            difficulty_uncertainty=difficulty_std.astype(np.float32),
            discriminations=a_loc.astype(np.float32),
            discrimination_uncertainty=a_scale.astype(np.float32),
            precision=precision.astype(np.float32),
            precision_uncertainty=precision_uncertainty.astype(np.float32),
            g0_loc=g0_loc.astype(np.float32),
            g0_scale=g0_scale.astype(np.float32),
            g1_loc=g1_loc.astype(np.float32),
            g1_scale=g1_scale.astype(np.float32),
            best_loss=best_loss,
        )
