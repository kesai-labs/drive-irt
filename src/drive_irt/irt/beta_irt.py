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
import torch.nn.functional as F
from scipy.special import betaln, expit

from drive_irt.common.help import set_seed
from drive_irt.irt.abstract_irt import (
    IRTResult,
    SviIrtAlgorithm,
)
from drive_irt.irt.help import (
    guide_mean_field_normal,
    guide_normal_gamma_axis,
    sample_iid_normal,
    sample_normal_gamma_axis,
)

log = logging.getLogger(__name__)


@dataclass
class BetaIrtResult(IRTResult):
    """Result for the zero-and-one-inflated Beta-1PL model.

    Carries per-item precision (phi) plus the zero / one inflation
    probabilities pi0 / pi1, each a length-N array (one entry per item).
    precision is persisted as precision.csv; pi0 / pi1 as pi0.csv /
    pi1.csv, all keyed by item_id.
    """

    precision: jt.Float[npt.NDArray, " N"] | None = None
    precision_uncertainty: jt.Float[npt.NDArray, " N"] | None = None
    pi0_loc: jt.Float[npt.NDArray, " N"] | None = None
    pi0_scale: jt.Float[npt.NDArray, " N"] | None = None
    pi1_loc: jt.Float[npt.NDArray, " N"] | None = None
    pi1_scale: jt.Float[npt.NDArray, " N"] | None = None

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

        for name in ("pi0", "pi1"):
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

        for name in ("pi0", "pi1"):
            path = directory / f"{name}.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            df = df.set_index(df["item_id"].astype(str)).reindex(kwargs["item_ids"])
            kwargs[f"{name}_loc"] = df[f"{name}_loc"].to_numpy(dtype=np.float32)
            kwargs[f"{name}_scale"] = df[f"{name}_scale"].to_numpy(dtype=np.float32)
        return kwargs


# Clamp responses away from 0/1 so the Beta density stays finite.
_EPS = 1e-6
# Cells with X <= _ZERO_CUTOFF count as zeros; X >= _ONE_CUTOFF as ones.
_ZERO_CUTOFF = 1e-4
_ONE_CUTOFF = 1.0 - _ZERO_CUTOFF
# Guide params returned from training: the latent axes plus the two
# inflation logits.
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


class BetaIrt(SviIrtAlgorithm):
    """Rank subjects using a zero-and-one-inflated Beta 1PL IRT model.

    Continuous responses in [0, 1] are modelled directly: the mean of
    the Beta is sigmoid(theta - b), exactly the 1PL probability, and a
    per-item precision vector phi_n controls dispersion. Per-item zero /
    one inflation spikes (pi0 / pi1) sit on top to absorb exact-0 and
    exact-1 responses.

    Construction takes the shared SVI hyperparameters; see
    SviIrtAlgorithm.__init__ for their meaning.
    """

    RESULT_CLS = BetaIrtResult

    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> BetaIrtResult:
        """Fit the zero-and-one-inflated Beta-1PL model and rank by ability.

        Returns subjects best-first. Difficulties are in caller-provided
        item order. Per-item phi rides on BetaIrtResult.precision; pi0 and
        pi1 land on pi0_loc / pi0_scale / pi1_loc / pi1_scale.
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
        # Flag exact-0 / exact-1 cells; clip the rest into (_EPS, 1-_EPS)
        # for the Beta.
        is_zero_np = (response_matrix <= _ZERO_CUTOFF).astype(np.float32)
        is_one_np = (response_matrix >= _ONE_CUTOFF).astype(np.float32)
        clipped = np.clip(response_matrix, _EPS, 1.0 - _EPS).astype(np.float32)
        data = torch.tensor(clipped, dtype=torch.float32, device=dev)
        is_zero = torch.tensor(is_zero_np, dtype=torch.float32, device=dev)
        is_one = torch.tensor(is_one_np, dtype=torch.float32, device=dev)

        model_fn, guide_fn = _build_zero_one_inflated(S, N, dev)

        params = self._fit_svi(
            model_fn, guide_fn, _SURFACED, "Beta IRT", data, is_zero, is_one
        )
        abilities = params["loc_ability"]
        ability_std = params["scale_ability"]
        diff = params["loc_diff"]
        diff_std = params["scale_diff"]
        # phi: from log space to natural scale (std scaled by exp).
        phi_loc = np.exp(params["loc_log_phi"])
        phi_scale = phi_loc * params["scale_log_phi"]
        # pi0 / pi1: from logit space to probability via sigmoid (std scaled
        # accordingly).
        pi0_loc = expit(params["loc_logit_pi0"])
        pi0_scale = pi0_loc * (1.0 - pi0_loc) * params["scale_logit_pi0"]
        pi1_loc = expit(params["loc_logit_pi1"])
        pi1_scale = pi1_loc * (1.0 - pi1_loc) * params["scale_logit_pi1"]

        order = np.argsort(-abilities)

        # Negative log-likelihood at the fitted means, matching the training
        # likelihood: zeros use pi0, ones use (1-pi0)*pi1, the rest the Beta.
        mu = expit(abilities[:, None] - diff[None, :])
        phi_b = phi_loc[None, :]
        alpha = np.maximum(mu * phi_b, _EPS)
        beta_param = np.maximum((1.0 - mu) * phi_b, _EPS)
        pi0_clipped = np.clip(pi0_loc[None, :], 1e-12, 1.0 - 1e-12)
        pi1_clipped = np.clip(pi1_loc[None, :], 1e-12, 1.0 - 1e-12)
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
        best_loss = -float(log_lik.sum())

        # Surface the per-item phi posterior on IRTResult.precision.
        precision = phi_loc.astype(np.float32)
        precision_uncertainty = phi_scale.astype(np.float32)

        # pi0 / pi1 are surfaced as length-N arrays on the typed result.
        pi0_loc_out = pi0_loc.astype(np.float32)
        pi0_scale_out = pi0_scale.astype(np.float32)
        pi1_loc_out = pi1_loc.astype(np.float32)
        pi1_scale_out = pi1_scale.astype(np.float32)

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
            pi0_loc=pi0_loc_out,
            pi0_scale=pi0_scale_out,
            pi1_loc=pi1_loc_out,
            pi1_scale=pi1_scale_out,
        )


# ---------------------------------------------------------------------------
# Latent core (priors + guide) used by the Beta IRT model/guide builders
# below.
# ---------------------------------------------------------------------------


def _sample_latents(
    S: int, N: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """1PL latents (ability, diff) under a Normal-Gamma hyperprior on theta, b."""
    ability = sample_normal_gamma_axis("theta", S, dev)
    diff = sample_normal_gamma_axis("b", N, dev)
    return ability, diff


def _latent_guide(S: int, N: int, dev: torch.device) -> None:
    """Mean-field Normal posterior on theta, b, and log_phi.

    log_phi starts at 0 (phi = 1) with a tight guide so the precision
    doesn't blow up before theta and b settle.
    """
    guide_mean_field_normal("theta", "ability", S, dev)
    guide_mean_field_normal("b", "diff", N, dev)
    guide_mean_field_normal("log_phi", "log_phi", N, dev, scale_init=0.1)


# ---------------------------------------------------------------------------
# Beta IRT (zero-and-one-inflated) model / guide builders.
# ---------------------------------------------------------------------------


def _build_zero_one_inflated(
    S: int, N: int, dev: torch.device
) -> tuple[
    Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
    Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
]:
    """Zero-and-one-inflated Beta-1PL model/guide.

    theta and b get a Normal-Gamma hyperprior; phi, pi0, pi1 each keep a
    fixed Normal(0, 1) prior (in log / logit space).
    """

    def model(data: torch.Tensor, is_zero: torch.Tensor, is_one: torch.Tensor) -> None:
        ability, diff = _sample_latents(S, N, dev)
        log_phi = sample_iid_normal("log_phi", N, dev)
        logit_pi0 = sample_iid_normal("logit_pi0", N, dev)
        logit_pi1 = sample_iid_normal("logit_pi1", N, dev)
        _emit_zero_one_inflated(
            ability,
            diff,
            log_phi,
            logit_pi0,
            logit_pi1,
            data,
            is_zero,
            is_one,
        )

    def guide(data: torch.Tensor, is_zero: torch.Tensor, is_one: torch.Tensor) -> None:
        guide_normal_gamma_axis("b", dev)
        guide_normal_gamma_axis("theta", dev)
        _latent_guide(S, N, dev)
        guide_mean_field_normal("logit_pi0", "logit_pi0", N, dev, scale_init=0.1)
        guide_mean_field_normal("logit_pi1", "logit_pi1", N, dev, scale_init=0.1)

    return model, guide


def _emit_zero_one_inflated(
    theta: torch.Tensor,
    diff: torch.Tensor,
    log_phi: torch.Tensor,
    logit_pi0: torch.Tensor,
    logit_pi1: torch.Tensor,
    data: torch.Tensor,
    is_zero: torch.Tensor,
    is_one: torch.Tensor,
) -> None:
    """Zero-and-one-inflated Beta likelihood, added via pyro.factor.

    Per-cell log-likelihood:
        zeros:      log(pi0)
        ones:       log(1 - pi0) + log(pi1)
        continuous: log(1 - pi0) + log(1 - pi1) + log Beta(x; alpha, beta)

    A cell is a zero if X <= _ZERO_CUTOFF and a one if X >= _ONE_CUTOFF.
    """
    mu = torch.sigmoid(theta.unsqueeze(-1) - diff.unsqueeze(-2))
    phi = log_phi.exp().unsqueeze(-2)  # [..., N] -> [..., 1, N]
    alpha = (mu * phi).clamp(min=_EPS)
    beta_param = ((1.0 - mu) * phi).clamp(min=_EPS)

    logit_pi0_b = logit_pi0.unsqueeze(-2)
    logit_pi1_b = logit_pi1.unsqueeze(-2)
    log_pi0 = F.logsigmoid(logit_pi0_b)
    log_1m_pi0 = F.logsigmoid(-logit_pi0_b)
    log_pi1 = F.logsigmoid(logit_pi1_b)
    log_1m_pi1 = F.logsigmoid(-logit_pi1_b)

    # Beta log-pdf; zeroed out at boundary cells via is_cont.
    log_beta = dist.Beta(alpha, beta_param).log_prob(data)
    is_cont = 1.0 - is_zero - is_one
    log_lik = (
        is_zero * log_pi0
        + is_one * (log_1m_pi0 + log_pi1)
        + is_cont * (log_1m_pi0 + log_1m_pi1 + log_beta)
    )
    pyro.factor("obs", log_lik.sum(dim=(-2, -1)))
