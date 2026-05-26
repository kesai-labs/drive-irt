from __future__ import annotations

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
from drive_irt.irt.abstract_irt import IRTResult, VariationalIRT
from drive_irt.irt.variational import MeanFieldNormalLatent, NormalGammaLatent


@dataclass
class BetaIrtResult(IRTResult):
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


class _BetaGuide(nn.Module):
    """Guide module for the zero-and-one-inflated Beta-1PL IRT model.

    Hierarchical Normal-Gamma latents for ability theta (subjects) and difficulty
    b (items); vague Normal(0, 1) latents for the per-item log-precision log_phi
    and the two inflation logits logit_pi0 / logit_pi1. The likelihood mixes a
    Beta on the continuous cells with point masses at the 0 / 1 boundary.
    """

    def __init__(
        self,
        data: jt.Float[torch.Tensor, "S N"],
        is_zero: jt.Float[torch.Tensor, "S N"],
        is_one: jt.Float[torch.Tensor, "S N"],
        mask: jt.Float[torch.Tensor, "S N"],
        eps: float,
    ) -> None:
        """Build the latents for a clipped [S, N] response matrix.

        Args:
            data: Response matrix clipped into (eps, 1 - eps), shape [S, N].
                NaN entries have been substituted with a finite dummy upstream;
                ``mask`` zeros their contribution out in the sum.
            is_zero: 1.0 where the original response was a zero spike, else 0.0.
                Always 0 at NaN cells (NaN comparisons are False).
            is_one: 1.0 where the original response was a one spike, else 0.0.
                Always 0 at NaN cells.
            mask: 1.0 where the response was observed, 0.0 where it was NaN.
            eps: Floor for the Beta concentration parameters.
        """
        super().__init__()
        self.data = data
        self.is_zero = is_zero
        self.is_one = is_one
        self.mask = mask
        self.eps = eps
        S, N = data.shape
        dev = data.device
        self.ability = NormalGammaLatent(S, dev)
        self.difficulty = NormalGammaLatent(N, dev)
        self.log_phi = MeanFieldNormalLatent(N, dev, scale_init=0.1)
        self.logit_pi0 = MeanFieldNormalLatent(N, dev, scale_init=0.1)
        self.logit_pi1 = MeanFieldNormalLatent(N, dev, scale_init=0.1)

    def negative_elbo(self, num_particles: int) -> jt.Float[torch.Tensor, ""]:
        """Negative ELBO averaged over num_particles for the inflated Beta model.

        Per cell: log(pi0) for zeros, log(1-pi0)+log(pi1) for ones, else
        log(1-pi0)+log(1-pi1)+log Beta(x).
        """
        abilities, prior_reg_ability = self.ability.sample_with_prior_reg(
            num_particles
        )  # [P, S]
        difficulties, prior_reg_difficulty = self.difficulty.sample_with_prior_reg(
            num_particles
        )  # [P, N]
        log_phi, prior_reg_phi = self.log_phi.sample_with_prior_reg(
            num_particles
        )  # [P, N]
        logit_pi0, prior_reg_pi0 = self.logit_pi0.sample_with_prior_reg(
            num_particles
        )  # [P, N]
        logit_pi1, prior_reg_pi1 = self.logit_pi1.sample_with_prior_reg(
            num_particles
        )  # [P, N]

        mu = torch.sigmoid(
            abilities.unsqueeze(-1) - difficulties.unsqueeze(-2)
        )  # [P, S, N]
        phi = log_phi.exp().unsqueeze(-2)  # [P, 1, N]
        alpha = (mu * phi).clamp(min=self.eps)
        beta_param = ((1.0 - mu) * phi).clamp(min=self.eps)

        logit_pi0_b = logit_pi0.unsqueeze(-2)
        logit_pi1_b = logit_pi1.unsqueeze(-2)
        log_pi0 = F.logsigmoid(logit_pi0_b)
        log_1m_pi0 = F.logsigmoid(-logit_pi0_b)
        log_pi1 = F.logsigmoid(logit_pi1_b)
        log_1m_pi1 = F.logsigmoid(-logit_pi1_b)

        # Beta log-pdf; zeroed out at boundary cells via is_cont.
        log_beta = D.Beta(alpha, beta_param).log_prob(self.data)
        is_cont = 1.0 - self.is_zero - self.is_one
        log_lik_cell = (
            self.is_zero * log_pi0
            + self.is_one * (log_1m_pi0 + log_pi1)
            + is_cont * (log_1m_pi0 + log_1m_pi1 + log_beta)
        )  # [P, S, N]
        log_lik = (log_lik_cell * self.mask).sum(dim=(-2, -1))  # [P]
        elbo = (
            log_lik
            + prior_reg_ability
            + prior_reg_difficulty
            + prior_reg_phi
            + prior_reg_pi0
            + prior_reg_pi1
        )
        return -elbo.mean()

    def surfaced_params(self) -> dict[str, torch.Tensor]:
        """Posterior means / stds to tail-average and read back after fitting."""
        return {
            "loc_ability": self.ability.loc,
            "scale_ability": self.ability.scale,
            "loc_difficulty": self.difficulty.loc,
            "scale_difficulty": self.difficulty.scale,
            "loc_log_phi": self.log_phi.loc,
            "scale_log_phi": self.log_phi.scale,
            "loc_logit_pi0": self.logit_pi0.loc,
            "scale_logit_pi0": self.logit_pi0.scale,
            "loc_logit_pi1": self.logit_pi1.loc,
            "scale_logit_pi1": self.logit_pi1.scale,
        }


class BetaIrt(VariationalIRT):
    """Rank subjects using a zero-and-one-inflated Beta-IRT model."""

    RESULT_CLS = BetaIrtResult

    def __init__(
        self,
        epochs: int = 1000,
        lr: float = 0.1,
        lr_decay: float = 0.975,
        log_every: int = 100,
        seed: int = 42,
        device: str = "cpu",
        num_particles: int = 16,
        clip_norm: float = 10.0,
        average_iterate_tail_percentage: float | None = 0.025,
    ) -> None:
        # Beta IRT adds no hyperparameters beyond the shared SVI set;
        # defaults match configs/irt/beta_irt.yaml.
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

    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> BetaIrtResult:
        """Fit the zero-and-one-inflated Beta-1PL model and rank subjects best-first.

        Difficulties are in caller-provided item order; phi rides on precision and the
        inflation spikes on pi0_loc/pi0_scale/pi1_loc/pi1_scale.
        """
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
        # Identifiability: every subject and every item must touch the data.
        assert observed.any(axis=1).all(), (
            "every subject (row) must have at least one non-NaN response; "
            "drop empty subjects before fitting"
        )
        assert observed.any(axis=0).all(), (
            "every item (column) must have at least one non-NaN response; "
            "drop empty items before fitting"
        )
        # Reject under-determined fits. Beta-1PL has S ability, N difficulty,
        # plus N each for log_phi, logit_pi0, logit_pi1 -> S + 4N parameters.
        S, N = response_matrix.shape
        n_params = S + 4 * N
        n_obs = int(observed.sum())
        assert n_obs >= n_params, (
            f"too few observations ({n_obs}) for the model size ({n_params} "
            f"parameters); add data or use a smaller model"
        )

        set_seed(self.seed)

        dev = torch.device(self.device)
        # Flag exact-0 / exact-1 cells; clip the rest into (_EPS, 1-_EPS) for
        # the Beta. NaN cells are False under <=/>= comparisons (so is_zero
        # and is_one are 0 there) and are substituted with a finite dummy 0.5
        # so the Beta log_prob never sees NaN; mask zeros them out in the sum.
        is_zero_np = (response_matrix <= _ZERO_CUTOFF).astype(np.float32)
        is_one_np = (response_matrix >= _ONE_CUTOFF).astype(np.float32)
        safe = np.where(observed, response_matrix, 0.5)
        clipped = np.clip(safe, _EPS, 1.0 - _EPS).astype(np.float32)
        mask_np = observed.astype(np.float32)
        data = torch.tensor(clipped, dtype=torch.float32, device=dev)
        is_zero = torch.tensor(is_zero_np, dtype=torch.float32, device=dev)
        is_one = torch.tensor(is_one_np, dtype=torch.float32, device=dev)
        mask = torch.tensor(mask_np, dtype=torch.float32, device=dev)

        guide = _BetaGuide(data, is_zero, is_one, mask, _EPS)
        params = self._fit_svi(guide, "Beta IRT")
        abilities = params["loc_ability"]
        ability_std = params["scale_ability"]
        difficulties = params["loc_difficulty"]
        difficulty_std = params["scale_difficulty"]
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
        mu = expit(abilities[:, None] - difficulties[None, :])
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
        best_loss = -float((log_lik * mask_np).sum())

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
            difficulties=difficulties.astype(np.float32),
            score_uncertainty=ability_std[order].astype(np.float32),
            difficulty_uncertainty=difficulty_std.astype(np.float32),
            precision=precision,
            precision_uncertainty=precision_uncertainty,
            best_loss=best_loss,
            pi0_loc=pi0_loc_out,
            pi0_scale=pi0_scale_out,
            pi1_loc=pi1_loc_out,
            pi1_scale=pi1_scale_out,
        )
