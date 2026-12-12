"""BetaIRT: zero-and-one-inflated Beta IRT (Molenaar et al., 2022) for scores in [0, 1]."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from drive_irt._data import Matrix, as_matrix
from drive_irt._inference import IRTModel, Latent, subjects_frame
from drive_irt.result import FitResult

_EPS = 1e-6
# Scores within this distance of 0 or 1 count as exactly 0 or 1.
_EXACT = 1e-4
# Keeps log(1 - exp(x)) finite when softplus(g1_raw) underflows.
_LOG_RATIO_CAP = -1e-6
# Bounds the Beta shape exponents so a constant item cannot push them to inf.
_LOG_SHAPE_CAP = -math.log(_EPS)
# Posterior draws used for the item-parameter stds.
_N_DRAWS = 256


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    cut = -math.log(2.0)
    return torch.where(
        x < cut,
        torch.log1p(-torch.exp(x.clamp(max=cut))),
        torch.log(-torch.expm1(x.clamp(min=cut))),
    )


def _log_lik_fn(m: Matrix, device: torch.device):
    """Log-likelihood over the observed cells, split by kind.

    A cell is exactly 0, exactly 1, or in between; only the in-between cells
    need the (expensive) Beta density, and on boards with many exact scores
    they are a minority. So each kind is gathered into a flat cell list once,
    and the likelihood never builds the dense [particles, S, N] tensor or
    touches missing cells.
    """
    v = m.values
    observed = ~np.isnan(v)
    zero = observed & (v <= _EXACT)
    one = observed & (v >= 1.0 - _EXACT)
    cont = observed & ~zero & ~one

    def cells(mask):
        s, n = np.nonzero(mask)
        return (
            torch.tensor(s, dtype=torch.long, device=device),
            torch.tensor(n, dtype=torch.long, device=device),
        )

    zero_s, zero_n = cells(zero)
    one_s, one_n = cells(one)
    cont_s, cont_n = cells(cont)
    y = torch.tensor(np.clip(v[cont], _EPS, 1.0 - _EPS), device=device)
    log_y, log_1my = torch.log(y), torch.log1p(-y)

    def log_lik(z):
        """Log-likelihood per particle. Raw intercepts: eta = a * theta - b."""
        theta = z["theta"]
        a = z["log_a"].exp() if "log_a" in z else None
        g0 = z["g0"]
        g1 = g0 + F.softplus(z["g1_raw"])  # softplus keeps g1 > g0

        def a_theta(s, n):
            return theta[:, s] if a is None else a[:, n] * theta[:, s]

        # Exact 0: P = sigmoid(g0 - a theta); exact 1: P = sigmoid(a theta - g1).
        total = F.logsigmoid(g0[:, zero_n] - a_theta(zero_s, zero_n)).sum(-1)
        total = total + F.logsigmoid(a_theta(one_s, one_n) - g1[:, one_n]).sum(-1)

        # In between: P(neither 0 nor 1) times the Beta density.
        at = a_theta(cont_s, cont_n)
        z0 = g0[:, cont_n] - at
        z1 = g1[:, cont_n] - at
        log_ratio = (F.logsigmoid(z0) - F.logsigmoid(z1)).clamp(max=_LOG_RATIO_CAP)
        log_cont = F.logsigmoid(z1) + _log1mexp(log_ratio)
        eta = at - z["b"][:, cont_n]
        o = z["o"][:, cont_n]
        alpha = ((eta + o) / 2).clamp(-_LOG_SHAPE_CAP, _LOG_SHAPE_CAP).exp()
        beta = ((o - eta) / 2).clamp(-_LOG_SHAPE_CAP, _LOG_SHAPE_CAP).exp()
        log_beta = (
            (alpha - 1.0) * log_y
            + (beta - 1.0) * log_1my
            - (torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta))
        )
        return total + (log_cont + log_beta).sum(-1)

    return log_lik


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _half_score_ability(a, loc, g0, g1, iters: int = 80) -> np.ndarray:
    """Ability at which the expected score is 0.5, by bisection (elementwise).

    E(theta) = s1 + (s0 - s1) * sigmoid(a (theta - loc)) with
    s0 = sigmoid(a (theta - g0)) and s1 = sigmoid(a (theta - g1)) rises from 0
    to 1 in theta, so the root is unique.
    """
    lo = np.minimum(np.minimum(loc, g0), g1) - 40.0 / a
    hi = np.maximum(np.maximum(loc, g0), g1) + 40.0 / a
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s0, s1 = _sigmoid(a * (mid - g0)), _sigmoid(a * (mid - g1))
        e = s1 + (s0 - s1) * _sigmoid(a * (mid - loc))
        below = e < 0.5
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def _item_table(draws: dict[str, np.ndarray], two_pl: bool) -> dict:
    """Ability-scale item parameters: row 0 of the draws is the posterior mean.

    The model's intercepts enter as a * theta - b; dividing by a puts the
    Beta centre (location) and the thresholds g0 < g1 on the ability scale.
    difficulty is the ability whose expected score is 0.5.
    """
    b = draws["b"]
    a = np.exp(draws["log_a"]) if two_pl else np.ones_like(b)
    g0_raw = draws["g0"]
    g1_raw = g0_raw + np.logaddexp(0.0, draws["g1_raw"])  # softplus
    values = {
        "location": b / a,
        "discrimination": a,
        "precision": np.exp(draws["o"] / 2.0),
        "g0": g0_raw / a,
        "g1": g1_raw / a,
    }
    values["difficulty"] = _half_score_ability(
        a, values["location"], values["g0"], values["g1"]
    )
    order = ["difficulty", "discrimination", "location", "precision", "g0", "g1"]
    cols = {}
    for name in order:
        cols[name] = values[name][0]
        cols[f"{name}_std"] = values[name][1:].std(axis=0, ddof=1)
    if not two_pl:
        cols["discrimination_std"] = np.zeros_like(b[0])
    return cols


class BetaIRT(IRTModel):
    """Zero-and-one-inflated Beta IRT for scores in [0, 1] (Molenaar et al., 2022).

    Each score is exactly 0, exactly 1, or a Beta draw in between. Per item:
    a discrimination a (held at 1 for "1pl"), a location of the Beta part,
    a precision, and thresholds g0 < g1 that set how often scores land
    exactly on 0 or 1. All locations are reported on the ability scale; the
    item's difficulty is the ability whose expected score is 0.5. See
    IRTModel for the inference arguments.

    Example:
        >>> fit = BetaIRT("2pl").fit(scores)
        >>> fit.subjects.head()
    """

    def _latents(self) -> list[Latent]:
        latents = [
            Latent("theta", "subjects", hierarchical=True),
            Latent("b", "items", hierarchical=True),
        ]
        if self.model == "2pl":
            latents.append(Latent("log_a", "items"))
        latents += [
            Latent("o", "items"),
            Latent("g0", "items"),
            Latent("g1_raw", "items"),
        ]
        return latents

    def _log_lik_fn(self, m: Matrix, device: torch.device):
        return _log_lik_fn(m, device)

    def fit(self, scores: pd.DataFrame | np.ndarray) -> FitResult:
        """Fit to a subjects x items matrix of scores in [0, 1] or NaN (missing).

        Args:
            scores: DataFrame (index = subjects, columns = items) or 2-D array.

        Returns:
            The fitted abilities and item parameters with their stds.
        """
        two_pl = self.model == "2pl"
        m = as_matrix(scores, n_params_per_item=5 if two_pl else 4)
        post = self._posterior(m)
        items = pd.DataFrame(
            _item_table(post.item_draws(_N_DRAWS, self.seed), two_pl),
            index=pd.Index(m.item_ids, name="item_id"),
        ).astype(np.float32)
        return FitResult(
            model="beta",
            subjects=subjects_frame(m.subject_ids, post.mean["theta"], post.theta_std),
            items=items,
            loss=post.loss,
        )
