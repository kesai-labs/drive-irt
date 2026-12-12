"""BinaryIRT: 1PL / 2PL logistic IRT for pass/fail scores."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.distributions as D

from drive_irt._data import Matrix, as_matrix
from drive_irt._inference import IRTModel, Latent, subjects_frame
from drive_irt.result import FitResult

# Posterior draws used for the item-parameter stds.
_N_DRAWS = 256


class BinaryIRT(IRTModel):
    """Logistic IRT for pass/fail scores: P(pass) = sigmoid(a * (theta - b)).

    "1pl" (Rasch) holds a = 1; "2pl" learns a per item. Abilities,
    difficulties and log discriminations get hierarchical Normal priors. See
    IRTModel for the inference arguments.

    Example:
        >>> fit = BinaryIRT("1pl").fit((scores >= 0.7).astype(float))
        >>> fit.subjects.head()
    """

    def _latents(self) -> list[Latent]:
        latents = [
            Latent("theta", "subjects", hierarchical=True),
            Latent("b", "items", hierarchical=True),
        ]
        if self.model == "2pl":
            latents.append(Latent("log_a", "items", hierarchical=True))
        return latents

    def _log_lik_fn(self, m: Matrix, device: torch.device):
        values = torch.tensor(m.values, device=device)
        mask = (~torch.isnan(values)).float()
        data = torch.nan_to_num(values, nan=0.0)

        def log_lik(z):
            logits = z["theta"].unsqueeze(-1) - z["b"].unsqueeze(-2)
            if "log_a" in z:
                logits = z["log_a"].exp().unsqueeze(-2) * logits
            cell = D.Bernoulli(logits=logits).log_prob(data)
            return (cell * mask).sum(dim=(-2, -1))

        return log_lik

    def fit(self, scores: pd.DataFrame | np.ndarray) -> FitResult:
        """Fit to a subjects x items matrix of 0, 1 or NaN (missing).

        Args:
            scores: DataFrame (index = subjects, columns = items) or 2-D array.

        Returns:
            The fitted abilities and item parameters with their stds.
        """
        two_pl = self.model == "2pl"
        m = as_matrix(scores, binary=True, n_params_per_item=2 if two_pl else 1)
        post = self._posterior(m)
        draws = post.item_draws(_N_DRAWS, self.seed)
        values = {
            "difficulty": draws["b"],
            "discrimination": (
                np.exp(draws["log_a"]) if two_pl else np.ones_like(draws["b"])
            ),
        }
        cols = {}
        for name, v in values.items():
            cols[name] = v[0]
            cols[f"{name}_std"] = v[1:].std(axis=0, ddof=1)
        if not two_pl:
            cols["discrimination_std"] = np.zeros_like(cols["difficulty"])
        return FitResult(
            model="binary",
            subjects=subjects_frame(m.subject_ids, post.mean["theta"], post.theta_std),
            items=pd.DataFrame(cols, index=pd.Index(m.item_ids, name="item_id")).astype(
                np.float32
            ),
            loss=post.loss,
        )
