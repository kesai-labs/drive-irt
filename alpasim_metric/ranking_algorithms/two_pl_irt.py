"""2PL Item Response Theory ranking using py-irt.

Fits a two-parameter logistic IRT model via variational inference.
Subjects = submissions, items = scenes, responses = binarized scores.
Submissions are ranked by estimated latent ability (theta).
"""

from __future__ import annotations

from pathlib import Path

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyro
from beartype import beartype
from py_irt.config import IrtConfig
from py_irt.dataset import Dataset
from py_irt.training import IrtModelTrainer
from scipy.special import expit

from alpasim_metric.common.help import set_seed
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)


class TwoPLIrt(RankingAlgorithm):
    """Rank submissions using a 2PL IRT model.

    Continuous scores are binarized before fitting: score >= threshold → 1.

    Args:
        threshold: Binarization cutoff for pass/fail responses.
        model_type: IRT model type (e.g. ``"2pl"``, ``"1pl"``).
        epochs: Number of variational inference iterations.
        lr: Initial learning rate for Adam optimizer.
        lr_decay: Exponential decay factor applied each epoch.
        priors: Prior specification for py-irt (e.g. ``"vague"``, ``"hierarchical"``).
        log_every: Log training progress every N epochs.
        seed: Random seed for reproducibility.
        device: Torch device string ("cpu" or "cuda").
    """

    @beartype
    def __init__(
        self,
        threshold: float,
        model_type: str,
        epochs: int,
        lr: float,
        lr_decay: float,
        priors: str,
        log_every: int,
        seed: int,
        device: str,
    ) -> None:
        self.threshold = threshold
        self.model_type = model_type
        self.epochs = epochs
        self.lr = lr
        self.lr_decay = lr_decay
        self.priors = priors
        self.log_every = log_every
        self.seed = seed
        self.device = device

    @jt.jaxtyped(typechecker=beartype)
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        submission_ids: list[str],
        scene_tokens: list[str],
    ) -> RankingResult:
        """Fit 2PL IRT and rank by latent ability.

        Args:
            response_matrix: Per-submission per-scene float32 scores.
            submission_ids: Submission directory names.
            scene_tokens: Scene token strings.

        Returns:
            Ranking ordered by IRT ability (best first). item_params
            contains "difficulty" and "discrimination" in scene_tokens order.
        """
        set_seed(self.seed)

        binary = (response_matrix >= self.threshold).astype(float)

        wide_df = pd.DataFrame(binary, index=submission_ids, columns=scene_tokens)
        dataset = Dataset.from_pandas(wide_df)

        config = IrtConfig(
            model_type=self.model_type,
            epochs=self.epochs,
            lr=self.lr,
            lr_decay=self.lr_decay,
            priors=self.priors,
            log_every=self.log_every,
        )

        trainer = IrtModelTrainer(
            data_path=Path("."),
            config=config,
            dataset=dataset,
        )
        trainer.train(device=self.device, epochs=self.epochs)
        params = trainer.best_params
        assert params is not None, "IRT training produced no parameters"

        abilities = np.array(params["ability"])
        order = np.argsort(-abilities)

        # Build item params in original scene_tokens order
        item_id_to_ix = {
            params["item_ids"][i]: i for i in range(len(params["item_ids"]))
        }
        diff = np.array([params["diff"][item_id_to_ix[t]] for t in scene_tokens])
        disc = np.array([params["disc"][item_id_to_ix[t]] for t in scene_tokens])

        # Posterior std from the pyro guide. Ability/diff are Normal — scale_*
        # is directly the std. Discrimination is LogNormal(loc_slope, scale_slope);
        # propagate via delta method: std(disc) ≈ disc * scale_slope.
        ability_std = pyro.param("scale_ability").detach().cpu().numpy()
        diff_std_raw = pyro.param("scale_diff").detach().cpu().numpy()
        disc_log_std_raw = pyro.param("scale_slope").detach().cpu().numpy()
        diff_std = np.array([diff_std_raw[item_id_to_ix[t]] for t in scene_tokens])
        disc_log_std = np.array(
            [disc_log_std_raw[item_id_to_ix[t]] for t in scene_tokens]
        )
        disc_std = disc * disc_log_std

        # Compute 2PL negative log-likelihood from fitted params
        # P(correct) = sigmoid(disc * (ability - diff))
        prob = expit(disc[None, :] * (abilities[:, None] - diff[None, :]))
        log_lik = np.where(binary, np.log(prob + 1e-12), np.log(1 - prob + 1e-12))
        self.best_loss = -float(log_lik.sum())

        return RankingResult(
            submission_ids=[submission_ids[i] for i in order],
            scores=abilities[order],
            item_params={"difficulty": diff, "discrimination": disc},
            score_uncertainty=ability_std[order].astype(np.float32),
            item_param_uncertainty={
                "difficulty": diff_std.astype(np.float32),
                "discrimination": disc_std.astype(np.float32),
            },
        )
