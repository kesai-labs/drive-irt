"""1PL Item Response Theory ranking using py-irt.

Fits a one-parameter logistic IRT model (Rasch) via variational inference.
Responses are binarized scores; subjects are ranked by estimated latent
ability (theta).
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


class OnePLIrt(RankingAlgorithm):
    """Rank subjects using a 1PL IRT model (Rasch).

    Continuous scores are binarized before fitting: score >= threshold = 1.
    Discrimination is implicitly fixed at 1, so only ability and difficulty
    are learned; the model places every item on a single latent difficulty
    axis shared with the subjects' abilities.

    Args:
        threshold: Binarization cutoff for pass/fail responses.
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
        epochs: int,
        lr: float,
        lr_decay: float,
        priors: str,
        log_every: int,
        seed: int,
        device: str,
    ) -> None:
        self.threshold = threshold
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
        subject_ids: list[str],
        item_ids: list[str],
    ) -> RankingResult:
        """Fit 1PL IRT and rank by latent ability.

        Args:
            response_matrix: Per-subject per-item float32 scores.
            subject_ids: Subject identifiers.
            item_ids: Item identifiers.

        Returns:
            Ranking ordered by IRT ability (best first). item_params contains
            only "difficulty" in item_ids order.
        """
        set_seed(self.seed)

        binary = (response_matrix >= self.threshold).astype(float)

        wide_df = pd.DataFrame(binary, index=subject_ids, columns=item_ids)  # pyright: ignore[reportArgumentType]
        dataset = Dataset.from_pandas(wide_df)

        config = IrtConfig(
            model_type="1pl",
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

        # Build item params in original item_ids order
        item_id_to_ix = {
            params["item_ids"][i]: i for i in range(len(params["item_ids"]))
        }
        diff = np.array([params["diff"][item_id_to_ix[t]] for t in item_ids])

        # Posterior std from the pyro guide. Ability/diff live in a Normal
        # space, so scale_* is the uncertainty on the same scale as the mean.
        ability_std = pyro.param("scale_ability").detach().cpu().numpy()
        diff_std_raw = pyro.param("scale_diff").detach().cpu().numpy()
        diff_std = np.array([diff_std_raw[item_id_to_ix[t]] for t in item_ids])

        # Compute 1PL negative log-likelihood from fitted params
        # P(correct) = sigmoid(ability - diff)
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
