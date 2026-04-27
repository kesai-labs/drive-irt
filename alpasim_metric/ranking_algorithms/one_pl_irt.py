"""1PL Item Response Theory ranking using py-irt.

Usage tips:
    - Tune the optimizer hyperparameters (epochs, lr, lr_decay) when fits
      look under- or over-trained; the defaults are not universal.
    - Sweep threshold values too: the binarization cutoff materially
      changes which items are informative and the resulting ranking.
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
        """Rank subjects using a 1PL IRT model (Rasch).

        Continuous scores are binarized before fitting: pass = score >=
        threshold. Discrimination is implicitly fixed at 1, so only ability
        and difficulty are learned. The model places every item on a single
        latent difficulty axis shared with the subjects' abilities.

        Args:
            threshold: Binarization cutoff for pass/fail responses.
            epochs: Number of variational inference iterations.
            lr: Initial learning rate for the Adam optimizer.
            lr_decay: Exponential decay factor applied each epoch.
            priors: py-irt prior name, e.g. "vague" or "hierarchical".
            log_every: Log training progress every N epochs.
            seed: Random seed for reproducibility.
            device: Torch device string, e.g. "cpu" or "cuda".
        """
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
        """Fit a 1PL IRT model and rank subjects by latent ability.

        Returns subjects in best-first order. The reported difficulties
        are in the caller's item_ids order (not the order py-irt chose
        internally), and uncertainty fields hold the variational guide's
        posterior std on the same scale as the mean.
        """
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        assert ((response_matrix >= 0.0) & (response_matrix <= 1.0)).all(), (
            "response_matrix entries must lie in [0, 1] before binarization"
        )

        set_seed(self.seed)

        # py-irt expects 0/1 responses, so binarize at the configured cutoff.
        binary = (response_matrix >= self.threshold).astype(float)

        # py-irt consumes a wide DataFrame indexed by subject, columns by item.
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

        # data_path is required by the API but unused when dataset is supplied.
        trainer = IrtModelTrainer(
            data_path=Path("."),
            config=config,
            dataset=dataset,
        )
        trainer.train(device=self.device, epochs=self.epochs)
        params = trainer.best_params
        assert params is not None, "IRT training produced no parameters"

        # Sort subjects descending by latent ability.
        abilities = np.array(params["ability"])
        order = np.argsort(-abilities)

        # py-irt re-orders items internally, so build a lookup back to
        # the caller's original item_ids order.
        item_id_to_ix = {
            params["item_ids"][i]: i for i in range(len(params["item_ids"]))
        }
        diff = np.array([params["diff"][item_id_to_ix[t]] for t in item_ids])

        # Posterior std from the pyro guide. Ability and diff live in a
        # Normal space, so scale_* is the uncertainty on the same scale
        # as the corresponding mean.
        ability_std = pyro.param("scale_ability").detach().cpu().numpy()
        diff_std_raw = pyro.param("scale_diff").detach().cpu().numpy()
        # Reorder diff_std to match caller-provided item_ids, same as diff.
        diff_std = np.array([diff_std_raw[item_id_to_ix[t]] for t in item_ids])

        # Negative log-likelihood under the fitted model:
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
