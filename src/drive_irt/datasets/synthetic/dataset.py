from __future__ import annotations

import numpy as np

from drive_irt.datasets.synthetic.help import (
    SyntheticDatasetBase,
    draw_beta,
    draw_poisson,
)

_IRT_MODES = ("beta", "poisson")


class IRTSyntheticDataset(SyntheticDatasetBase):
    def __init__(
        self,
        n_subjects: int,
        n_items: int,
        seed: int,
        mode: str = "beta",
        zero_inflation_rate: float = 0.0,
        one_inflation_rate: float = 0.0,
        threshold: float | None = None,
    ) -> None:
        """Canonical 1PL Beta-IRT (mode="beta") or Poisson-IRT (mode="poisson") synthetic dataset.

        Under mode="beta", cells may be stamped to exactly 0 (prob zero_inflation_rate) or 1
        (prob one_inflation_rate), mutually exclusive; nonzero rates require mode="beta". After
        load(), ground truth (pre-stamping latents) is at metas_dict["ground_truth"]["theta"]/["beta"].

        threshold (mode="beta" only): if set, binarize the matrix as score >= threshold -> 1,
        producing the binary responses required by logistic (1PL/2PL) IRT.
        """
        if mode not in _IRT_MODES:
            raise ValueError(f"mode must be one of {_IRT_MODES}, got {mode!r}")
        if mode != "beta" and (zero_inflation_rate > 0.0 or one_inflation_rate > 0.0):
            raise ValueError(
                f"zero/one inflation is only defined for mode='beta', got mode={mode!r}"
            )
        if threshold is not None and mode != "beta":
            raise ValueError(
                f"threshold binarization is only defined for mode='beta', got mode={mode!r}"
            )
        if not 0.0 <= zero_inflation_rate < 1.0:
            raise ValueError(
                f"zero_inflation_rate must be in [0, 1), got {zero_inflation_rate!r}"
            )
        if not 0.0 <= one_inflation_rate < 1.0:
            raise ValueError(
                f"one_inflation_rate must be in [0, 1), got {one_inflation_rate!r}"
            )
        if zero_inflation_rate + one_inflation_rate >= 1.0:
            raise ValueError(
                "zero_inflation_rate + one_inflation_rate must be < 1, got "
                f"{zero_inflation_rate + one_inflation_rate!r}"
            )
        super().__init__(n_subjects, n_items, seed)
        self.mode = mode
        self.zero_inflation_rate = zero_inflation_rate
        self.one_inflation_rate = one_inflation_rate
        self.threshold = threshold

    def load(self) -> None:
        rng = np.random.default_rng(self.seed)
        if self.mode == "beta":
            rm, theta, beta = draw_beta(rng, self.n_subjects, self.n_items)
            if self.zero_inflation_rate > 0.0 or self.one_inflation_rate > 0.0:
                u = rng.random(rm.shape)
                zero_mask = u < self.zero_inflation_rate
                one_mask = (u >= self.zero_inflation_rate) & (
                    u < self.zero_inflation_rate + self.one_inflation_rate
                )
                rm[zero_mask] = 0.0
                rm[one_mask] = 1.0
        else:
            rm, theta, beta = draw_poisson(rng, self.n_subjects, self.n_items)
        # Optional binarization for logistic (1PL/2PL) IRT; thresholding is a
        # dataset concern, mirroring NavHardLeaderboard.threshold.
        if self.threshold is not None:
            rm = (rm >= self.threshold).astype(np.float32)
        self._response_matrix = rm
        self._metas_dict = {"ground_truth": {"theta": theta, "beta": beta}}
