"""FitResult: what every IRT fit returns."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from drive_irt._data import as_matrix

# Item columns that are locations on the ability scale. They move with the
# scores under rescale; discriminations move inversely.
_LOCATIONS = ("difficulty", "location", "g0", "g1")
# Half-width of a 95% interval of a Normal, in stds.
_Z95 = 1.959963984540054


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


@dataclass(frozen=True)
class FitResult:
    """Fitted abilities and item parameters.

    Abilities and every item location share one ability scale, and a is the
    item's discrimination (1 for 1pl). An item's difficulty is the ability at
    which the expected score is 0.5; for a binary fit P(pass) =
    sigmoid(a * (theta - difficulty)).

    Attributes:
        model: "binary" or "beta", the likelihood that was fitted.
        subjects: Indexed by subject_id, sorted best-first. Columns: score
            (ability theta) and score_std.
        items: Indexed by item_id, in input order. Columns: difficulty,
            difficulty_std, discrimination, discrimination_std. Beta fits add
            location (centre of the Beta part), precision, and the zero/one
            thresholds g0 < g1, each with a _std column; location, g0 and g1
            are ability-scale values like difficulty.
        loss: Negative log-likelihood of the data at the posterior means.
    """

    model: Literal["binary", "beta"]
    subjects: pd.DataFrame
    items: pd.DataFrame
    loss: float

    def __repr__(self) -> str:
        return (
            f"FitResult(model={self.model!r}, {len(self.subjects)} subjects, "
            f"{len(self.items)} items, loss={self.loss:.4f})"
        )

    def predict(self) -> pd.DataFrame:
        """Expected score per (subject, item) at the posterior means.

        For a binary fit this is the probability of a 1. Rows follow
        subjects (best-first), columns follow items.
        """
        theta = self.subjects["score"].to_numpy(np.float64)[:, None]
        a = self.items["discrimination"].to_numpy(np.float64)[None, :]
        centre = "location" if self.model == "beta" else "difficulty"
        b = self.items[centre].to_numpy(np.float64)[None, :]
        mean = _sigmoid(a * (theta - b))
        if self.model == "beta":
            g0 = self.items["g0"].to_numpy(np.float64)[None, :]
            g1 = self.items["g1"].to_numpy(np.float64)[None, :]
            p_zero = _sigmoid(a * (g0 - theta))
            p_one = _sigmoid(a * (theta - g1))
            mean = p_one + np.clip(1.0 - p_zero - p_one, 0.0, 1.0) * mean
        return pd.DataFrame(
            mean.astype(np.float32), index=self.subjects.index, columns=self.items.index
        )

    def violations(self, scores: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Confident violations per (subject, item) cell.

        The fit is confident about a cell when the 95% intervals of the
        subject's ability and the item's difficulty do not overlap. Such a cell
        is a violation when the observed score contradicts that order. A binary
        fit counts 1 for a fail above the item's difficulty or a pass below it.
        A beta fit counts how far the score falls short of predict() above the
        difficulty, or exceeds it below.

        Args:
            scores: The matrix given to fit; rows and columns are matched by id.

        Returns:
            The violation of each cell, 0 where there is none and NaN where the
            score is missing. Rows follow subjects, columns follow items.
        """
        m = as_matrix(scores)
        observed = (
            m.to_frame().loc[self.subjects.index, self.items.index].to_numpy(np.float64)
        )
        theta = self.subjects["score"].to_numpy(np.float64)[:, None]
        theta_half = _Z95 * self.subjects["score_std"].to_numpy(np.float64)[:, None]
        b = self.items["difficulty"].to_numpy(np.float64)[None, :]
        b_half = _Z95 * self.items["difficulty_std"].to_numpy(np.float64)[None, :]
        above = theta - theta_half > b + b_half
        below = theta + theta_half < b - b_half
        if self.model == "binary":
            cells = (above & (observed == 0.0)) | (below & (observed == 1.0))
            cells = cells.astype(np.float64)
        else:
            gap = observed - self.predict().to_numpy(np.float64)
            cells = above * np.maximum(-gap, 0.0) + below * np.maximum(gap, 0.0)
        cells = np.where(np.isnan(observed), np.nan, cells)
        return pd.DataFrame(cells, index=self.subjects.index, columns=self.items.index)

    def violation_rate(self, scores: pd.DataFrame | np.ndarray) -> float:
        """Mean of violations(scores) over the observed cells. Lower is better.

        Args:
            scores: The matrix given to fit; rows and columns are matched by id.

        Returns:
            The rate: 0 when no confident cell is contradicted by its score.
        """
        return float(np.nanmean(self.violations(scores).to_numpy()))

    def rescale(self, a: float, b: float) -> FitResult:
        """Move the fit onto the ability scale theta' = a * theta + b.

        Locations and their stds map with the scores; discriminations divide
        by a, so predict() is unchanged.

        Args:
            a: Positive slope.
            b: Offset.

        Returns:
            A new fit on the rescaled ability scale.
        """
        if not a > 0:
            raise ValueError(f"rescale needs a positive slope, got a={a!r}")
        subjects = self.subjects.copy()
        subjects["score"] = a * subjects["score"] + b
        subjects["score_std"] = a * subjects["score_std"]
        items = self.items.copy()
        for col in _LOCATIONS:
            if col in items:
                items[col] = a * items[col] + b
                items[f"{col}_std"] = a * items[f"{col}_std"]
        items["discrimination"] = items["discrimination"] / a
        items["discrimination_std"] = items["discrimination_std"] / a
        return replace(self, subjects=subjects, items=items)

    def to_elo(
        self, low: str, high: str, elo_low: float = 1000.0, elo_high: float = 1600.0
    ) -> FitResult:
        """Rescale so subject low scores elo_low and subject high scores elo_high.

        Args:
            low: Subject id pinned to elo_low.
            high: Subject id pinned to elo_high; must score above low.
            elo_low: Elo value of low.
            elo_high: Elo value of high; must exceed elo_low.

        Returns:
            A new fit on the Elo scale.
        """
        for sid in (low, high):
            if sid not in self.subjects.index:
                raise KeyError(f"subject {sid!r} is not in this fit")
        theta_low = float(self.subjects.at[low, "score"])
        theta_high = float(self.subjects.at[high, "score"])
        if not elo_high > elo_low:
            raise ValueError("elo_high must exceed elo_low")
        if not theta_high > theta_low:
            raise ValueError(
                f"{high!r} must score above {low!r} ({theta_high} <= {theta_low})"
            )
        a = (elo_high - elo_low) / (theta_high - theta_low)
        return self.rescale(a, elo_low - a * theta_low)

    def save(self, directory: str | Path) -> Path:
        """Write subjects.csv, items.csv and meta.json to directory."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.subjects.to_csv(directory / "subjects.csv")
        self.items.to_csv(directory / "items.csv")
        meta = {"model": self.model, "loss": self.loss}
        (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> FitResult:
        """Read a FitResult written by save()."""
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text())

        def read(name: str, index: str) -> pd.DataFrame:
            # Ids stay verbatim strings ("007", "NA"); only value columns parse NaN.
            cols = pd.read_csv(directory / name, nrows=0).columns
            df = pd.read_csv(
                directory / name,
                dtype={index: str},
                keep_default_na=False,
                na_values={c: ["", "nan", "NaN"] for c in cols if c != index},
            )
            return df.set_index(index).astype(np.float32)

        return cls(
            model=meta["model"],
            subjects=read("subjects.csv", "subject_id"),
            items=read("items.csv", "item_id"),
            loss=float(meta["loss"]),
        )
