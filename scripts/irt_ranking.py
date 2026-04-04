"""IRT-based ranking of NavHard submissions using py-irt.

Fits Item Response Theory models (1PL, 2PL) to alpasim scores.
Subjects = submissions (team-commit), items = scenes, responses = binarized scores.

Usage:
    python scripts/irt_ranking.py [--threshold 0.5] [--model 1pl] [--epochs 2000]
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from py_irt.config import IrtConfig
from py_irt.dataset import Dataset
from py_irt.training import IrtModelTrainer


def load_alpasim_scores(
    eval_dir: str = "outputs/navhard_evaluations",
    frame_role: str = "current",
) -> pd.DataFrame:
    """Load all alpasim CSVs into a wide subject × item DataFrame.

    Deduplicates submissions by team-commit hash (identical scores across routes).

    Args:
        eval_dir: Path to navhard_evaluations directory.
        frame_role: Which frame role to use ("current" or "previous").

    Returns:
        Wide DataFrame with submission IDs as index, scene route_ids as columns.
    """
    base = Path(eval_dir)
    csvs = list(base.rglob("*_alpasim.csv"))

    # Deduplicate: group by team-hash, take first CSV per group
    seen: dict[str, Path] = {}
    for csv_path in csvs:
        team_hash = csv_path.parent.name.split("__")[0]
        if team_hash not in seen:
            seen[team_hash] = csv_path

    rows: list[dict[str, float | str]] = []
    for subject_id, csv_path in seen.items():
        df = pd.read_csv(csv_path)
        frame_df = df[df["frame_role"] == frame_role]
        record: dict[str, float | str] = {"subject_id": subject_id}
        for _, row in frame_df.iterrows():
            record[row["route_id"]] = row["score"]
        rows.append(record)

    wide = pd.DataFrame(rows).set_index("subject_id")
    return wide


def binarize_scores(wide: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Binarize continuous scores: score >= threshold → 1, else → 0.

    Args:
        wide: Subject × item DataFrame with continuous scores.
        threshold: Binarization threshold.

    Returns:
        Binarized DataFrame with same shape.
    """
    return (wide >= threshold).astype(float)


def fit_irt(
    wide: pd.DataFrame,
    model_type: str = "1pl",
    epochs: int = 2000,
    lr: float = 0.1,
    device: str = "cpu",
) -> dict:
    """Fit an IRT model using py-irt.

    Args:
        wide: Subject × item DataFrame (binary or continuous).
        model_type: IRT model type ("1pl", "2pl", "4pl").
        epochs: Number of training epochs.
        lr: Learning rate.
        device: torch device.

    Returns:
        Best parameters dict from py-irt with ability and difficulty estimates.
    """
    dataset = Dataset.from_pandas(wide, subject_column=None, item_columns=None)

    config = IrtConfig(
        model_type=model_type,
        epochs=epochs,
        lr=lr,
        lr_decay=0.9999,
        priors="vague",
        log_every=500,
    )

    trainer = IrtModelTrainer(
        data_path=Path("."),  # unused when dataset is provided
        config=config,
        dataset=dataset,
    )
    trainer.train(device=device, epochs=epochs)
    return trainer.best_params


def extract_ranking(params: dict) -> pd.DataFrame:
    """Extract subject ability ranking from IRT parameters.

    Args:
        params: py-irt best_params dict.

    Returns:
        DataFrame with subject_id and ability, sorted descending.
    """
    abilities = params["ability"]
    subject_ids = params["subject_ids"]

    ranking = pd.DataFrame({
        "subject_id": [subject_ids[i] for i in range(len(subject_ids))],
        "ability": abilities,
    })
    ranking = ranking.sort_values("ability", ascending=False).reset_index(drop=True)
    ranking.index.name = "rank"
    ranking.index = ranking.index + 1
    return ranking


def extract_item_params(params: dict) -> pd.DataFrame:
    """Extract item (scene) difficulty parameters from IRT results.

    Args:
        params: py-irt best_params dict.

    Returns:
        DataFrame with item_id and difficulty, sorted descending.
    """
    item_ids = params["item_ids"]
    difficulties = params["diff"]

    items = pd.DataFrame({
        "item_id": [item_ids[i] for i in range(len(item_ids))],
        "difficulty": difficulties,
    })

    if "disc" in params:
        items["discrimination"] = params["disc"]

    items = items.sort_values("difficulty", ascending=False).reset_index(drop=True)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="IRT-based ranking of NavHard submissions")
    parser.add_argument("--eval-dir", default="outputs/navhard_evaluations")
    parser.add_argument("--frame-role", default="current", choices=["current", "previous"])
    parser.add_argument("--threshold", type=float, default=0.5, help="Binarization threshold")
    parser.add_argument("--model", default="1pl", choices=["1pl", "2pl", "4pl"])
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="outputs/irt_ranking.csv")
    args = parser.parse_args()

    print(f"Loading alpasim scores from {args.eval_dir} (frame_role={args.frame_role})")
    wide = load_alpasim_scores(args.eval_dir, args.frame_role)
    print(f"  {wide.shape[0]} submissions × {wide.shape[1]} items")

    print(f"Binarizing scores with threshold={args.threshold}")
    binary = binarize_scores(wide, args.threshold)
    pct_correct = binary.values.mean() * 100
    print(f"  {pct_correct:.1f}% correct after binarization")

    print(f"Fitting {args.model.upper()} IRT model ({args.epochs} epochs, lr={args.lr})")
    params = fit_irt(binary, args.model, args.epochs, args.lr, args.device)

    ranking = extract_ranking(params)
    print(f"\nTop 10 submissions by IRT ability:")
    print(ranking.head(10).to_string())

    items = extract_item_params(params)
    print(f"\nTop 10 hardest items (scenes):")
    print(items.head(10).to_string())

    # Also compute mean score ranking for comparison
    mean_scores = wide.mean(axis=1).sort_values(ascending=False)
    mean_ranking = pd.DataFrame({
        "subject_id": mean_scores.index,
        "mean_score": mean_scores.values,
    })
    mean_ranking.index = range(1, len(mean_ranking) + 1)
    mean_ranking.index.name = "rank"

    # Merge IRT rank and mean rank
    comparison = ranking.copy()
    comparison["irt_rank"] = range(1, len(comparison) + 1)
    mean_map = {sid: i + 1 for i, sid in enumerate(mean_scores.index)}
    comparison["mean_rank"] = comparison["subject_id"].map(mean_map)
    comparison["rank_diff"] = comparison["mean_rank"] - comparison["irt_rank"]

    print(f"\nLargest rank changes (IRT vs mean):")
    biggest_changes = comparison.reindex(comparison["rank_diff"].abs().sort_values(ascending=False).index)
    print(biggest_changes.head(10).to_string())

    # Save outputs
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_path, index=False)
    print(f"\nRanking saved to {output_path}")

    items_path = output_path.with_name("irt_item_params.csv")
    items.to_csv(items_path, index=False)
    print(f"Item parameters saved to {items_path}")


if __name__ == "__main__":
    main()
