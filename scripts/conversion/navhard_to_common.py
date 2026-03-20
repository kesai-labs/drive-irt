#!/usr/bin/env python3
"""Convert NavHard evaluation CSVs to common format JSONs.

Groups all token-level results for a submission ({team_uuid}-{git_hash})
into a single JSON at data/alpasim_metric_navhard/{submission_id}.json
following the unified per-route schema defined in common_data_format.md.

Each CSV row (token/scene) becomes one evaluation entry.
Summary rows are excluded.

In NavHard: agent_trajectory has one synthetic waypoint at (0,0,0,0).
Infractions are derived from EPDMS penalty columns of each token row.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent.parent
NAVHARD_EVAL_DIR = REPO_ROOT / "outputs" / "navhard_evaluations"
OUTPUT_DIR = REPO_ROOT / "data" / "alpasim_metric_navhard"

SUMMARY_TOKENS = {
    "extended_pdm_score_stage_one",
    "extended_pdm_score_stage_two",
    "extended_pdm_score_combined",
}

# EPDMS penalty columns → infraction descriptions
PENALTY_TO_INFRACTION = {
    "no_at_fault_collisions": "Collided with another agent.",
    "drivable_area_compliance": "Drove outside drivable area.",
    "driving_direction_compliance": "Drove in wrong direction.",
    "traffic_light_compliance": "Ran red traffic light.",
}


def find_latest_csv(eval_dir: Path) -> Path | None:
    csvs = sorted(eval_dir.glob("*.csv"))
    return csvs[-1] if csvs else None


def extract_infractions(row: dict) -> list[str]:
    """Map EPDMS penalty values < 1.0 in a token row to infraction strings.

    Prefers stage_one values; falls back to stage_two if stage_one is missing.
    Each infraction type is included at most once.
    """
    infractions = []
    for col_base, description in PENALTY_TO_INFRACTION.items():
        for stage in ("stage_one", "stage_two"):
            val = row.get(f"{col_base}_{stage}", "").strip()
            if val:
                try:
                    if float(val) < 1.0:
                        infractions.append(description)
                except ValueError:
                    pass
                break  # prefer stage_one; only fall back if empty
    return infractions


def read_token_entries(csv_path: Path) -> list[dict]:
    """Read all valid token rows from a CSV and return evaluation entries."""
    entries = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            token = row.get("token", "").strip()
            if token in SUMMARY_TOKENS:
                continue
            if row.get("valid", "").strip().lower() == "false":
                continue
            entries.append({
                "route": token,
                "trajectory": [
                    {"pose": [0, 0, 0], "infractions": extract_infractions(row)}
                ],
                "gt_path": [],
            })
    return entries


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Group eval dirs by submission (team_uuid-git_hash).
    # Multiple run dirs for the same submission are full re-runs with identical
    # tokens and scores — keep only the latest CSV (by filename timestamp).
    submission_csv: dict[str, Path] = {}
    skipped = 0
    for eval_dir in sorted(NAVHARD_EVAL_DIR.iterdir()):
        if not eval_dir.is_dir() or "__" not in eval_dir.name:
            skipped += 1
            continue
        submission_id, _, _ = eval_dir.name.partition("__")
        csv_path = find_latest_csv(eval_dir)
        if csv_path is None:
            print(f"  SKIP (no CSV): {eval_dir.name}")
            skipped += 1
            continue
        # Keep the CSV with the latest filename timestamp across all runs
        if submission_id not in submission_csv or csv_path.name > submission_csv[submission_id].name:
            submission_csv[submission_id] = csv_path

    converted = 0
    for submission_id, csv_path in sorted(submission_csv.items()):
        evaluation = read_token_entries(csv_path)

        payload = {
            "agent_name": submission_id,
            "evaluation": evaluation,
        }

        out_path = OUTPUT_DIR / f"{submission_id}.json"
        out_path.write_text(json.dumps(payload, separators=(",", ":")))
        converted += 1

    print(f"\nDone: {converted} submissions converted, {skipped} skipped.")


if __name__ == "__main__":
    main()
