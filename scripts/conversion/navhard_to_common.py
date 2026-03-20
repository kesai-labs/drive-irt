#!/usr/bin/env python3
"""Convert NavHard evaluation CSVs to common format JSONs.

Each CSV in outputs/navhard_evaluations/{team_id}-{hash}__{route_id}/
is converted to a single JSON at data/alpasim_metric_navhard/{stem}.json
following the unified per-route schema.

In NavHard: agent_trajectory has one synthetic waypoint at (0,0,0,0).
Infractions are derived from EPDMS penalty columns in the summary row.
"""

import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent.parent
NAVHARD_EVAL_DIR = REPO_ROOT / "outputs" / "navhard_evaluations"
OUTPUT_DIR = REPO_ROOT / "data" / "alpasim_metric_navhard"

# EPDMS penalty columns (stage_one) → infraction description
# Values < 1.0 indicate the penalty was triggered for some tokens
PENALTY_TO_INFRACTION = {
    "no_at_fault_collisions": "Collided with another agent.",
    "drivable_area_compliance": "Drove outside drivable area.",
    "driving_direction_compliance": "Drove in wrong direction.",
    "traffic_light_compliance": "Ran red traffic light.",
}


def find_latest_csv(eval_dir: Path) -> Path | None:
    csvs = sorted(eval_dir.glob("*.csv"))
    return csvs[-1] if csvs else None


def parse_stem(stem: str) -> tuple[str, str]:
    """Return (agent_name, route_original_name) from submission stem."""
    agent, _, route = stem.partition("__")
    return agent, route


def extract_infractions(summary_row: dict) -> list[dict]:
    """Map EPDMS penalty averages < 1.0 to infraction entries.

    Uses stage_one values when available; falls back to stage_two.
    Each infraction type is included at most once.
    """
    infractions = []
    for col_base, description in PENALTY_TO_INFRACTION.items():
        triggered = False
        for stage in ("stage_one", "stage_two"):
            val = summary_row.get(f"{col_base}_{stage}", "").strip()
            if val:
                try:
                    if float(val) < 1.0:
                        triggered = True
                except ValueError:
                    pass
                break  # prefer stage_one; only fall back if empty
        if triggered:
            infractions.append({"description": description})
    return infractions


def read_summary_row(csv_path: Path, token_name: str) -> dict | None:
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("token") == token_name:
                return row
    return None


def convert(csv_path: Path, agent_name: str, route_original_name: str) -> dict:
    summary = read_summary_row(csv_path, "extended_pdm_score_combined")
    if summary is None:
        summary = read_summary_row(csv_path, "extended_pdm_score_stage_one")

    infractions = extract_infractions(summary) if summary is not None else []

    return {
        "route_original_name": route_original_name,
        "agent_name": agent_name,
        "agent_trajectory": [
            {
                "x": 0,
                "y": 0,
                "heading": 0,
                "timestamp": 0,
                "infractions": infractions,
            }
        ],
        "ground_truth_path": [],
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    converted = skipped = 0
    for eval_dir in sorted(NAVHARD_EVAL_DIR.iterdir()):
        if not eval_dir.is_dir():
            continue

        stem = eval_dir.name
        if "__" not in stem:
            print(f"  SKIP (no __): {stem}")
            skipped += 1
            continue

        csv_path = find_latest_csv(eval_dir)
        if csv_path is None:
            print(f"  SKIP (no CSV): {stem}")
            skipped += 1
            continue

        agent_name, route_original_name = parse_stem(stem)
        common = convert(csv_path, agent_name, route_original_name)

        out_path = OUTPUT_DIR / f"{stem}.json"
        out_path.write_text(json.dumps(common, indent=2))
        converted += 1

    print(f"\nDone: {converted} converted, {skipped} skipped.")


if __name__ == "__main__":
    main()
