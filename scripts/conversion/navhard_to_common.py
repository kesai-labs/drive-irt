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
import re
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent.parent
NAVHARD_EVAL_DIR = REPO_ROOT / "outputs" / "navhard_evaluations"
OUTPUT_DIR = REPO_ROOT / "data" / "alpasim_metric_navhard"
NAVHARD_DATA_DIR = REPO_ROOT / "data" / "navhard"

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


def load_team_names() -> dict[str, str]:
    """Return {team_uuid: team_name} with HTML tags stripped."""
    path = NAVHARD_DATA_DIR / "teams.json"
    teams = json.loads(path.read_text())
    def clean(name: str) -> str:
        name = re.sub(r"<[^>]+>", "", name)       # strip HTML tags
        name = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", name)  # [text](url) -> text
        name = re.sub(r"\*+([^*]+)\*+", r"\1", name)          # **bold** -> text
        return name.strip()

    return {uuid: clean(t["name"]) for uuid, t in teams.items()}


def load_model_names() -> dict[str, str]:
    """Return {git_hash: submission_repo} from submission_info files."""
    mapping = {}
    for f in (NAVHARD_DATA_DIR / "submission_info").iterdir():
        data = json.loads(f.read_text())
        for s in data["submissions"]:
            git_hash = s["submission_id"].split("__")[0]
            mapping[git_hash] = s["submission_repo"]
    return mapping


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


def read_csv(csv_path: Path) -> tuple[list[dict], float | None]:
    """Read a CSV and return (evaluation entries, avg_score).

    avg_score is taken from the extended_pdm_score_combined summary row.
    Valid token rows (excluding summary rows and invalid rows) become entries.
    """
    entries = []
    avg_score = None
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            token = row.get("token", "").strip()
            if token == "extended_pdm_score_combined":
                try:
                    avg_score = float(row["score"])
                except (KeyError, ValueError):
                    pass
                continue
            if token in SUMMARY_TOKENS:
                continue
            if row.get("valid", "").strip().lower() == "false":
                continue
            try:
                route_score = float(row["score"])
            except (KeyError, ValueError):
                route_score = None
            entries.append({
                "route": token,
                "score": route_score,
                "trajectory": [
                    {"pose": [0, 0, 0], "infractions": extract_infractions(row)}
                ],
                "gt_path": [],
            })
    return entries, avg_score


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

    team_names = load_team_names()
    model_names = load_model_names()

    converted = 0
    for submission_id, csv_path in sorted(submission_csv.items()):
        # submission_id = "{team_uuid}-{git_hash}" where team_uuid is 36 chars
        team_uuid = submission_id[:36]
        git_hash = submission_id[37:]

        evaluation, avg_score = read_csv(csv_path)

        payload = {
            "agent_name": submission_id,
            "team_name": team_names.get(team_uuid, team_uuid),
            "model_name": model_names.get(git_hash, git_hash),
            "avg_score": avg_score,
            "evaluation": evaluation,
        }

        out_path = OUTPUT_DIR / f"{submission_id}.json"
        out_path.write_text(json.dumps(payload, separators=(",", ":")))
        converted += 1

    print(f"\nDone: {converted} submissions converted, {skipped} skipped.")


if __name__ == "__main__":
    main()
