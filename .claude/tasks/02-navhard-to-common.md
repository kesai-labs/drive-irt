# Overview

Coding task. Most scripting.

# Description

Evaluate All NavHard Submissions.

Script: `scripts/conversion/navhard_to_common.py`
Output: `data/alpasim_metric_navhard/{submission_id}.json` (61 files)

## Goals

Create a python script in `scripts/conversion` to convert all csv files `outputs/navhard_evaluations` to common format and store them in the sub-module.

Each json file should have human-readable name of the team or model that represents that file.

Each entry in `evaluation` of the json file corresponds to a route in the csv file. We exclude the summarization tokens of the csv file.

## Directory Structure

Eval dirs follow: `{team_uuid}-{git_hash}__{eval_uuid}`

- `team_uuid` — UUID of the team (e.g. `06a903da-0c97-43f5-90f1-11c51bc25844`)
- `git_hash` — 40-char commit hash of the submission code
- `eval_uuid` — UUID of the evaluation run (one run = one CSV)

Multiple `eval_uuid` dirs can belong to the same `team_uuid-git_hash` submission. They are **full re-runs** (identical tokens, identical scores) — not parallel chunks. The script uses only the latest CSV (by filename timestamp) and ignores the rest.

As of 2026-03-20: 92 eval dirs → 61 unique submissions → 61 JSONs. 20 dirs skipped (no CSV yet).

## Human-readable agent name

The `team_uuid-git_hash` is currently used as `agent_name` because the CSVs carry no team name. The source pickle (`navsim_pickle.md`) has a `team_name` field (e.g. `DiffusionDriveV2_MengJiaHeWan`) which is the true human-readable name. If a pickle→name mapping becomes available, substitute it for the UUID-based name in the JSON and filename.

## CSV → Common Format Mapping

| CSV                     | Common format                          |
| ----------------------- | -------------------------------------- |
| `token` (each data row) | `evaluation[i].route`                  |
| penalty cols `< 1.0`    | `evaluation[i].trajectory[0].infractions` |
| summary rows (3 at end) | excluded                               |
| `valid == False` rows   | excluded                               |

Infractions are mapped from per-token penalty columns (stage_one preferred, stage_two fallback):

| CSV column base                | Infraction description           |
| ------------------------------ | -------------------------------- |
| `no_at_fault_collisions`       | `"Collided with another agent."` |
| `drivable_area_compliance`     | `"Drove outside drivable area."` |
| `driving_direction_compliance` | `"Drove in wrong direction."`    |
| `traffic_light_compliance`     | `"Ran red traffic light."`       |

`agent_trajectory` has exactly one dummy waypoint `{x:0, y:0, heading:0, timestamp:0}` per token (NavHard has no trajectory data). `ground_truth_path` is always empty.

## Summary tokens to exclude

```
extended_pdm_score_stage_one
extended_pdm_score_stage_two
extended_pdm_score_combined
```
