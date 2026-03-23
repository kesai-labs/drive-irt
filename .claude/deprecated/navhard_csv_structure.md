# NavHard Evaluation CSV Structure

Each directory under `outputs/navhard_evaluations/{team_id}-{hash}__{run_id}/` contains a timestamped CSV produced by the NavSim EPDMS evaluator.

The `run_id` is a UUID identifying one evaluation run — **not** a route. Each CSV contains scores for all ~5 912 tokens (scenes) in the NavHard benchmark. Multiple directories with the same `{team_id}-{hash}` prefix are independent re-runs of the same submission and contain identical tokens with identical scores; only one should be used.

## Columns

### Index columns

| Column      | Description                                                     |
| ----------- | --------------------------------------------------------------- |
| *(unnamed)* | Integer row index                                               |
| `token`     | 16-char hex scene identifier (or summary row label — see below) |
| `valid`     | Whether the scene was successfully evaluated                    |

### Stage 1 sub-scores (real-world observations, 450 tokens)

| Column                                     | Short | Range       | Type         |
| ------------------------------------------ | ----- | ----------- | ------------ |
| `no_at_fault_collisions_stage_one`         | NC    | {0, 0.5, 1} | penalty      |
| `drivable_area_compliance_stage_one`       | DAC   | {0, 1}      | penalty      |
| `driving_direction_compliance_stage_one`   | DDC   | {0, 0.5, 1} | penalty      |
| `traffic_light_compliance_stage_one`       | TLC   | {0, 1}      | penalty      |
| `ego_progress_stage_one`                   | EP    | [0, 1]      | weighted avg |
| `time_to_collision_within_bound_stage_one` | TTC   | {0, 1}      | weighted avg |
| `lane_keeping_stage_one`                   | LK    | {0, 1}      | weighted avg |
| `history_comfort_stage_one`                | HC    | {0, 1}      | weighted avg |
| `two_frame_extended_comfort_stage_one`     | EC    | {0, 1}      | weighted avg |

### Stage 2 sub-scores (synthetic 3DGS observations, ~5 462 tokens)

Same 9 columns with `_stage_two` suffix. Empty for stage-1-only tokens.

### `score`

Per-token combined EPDMS score: `s1 × s2` (or just `s1` when no stage-2 data exists).

## Summary rows

The last 3 rows use the `token` column as a label instead of a scene token:

| `token` value                  | Content                                                    |
| ------------------------------ | ---------------------------------------------------------- |
| `extended_pdm_score_stage_one` | Mean of stage-1 sub-scores across all tokens               |
| `extended_pdm_score_stage_two` | Mean of stage-2 sub-scores across all tokens               |
| `extended_pdm_score_combined`  | Overall leaderboard score (product of the two stage means) |

The `score` column of `extended_pdm_score_combined` is the single number used to rank a submission.
