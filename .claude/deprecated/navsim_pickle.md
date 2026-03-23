# NavSim source format (pickle)

NavHard submissions are `.pkl` files produced by `run_create_submission_pickle.py`. Each pickle is a dict:

| Key                        | Type                        | Description                                                                                              |
| -------------------------- | --------------------------- | -------------------------------------------------------------------------------------------------------- |
| `team_name`                | str                         | Self-reported model/run name (often encodes the model, e.g. `DiffusionDriveV2_MengJiaHeWan`)             |
| `authors`                  | str                         | Self-reported author names                                                                               |
| `email`                    | str                         | Contact email                                                                                            |
| `institution`              | str                         | Self-reported institution                                                                                |
| `country / region`         | str                         | Self-reported country                                                                                    |
| `first_stage_predictions`  | `[Dict[token, Trajectory]]` | Single-element list; dict maps scene token → predicted `Trajectory` for Stage 1 (real observations)      |
| `second_stage_predictions` | `[Dict[token, Trajectory]]` | Single-element list; dict maps scene token → predicted `Trajectory` for Stage 2 (synthetic observations) |

`Trajectory` is a navsim dataclass holding the 4-second predicted waypoints. There is **no explicit model name field** — teams encode it in `team_name`. Metadata fields are self-reported and sometimes left as placeholder strings (`MUST_SET`, empty).

The pickle filename encodes `{team_id}-{submission_hash}__{run_id}.pkl` where `team_id` is the UUID from `teams.json` and `run_id` is the UUID of the evaluation run (not a route — each pickle covers all tokens of the benchmark). The corresponding evaluation output directory in `outputs/navhard_evaluations/` uses the same naming pattern.

`team_name` inside the pickle is the best available human-readable identifier for a submission and should be used as `agent_name` in the common format JSON.
