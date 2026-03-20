# AlpaSim Metric Development

Development of new metrics for the **AlpaSim leaderboard** using two benchmarks for tuning and validation:
- **NavHard**: NavSim challenge dataset — creating route-wise evaluation database from competition submissions
- **Bench2Drive**: CARLA-based benchmark (data deleted; will be added later)

The metric should follow the ELO principle where:
- Each model is evaluated against each route
- Score of each model on one route depends on how well other models score on that route
- Final leaderboard is an aggregation of that model

## Repository Structure

```
alpasim-metric/
├── alpasim_metric/                   # Main Python package (installed as alpasim_metric) — currently empty
│
├── data/
│   ├── navhard/                      # NavHard dataset (git submodule)
│   │   ├── submissions/              # Per-team/route predictions: {team_id}-{hash}__{route_id}.pkl
│   │   ├── submission_info/          # Aggregated EPDMS scores per team: {team_id}.json
│   │   ├── submission_error/         # Routes that failed evaluation: {team_id}-{hash}__{route_id}.json
│   │   ├── navhard_two_stage.yaml    # Split definition for navhard_two_stage
│   │   ├── metric_cache_navhard_two_stage_4s.zip  # Pre-built metric cache (zipped)
│   │   ├── maps.zip                  # nuPlan maps (zipped)
│   │   ├── metric.py                 # Official NavHard evaluation metric
│   │   ├── solution.csv              # Ground-truth leaderboard scores
│   │   ├── teams.json / user_team.json
│   │   └── conf.json
│   └── alpasim_metric_b2d/           # Bench2Drive data (git submodule)
│
├── 3rd_party/
│   └── navsim_workspace/
│       ├── navsim/                   # NavSim fork (git submodule) — evaluation framework
│       │   ├── scripts/evaluation/   # run_metric_caching.sh and other eval scripts
│       │   └── download/             # Data download scripts (maps, splits, etc.)
│       ├── dataset/                  # Runtime data (gitignored)
│       │   ├── maps/                 # nuPlan HD maps
│       │   ├── navhard_two_stage/
│       │   │   └── synthetic_scene_pickles/*.pkl   # 18 route scene files
│       │   └── navsim_logs/          # Symlink: test → navhard_two_stage
│       └── exp/
│           └── metric_cache_navhard_two_stage/    # Cached EPDMS features (~5 912 features)
│
├── scripts/
│   ├── evaluation/
│   │   └── submit_all_navhard_evaluations.sh     # Submits all navhard pkl submissions for local evaluation
│   ├── hotkeys/                      # Numbered shell scripts (symlinked to repo root)
│   └── main.sh                       # Shell bootstrap — source in ~/.bashrc
│
├── outputs/
│   └── navhard_evaluations/          # Per-submission results (gitignored)
│       └── {submission_stem}/
│           ├── {timestamp}.csv       # EPDMS scores per token + 3 summary rows
│           ├── local_eval.out
│           └── local_eval.err
│
├── .claude/
│   ├── CLAUDE.md                     # This file
│   ├── skills/                       # Claude skill definitions
│   └── tasks/                        # Task tracking docs
│
├── environment.yaml                  # Conda env spec for alpasim_metric
├── requirements.txt                  # Pip dependencies for alpasim_metric
└── pyproject.toml                    # Package build config
```

## NAVSIMv2 Metrics

Evaluation runs in **two stages** (pseudo-simulation). The AV predicts a 4-second trajectory from sensor inputs + driving command (left/straight/right). Each stage scores that trajectory with EPDMS, then the two stage scores are multiplied for the final combined score.

**Stage 1 — real observations.** The predicted trajectory is executed via a kinematic bicycle model + LQR controller at 10 Hz on the original real-world scene. Background vehicles react to the ego using IDM (reactive traffic). Produces score `s1` and an endpoint `x̂`.

**Stage 2 — synthetic observations.** The agent is re-evaluated on pre-rendered synthetic viewpoints generated with 3D Gaussian Splatting (modified MTGS) *before* evaluation begins. Start points are sampled around the expert's observed 4-second endpoint: laterally every 0.5 m up to ±2 m, longitudinally every 5 m (spanning min stopping to max reachable distance at ±4 m/s²). Each Stage 2 score `sᵢ₂` is weighted by Gaussian proximity to `x̂` with σ²=0.1, giving aggregated score `s2`. Scenes with fewer than 5 valid synthetic observations are discarded.

**Combined score:** `s_combined = s1 × s2`

The navhard leaderboard uses 450 Stage 1 and 5 462 Stage 2 observations.

---

The metric is **EPDMS** (Extended Predictive Driver Model Score): `score = penalty_terms × weighted_average_terms`

Penalty terms (`Mpen`) — multiplicative, a zero in any kills the score:

| CSV column                     | Short name | Range       | Description                             |
| ------------------------------ | ---------- | ----------- | --------------------------------------- |
| `no_at_fault_collisions`       | NC         | {0, 0.5, 1} | No at-fault collision with other agents |
| `drivable_area_compliance`     | DAC        | {0, 1}      | Ego stays within drivable area          |
| `driving_direction_compliance` | DDC        | {0, 0.5, 1} | Ego drives in the correct direction     |
| `traffic_light_compliance`     | TLC        | {0, 1}      | Ego respects traffic lights             |

Weighted average terms (`Mavg`):

| CSV column                       | Short name | Weight | Range  | Description                             |
| -------------------------------- | ---------- | ------ | ------ | --------------------------------------- |
| `ego_progress`                   | EP         | 5      | [0, 1] | Progress toward goal relative to expert |
| `time_to_collision_within_bound` | TTC        | 5      | {0, 1} | Time-to-collision stays above threshold |
| `lane_keeping`                   | LK         | 2      | {0, 1} | Ego stays within lane boundaries        |
| `history_comfort`                | HC         | 2      | {0, 1} | Smooth acceleration/jerk over history   |
| `two_frame_extended_comfort`     | EC         | 2      | {0, 1} | Comfort over extended two-frame window  |

Each subscore appears twice in the CSV, suffixed `_stage_one` and `_stage_two`. The three summary rows at the bottom of the CSV are `extended_pdm_score_stage_one`, `extended_pdm_score_stage_two`, and `extended_pdm_score_combined` (product of the two stages).

## Bench2Drive Metrics

Bench2Drive is a **closed-loop** benchmark in CARLA with 220 short routes (~150 m each), covering 44 interactive scenarios × 5 route variants (different towns/weathers). Routes are short by design to reduce variance from the exponential infraction penalty. Results are reported both overall and broken down by 5 driving skills: **Merging, Overtaking, Emergency Brake, Give Way, Traffic Sign**.

Four metrics are reported:

**Driving Score (DS)** — primary metric, follows CARLA Leaderboard v2:
```
DS = (1/n) Σ RouteCompletion_i × Π penalty_j
```
Infraction penalties (multiplicative, applied every occurrence):

| Infraction                       | Penalty                         |
| -------------------------------- | ------------------------------- |
| Pedestrian collision             | 0.50                            |
| Vehicle collision                | 0.60                            |
| Other collision                  | 0.65                            |
| Running red light                | 0.70                            |
| Scenario timeout (>4 min)        | 0.70                            |
| Too slow vs. surrounding traffic | 0.70                            |
| No give way to emergency vehicle | 0.70                            |
| Off-road                         | not counted in route completion |
| Route deviation >30 m            | immediate shutdown              |
| Agent blocked >180 s             | immediate shutdown              |
| Route timeout                    | immediate shutdown              |

**Success Rate (SR)** — fraction of routes completed without any infraction:
```
SR = n_success / n_total
```

**Driving Efficiency** — average speed relative to surrounding vehicles, checked every 5% of route (20 checkpoints per route, excluded from DS):
```
Efficiency = avg(ego_speed / avg_speed_of_nearby_vehicles)
```
Values >100% mean the ego is faster than traffic. Routes where the ego fails the first 5% checkpoint are excluded.

**Comfortness (Smoothness)** — fraction of 20-frame trajectory segments where all kinematic variables stay within nuPlan expert bounds:

| Variable                   | Expert bound         |
| -------------------------- | -------------------- |
| Longitudinal acceleration  | [-4.05, 2.40] m/s²   |
| Lateral acceleration (abs) | [-4.89, 4.89] m/s²   |
| Yaw rate                   | [-0.95, 0.95] rad/s  |
| Yaw acceleration           | [-1.93, 1.93] rad/s² |
| Longitudinal jerk          | [-4.13, 4.13] m/s³   |
| Jerk magnitude             | [-8.37, 8.37] m/s³   |

A segment is smooth only if all variables are within bounds. Blocked segments (speed <0.1 for >60 s) are counted as smooth.

## Common Data Format

The unified per-route format used by both benchmarks

```json
{
  "route_original_name": "example_name",
  "agent_trajectory": [
    {
      "x": 0,
      "y": 0,
      "heading": 0,
      "timestamp": 0,
      "infractions": [
        {
          "description": "Collided with another agent."
        }
      ]
    },
    {
      "x": 1,
      "y": 1,
      "heading": 0,
      "timestamp": 1,
      "infractions": [
        {
          "description": "Collided with another agent."
        }
      ]
    }
  ],
  "ground_truth_path": [
    { "x": 0, "y": 0 },
    { "x": 1, "y": 1 }
  ]
}
```

In NAVSIM:
- the `agent_trajectory` has only one item with `x=y=heading=timestamp=0`. The list of infractions should be the infractions get from the csv. 
- the `ground_truth_path` will be empty.

## Tasks

Each task with be stored in `.claude/tasks` individually. Solve it when prompted to, use the markdown file as memory if needed. Each task should be solved in 3 steps

1. Observe: see which files there are, look at repo structure, look which tools we have.
2. Plan: plan step for step what is needed
3. Execute: execute the plan