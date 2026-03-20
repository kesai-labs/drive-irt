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

## Common Data Format

The unified per-route format used by both benchmarks

```json
{
  "route_original_name": "example_name",
  "number_collisions": 1,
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