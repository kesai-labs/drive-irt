# Repository Structure

```
alpasim-metric/
├── alpasim_metric/                   # Main Python package (installed as alpasim_metric)
│   ├── __init__.py
│   ├── __main__.py
│   ├── alpasim_metric.py             # Entry point
│   ├── common/
│   │   └── logging.py
│   ├── configs/
│   │   ├── config.yaml               # Hydra root config
│   │   └── ranking_algorithm/        # Per-algorithm Hydra configs
│   │       ├── avg_epdms.yaml
│   │       ├── beta3_irt.yaml
│   │       └── 2pl_irt.yaml
│   └── ranking_algorithms/
│       ├── abstract_ranking_algorithm.py
│       ├── avg_epdms.py
│       ├── beta3_irt.py
│       └── two_pl_irt.py
│
├── notebooks/                        # Analysis Jupyter notebooks
│   ├── compare_difficulty.ipynb
│   ├── compare_ranking.ipynb
│   ├── correlation_prediction_previous_and_current.ipynb
│   ├── correlation_scoring_previous_and_current.ipynb
│   ├── route_difficulty_ranking.ipynb
│   ├── success_rate.ipynb
│   ├── threshold_robustness.ipynb
│   └── threshold_sweep.ipynb
│
├── data/
│   └── navhard/                      # NavHard dataset (git submodule)
│       ├── submissions/              # Per-team/route predictions: {team_id}-{hash}__{route_id}.pkl
│       ├── submission_info/          # Aggregated EPDMS scores per team: {team_id}.json
│       ├── submission_error/         # Routes that failed evaluation: {team_id}-{hash}__{route_id}.json
│       ├── navhard_two_stage.yaml    # Split definition for navhard_two_stage
│       ├── metric_cache_navhard_two_stage_4s.zip  # Pre-built metric cache (zipped)
│       ├── maps.zip                  # nuPlan maps (zipped)
│       ├── metric.py                 # Official NavHard evaluation metric
│       ├── solution.csv              # Ground-truth leaderboard scores
│       ├── teams.json / user_team.json
│       └── conf.json
│
├── 3rd_party/
│   └── navsim_workspace/
│       ├── navsim/                   # NavSim evaluation framework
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
│   ├── main.sh                       # Shell bootstrap — source in ~/.bashrc
│   ├── convert_notebooks.sh          # Convert .ipynb to .py for version control
│   ├── submit_all_navhard_evaluations.sh  # Submits all navhard pkl submissions for local evaluation
│   ├── visualize_gt_token.py         # Ground-truth BEV visualization
│   ├── visualize_pred_token.py       # Prediction BEV visualization
│   ├── visualize_thumbnails.py       # Front-camera thumbnail extraction
│   └── hotkeys/                      # Numbered shell scripts (symlinked to repo root)
│
├── outputs/                          # All outputs (gitignored)
│   ├── navhard_evaluations/          # Per-submission EPDMS results
│   │   └── {submission_stem}/
│   │       ├── {timestamp}.csv       # EPDMS scores per token + 3 summary rows
│   │       ├── local_eval.out
│   │       └── local_eval.err
│   ├── ranking/                      # Ranking algorithm outputs
│   │   ├── avg_epdms/{timestamp}/
│   │   └── beta3_irt/{timestamp}/
│   ├── multirun/                     # Hydra multirun sweep outputs
│   ├── gt_visualizations/            # Ground-truth BEV videos: {token}.mp4
│   ├── pred_visualizations/          # Prediction BEV videos per submission
│   │   └── {submission_stem}/
│   └── thumbnails_front_camera/      # Front-camera thumbnail images
│
├── docs/                             # Project documentation
│   ├── mission.md
│   ├── navsim.md
│   └── project_structure.md          # This file
│
├── CLAUDE.md                         # Claude coding instructions
├── README.md                         # Setup instructions
├── environment.yaml                  # Conda env spec for alpasim_metric
├── requirements.txt                  # Pip dependencies for alpasim_metric
├── pyproject.toml                    # Package build config
├── .pre-commit-config.yaml
└── .gitmodules
```
