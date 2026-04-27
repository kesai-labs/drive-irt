# Repository Structure

```
alpasim-metric/
├── alpasim_metric/                   # Main Python package (installed as alpasim_metric)
│   ├── __init__.py
│   ├── __main__.py
│   ├── alpasim_metric.py             # Entry point
│   ├── common/
│   │   ├── colors.py
│   │   ├── help.py
│   │   └── logging.py
│   ├── configs/
│   │   ├── config.yaml               # Hydra root config
│   │   ├── datasets/                 # Per-dataset Hydra configs
│   │   │   ├── navhard_leaderboard.yaml
│   │   │   └── synthetic.yaml
│   │   └── ranking_algorithms/       # Per-algorithm Hydra configs
│   │       ├── avg_epdms.yaml
│   │       ├── 1pl_irt.yaml
│   │       ├── 2pl_irt.yaml
│   │       └── beta3_irt.yaml
│   ├── datasets/                     # Dataset abstraction + concrete datasets
│   │   ├── abstract_dataset.py       # Dataset ABC (response_matrix, subject_ids, task_ids, metas_dict)
│   │   ├── navhard_leaderboard/      # NavHard leaderboard scores + submission metadata
│   │   │   ├── __init__.py
│   │   │   ├── dataset.py            # NavHardLeaderboard(Dataset)
│   │   │   └── help.py
│   │   └── synthetic/                # Synthetic toy dataset (reserved)
│   │       └── __init__.py
│   └── ranking_algorithms/
│       ├── abstract_ranking_algorithm.py
│       ├── avg_epdms.py
│       ├── beta3_irt.py
│       ├── one_pl_irt.py
│       └── two_pl_irt.py
│
├── notebooks/                        # Analysis Jupyter notebooks
│   └── 01_1pl_ranking_reliability_navhard.ipynb
│
├── report/                           # Jupyter Book research report
│   ├── index.md
│   ├── conf.py
│   ├── Makefile
│   ├── references.bib
│   ├── requirements.txt
│   ├── _static/
│   │   └── custom.css
│   ├── _build/                       # Built HTML output (gitignored)
│   ├── preliminary/                  # Background chapters
│   │   ├── index.md
│   │   ├── 01_motivation.md
│   │   ├── 02_efficient_evaluation.md
│   │   ├── 03_ranking.md
│   │   └── 04_irt.md
│   └── experiments/                  # Experiment write-ups
│       ├── index.md
│       └── 01_1pl_ranking_reliability_navhard/
│           ├── index.md
│           └── cell_*.png            # Exported figures from the notebook
│
├── tests/
│   ├── __init__.py
│   └── test_navhard_leaderboard.py
│
├── 3rd_party/
│   ├── beta3_IRT/                    # Beta3-IRT reference implementation (git submodule)
│   ├── navhard/                      # NavHard dataset (git submodule, step 3 only)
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
│   ├── navhard_metas/                # Committed mirror of navhard metadata (read by the library)
│   │   ├── teams.json                # Synced from 3rd_party/navhard/teams.json
│   │   └── submission_info/          # Synced from 3rd_party/navhard/submission_info/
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
│   ├── main.sh                       # Shell bootstrap, source in ~/.bashrc
│   ├── submit_all_navhard_evaluations.sh  # Submits all navhard pkl submissions for local evaluation
│   ├── sync_navhard_metas.sh         # Refresh 3rd_party/navhard_metas/ from the navhard submodule
│   └── hotkeys/                      # Numbered shell scripts (symlinked to repo root)
│
├── outputs/                          # All outputs (gitignored)
│   ├── navhard_evaluations/          # Per-submission EPDMS results (from run_pdm_score_from_submission_per_route.py)
│   │   └── {team_id}-{hash}__{route_id}/
│   │       ├── {timestamp}.csv       # EPDMS scores per token + 3 summary rows
│   │       ├── {timestamp}_per_scene.csv  # Per-scene EPDMS breakdown
│   │       ├── code/hydra/           # Hydra config snapshot for this eval run
│   │       ├── run_pdm_score_from_submission_per_route.log
│   │       ├── log.txt
│   │       ├── local_eval.out
│   │       └── local_eval.err
│   ├── ranking/                      # Ranking algorithm outputs (Hydra single runs)
│   │   ├── avg_epdms/{timestamp}/
│   │   │   ├── ranking.csv           # Final team rankings
│   │   │   └── __main__.log
│   │   └── beta3_irt/{timestamp}/
│   │       ├── ranking.csv           # Final team rankings
│   │       ├── item_params.csv       # Fitted IRT item (route) parameters
│   │       ├── loss.txt              # Training loss
│   │       └── __main__.log
│   └── multirun/                     # Hydra multirun sweep outputs
│       └── {timestamp}/
│           ├── multirun.yaml         # Sweep config
│           └── {0,1,2,...}/          # One subdir per sweep point
│               ├── ranking.csv
│               ├── item_params.csv
│               ├── loss.txt
│               └── __main__.log
│
├── .claude/                          # Claude Code configuration
│   ├── CLAUDE.md                     # Claude coding instructions
│   ├── docs/                         # Project documentation (referenced by CLAUDE.md)
│   │   ├── mission.md
│   │   ├── navsim.md
│   │   ├── project_structure.md      # This file
│   │   ├── python_rules.md
│   │   ├── jupyter_notebook_rules.md
│   │   ├── plotting.md
│   │   └── writing_style.md
│   └── skills/
│       └── create_report/            # Skill for authoring reports in report/
│           ├── SKILL.md
│           └── export_notebook_figures.py
│
├── .github/
│   └── workflows/
│       └── docs.yml                  # Builds and publishes report/ (Jupyter Book)
│
├── README.md                         # Setup instructions
├── pyproject.toml                    # Package build + dependency spec
├── uv.lock                           # uv-managed locked dependencies
├── .pre-commit-config.yaml
└── .gitmodules
```
