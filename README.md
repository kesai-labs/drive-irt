# AlpaSim Metric Development

Development of new metrics for the **AlpaSim leaderboard** using two benchmarks for tuning and validation:
- **NavHard**: NavSim challenge dataset — creating route-wise evaluation database from competition submissions
- **Bench2Drive**: CARLA-based benchmark (data deleted; will be added later)

## Repository Structure

```
alpasim-metric/
├── alpasim_metric/           # Main Python package (installed as alpasim_metric)
│
├── data/
│   ├── common_format_example/        # Example of the unified per-route JSON format
│   │   └── model1/route_001.json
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
│       ├── navsim/                   # NavSim fork (git submodule) — evaluation framework
│       │   ├── docs/install.md       # Setup guide for the navsim conda environment
│       │   ├── scripts/evaluation/   # run_metric_caching.sh and other eval scripts
│       │   └── download/             # Data download scripts (maps, splits, etc.)
│       ├── dataset/                  # Runtime data (gitignored)
│       │   ├── maps/                 # nuPlan HD maps (extracted from maps.zip)
│       │   ├── navhard_two_stage/    # Scene pickles for the navhard_two_stage split
│       │   │   └── synthetic_scene_pickles/*.pkl   # 18 route scene files
│       │   └── navsim_logs/          # Symlink: test → navhard_two_stage
│       └── exp/
│           └── metric_cache/         # Cached EPDMS features (77 entries, ~5 912 features)
│
├── scripts/
│   ├── hotkeys/                      # Shell scripts symlinked to repo root as hotkeys
│   └── main.sh                       # Entry point used by hotkey setup
│
├── environment.yaml                  # Conda environment spec for alpasim_metric
├── requirements.txt                  # Pip dependencies for alpasim_metric
├── pyproject.toml                    # Package build config (setuptools)
├── CLAUDE.md                         # AI assistant context / project notes
└── .pre-commit-config.yaml
```

## Environments

| Conda env              | Purpose                                      |
|------------------------|----------------------------------------------|
| `alpasim_metric`       | Main metric development (this repo)          |
| `alpasim_metric_navsim`| NavSim evaluation — route-wise EPDMS scoring |

See [3rd_party/navsim_workspace/navsim/docs/install.md](3rd_party/navsim_workspace/navsim/docs/install.md) for the full NavSim environment setup, data downloads, and metric cache instructions.

### Quick start — main environment

```bash
git submodule update --init --recursive
conda env create -f environment.yaml
conda activate alpasim_metric
pip install -e .
```

## Common Data Format

The unified format for both NavHard and Bench2Drive databases organizes data by model and route:

```
data/
└── <benchmark>/
    └── <model_name>/
        └── <route_id>.json
```

Each `<route_id>.json` contains:

```json
{
    "route_original_name": "<original route identifier>",
    "number_collisions": <int>,
    "agent_trajectory": [
        { "x": <float>, "y": <float>, "heading": <float>, "timestamp": <int> },
        ...
    ],
    "ground_truth_path": [
        { "x": <float>, "y": <float> },
        ...
    ]
}
```

| Field                 | Type   | Description                                                                                                                                                                                          |
| --------------------- | ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `route_original_name` | string | Original route identifier from the benchmark                                                                                                                                                         |
| `number_collisions`   | int    | Number of collisions on this route                                                                                                                                                                   |
| `agent_trajectory`    | array  | Spatio-temporal waypoints the agent moved along. Reference frame is world frame. Each entry: `(x, y, heading, timestamp)`. Only available for Bench2Drive — can be empty otherwise. |
| `ground_truth_path`   | array  | Ground truth spatial path with 1m resolution (`x, y`). Reference frame is world frame. Only available for Bench2Drive — can be empty otherwise.                                                                                      |

See `data/common_format_example/` for a concrete example.

## Tasks

### Evaluate All NavHard Submissions

Evaluate every submission `.pkl` in `data/navhard/submissions/` using NavSim EPDMS scoring on a Slurm cluster.

**Prerequisites:** Complete the NavSim environment setup first — see [3rd_party/navsim_workspace/navsim/docs/install.md](3rd_party/navsim_workspace/navsim/docs/install.md).

**Step 1 — Preview what will be submitted:**

```bash
bash scripts/evaluation/submit_all_navhard_evaluations.sh
```

The launcher defaults to dry-run mode (prints commands, submits nothing). Skips submissions that already have a result CSV.

**Step 2 — Submit all jobs:**

```bash
bash scripts/evaluation/submit_all_navhard_evaluations.sh --no-dry-run
```

This submits one Slurm job per `.pkl` file. Each job runs on `cpu-galvani` (8 CPUs, 32 GB, 1 h).

**Submit a single submission manually:**

```bash
sbatch --export=ALL,SUBMISSION_FILE="$(pwd)/data/navhard/submissions/<name>.pkl" \
       scripts/evaluation/eval_navhard_submission.sbatch
```

**Monitor jobs:**

```bash
squeue -u $USER
```

**Output layout:**

```
outputs/navhard_evaluations/
└── {team_id}-{hash}__{route_id}/
    └── {timestamp}.csv          # EPDMS scores per token + aggregated summary rows
```

Each CSV contains per-token scores for all EPDMS sub-metrics (collision, drivable area, progress, TTC, lane-keeping, comfort) split by stage one / stage two, plus three summary rows: `extended_pdm_score_stage_one`, `extended_pdm_score_stage_two`, `extended_pdm_score_combined`.

