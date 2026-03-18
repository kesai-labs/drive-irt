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
│       │   ├── scripts/evaluation/   # run_metric_caching.sh and other eval scripts
│       │   └── download/             # Data download scripts (maps, splits, etc.)
│       ├── dataset/                  # Runtime data (gitignored)
│       │   ├── maps/                 # nuPlan HD maps
│       │   ├── navhard_two_stage/
│       │   │   └── synthetic_scene_pickles/*.pkl   # 18 route scene files
│       │   └── navsim_logs/          # Symlink: test → navhard_two_stage
│       └── exp/
│           └── metric_cache/         # Cached EPDMS features (77 entries, ~5 912 features)
│
├── scripts/
│   ├── evaluation/                   # Slurm evaluation scripts
│   │   ├── eval_navhard_submission.sbatch        # Parametrized sbatch job
│   │   └── submit_all_navhard_evaluations.sh     # Mass submission launcher
│   ├── hotkeys/                      # Numbered shell scripts (symlinked to repo root)
│   └── main.sh                       # Shell bootstrap — source in ~/.bashrc
│
├── outputs/
│   └── navhard_evaluations/          # Per-submission results (gitignored)
│       └── {submission_stem}/
│           ├── {timestamp}.csv       # EPDMS scores
│           ├── slurm_{job_id}.out
│           └── slurm_{job_id}.err
│
├── environment.yaml                  # Conda env spec for alpasim_metric
├── requirements.txt                  # Pip dependencies for alpasim_metric
├── pyproject.toml                    # Package build config
└── CLAUDE.md                         # AI assistant context / project notes
```

---

## Setup

### Environments

| Conda env               | Python | Purpose                                      |
|-------------------------|--------|----------------------------------------------|
| `alpasim_metric`        | 3.10   | Main metric development (this repo)          |
| `alpasim_metric_navsim` | 3.9    | NavSim evaluation — route-wise EPDMS scoring |

### 1. Shell bootstrap

`scripts/main.sh` is a project shell bootstrap: it extends `PATH` with `scripts/hotkeys/` so all numbered hotkey scripts are callable by name from anywhere, and defines git aliases (`commit`, `push`, `pull`, `status`, ...).

Add to your `~/.bashrc`:

```bash
export ALPASIM_METRIC_PROJECT_ROOT="$HOME/Desktop/code/alpasim-metric"
source "$ALPASIM_METRIC_PROJECT_ROOT/scripts/main.sh"
```

Then reload:

```bash
source ~/.bashrc
```

Optionally symlink the hotkeys to the repo root (lets you run `./01_setup_hotkeys.sh` style):

```bash
bash scripts/hotkeys/01_setup_hotkeys.sh
```

### 2. Clone and initialize submodules

```bash
git clone <repo-url> alpasim-metric
cd alpasim-metric
git submodule update --init --recursive
```

### 3. Main environment (`alpasim_metric`)

```bash
conda env create -f environment.yaml
conda activate alpasim_metric
pip install -e .
```

### 4. NavSim environment (`alpasim_metric_navsim`)

```bash
conda env create -n alpasim_metric_navsim \
    -f 3rd_party/navsim_workspace/navsim/environment.yml
conda activate alpasim_metric_navsim
pip install -e 3rd_party/navsim_workspace/navsim/
```

### 5. Environment variables

Add to your `~/.bashrc` (adjust `ALPASIM_METRIC_PROJECT_ROOT` to your checkout path):

```bash
export ALPASIM_METRIC_PROJECT_ROOT="$HOME/Desktop/code/alpasim-metric"

export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset/maps"
export NAVSIM_EXP_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/exp"
export NAVSIM_DEVKIT_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/navsim"
export OPENSCENE_DATA_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset"
```

```bash
source ~/.bashrc
```

### 6. Download nuPlan maps

> Check the [nuPlan LICENSE](https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/LICENSE) before downloading.

```bash
mkdir -p 3rd_party/navsim_workspace/dataset/maps
cd 3rd_party/navsim_workspace/dataset/maps
wget https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip
unzip nuplan-maps-v1.1.zip && rm nuplan-maps-v1.1.zip
cd ../../../..
```

If you already have a nuPlan maps installation, symlink instead:

```bash
ln -s /path/to/existing/maps 3rd_party/navsim_workspace/dataset/maps
```

### 7. Download navsim_logs (test split)

```bash
mkdir -p 3rd_party/navsim_workspace/dataset/navsim_logs
cd 3rd_party/navsim_workspace/dataset/navsim_logs
wget https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_test.tgz
tar -xzf openscene_metadata_test.tgz && rm openscene_metadata_test.tgz
mv openscene-v1.1/meta_datas test
rm -r openscene-v1.1
cd ../../../..
```

> `navsim_logs/test` must contain timestamp-named files like `2021.05.25.14.16.10_veh-35_01100_01664.pkl`.

### 8. Download navhard_two_stage scene pickles

```bash
mkdir -p 3rd_party/navsim_workspace/dataset/navhard_two_stage
cd 3rd_party/navsim_workspace/dataset/navhard_two_stage
wget https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim-v2/navsim_v2.2_navhard_two_stage_scene_pickles.tar.gz
tar -xzf navsim_v2.2_navhard_two_stage_scene_pickles.tar.gz
rm navsim_v2.2_navhard_two_stage_scene_pickles.tar.gz
mv navhard_two_stage/* . && rmdir navhard_two_stage
cd ../../../..
```

Then create the symlink expected by NavSim's split loader:

```bash
ln -s \
    "$(pwd)/3rd_party/navsim_workspace/dataset/navhard_two_stage" \
    "$(pwd)/3rd_party/navsim_workspace/dataset/navsim_logs/test"
```

### 9. Cache EPDMS metrics

Run once before any evaluation. Caches map-based sub-metrics for each scene.

```bash
conda activate alpasim_metric_navsim

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py \
    train_test_split=navhard_two_stage \
    metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache
```

Expected: `Completed dataset caching! All 5912 features and targets were cached successfully.`

### 10. Verify

```bash
conda activate alpasim_metric_navsim
python -c "import navsim; print('navsim OK')"
ls $NUPLAN_MAPS_ROOT/nuplan-maps-v1.0/
ls $OPENSCENE_DATA_ROOT/navsim_logs/test/ | head -3
ls $NAVSIM_EXP_ROOT/metric_cache/
```

---

## Common Data Format

The unified per-route format used by both benchmarks:

```
data/<benchmark>/<model_name>/<route_id>.json
```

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

| Field                 | Type   | Description |
| --------------------- | ------ | ----------- |
| `route_original_name` | string | Original route identifier from the benchmark |
| `number_collisions`   | int    | Number of collisions on this route |
| `agent_trajectory`    | array  | Spatio-temporal waypoints in world frame: `(x, y, heading, timestamp)`. Only available for Bench2Drive. |
| `ground_truth_path`   | array  | Ground truth path at 1 m resolution `(x, y)` in world frame. Only available for Bench2Drive. |

See `data/common_format_example/` for a concrete example.

---

## Tasks

### Evaluate All NavHard Submissions

Evaluate every submission `.pkl` in `data/navhard/submissions/` using NavSim EPDMS scoring on a Slurm cluster.

**Prerequisites:** Complete setup steps 1–8 above.

**Step 1 — Preview what will be submitted (dry-run, default):**

```bash
bash scripts/evaluation/submit_all_navhard_evaluations.sh
```

Prints sbatch commands without submitting. Skips submissions that already have a result CSV.

**Step 2 — Submit all jobs:**

```bash
bash scripts/evaluation/submit_all_navhard_evaluations.sh --no-dry-run
```

One Slurm job per `.pkl` file (`2080-galvani`, 2 CPUs, 16 GB, 1 h).

**Submit a single submission manually:**

```bash
sbatch \
    --output="outputs/navhard_evaluations/<stem>/slurm_%j.out" \
    --error="outputs/navhard_evaluations/<stem>/slurm_%j.err" \
    --export=ALL,SUBMISSION_FILE="$(pwd)/data/navhard/submissions/<name>.pkl" \
    scripts/evaluation/eval_navhard_submission.sbatch
```

**Monitor jobs:**

```bash
squeue -u $USER
```

**Output per submission:**

```
outputs/navhard_evaluations/{submission_stem}/
├── {timestamp}.csv       # EPDMS scores per token + 3 summary rows
├── slurm_{job_id}.out
└── slurm_{job_id}.err
```

The CSV contains per-token scores for all EPDMS sub-metrics (collision, drivable area, progress, TTC, lane-keeping, comfort) split by stage one / stage two, plus summary rows `extended_pdm_score_stage_one`, `extended_pdm_score_stage_two`, `extended_pdm_score_combined`.
