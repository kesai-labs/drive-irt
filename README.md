## 1. Table of Content

- [Table of Content](#table-of-content)
- [Setup Repository](#setup-repository)
  - [Conda Environment](#conda-environment)
  - [Setup NAVSIM](#setup-navsim)
    - [Download data](#download-data)
    - [Evaluate submissions](#evaluate-submissions)
      - [Cache EPDMS metrics](#cache-epdms-metrics)
      - [Evaluate route-wise NavHard data](#evaluate-route-wise-navhard-data)
    - [Visualize NAVSIM Data](#visualize-navsim-data)


## 2. Setup Repository

```bash
git clone git@github.com:ln2697/alpasim-metric.git alpasim-metric
cd alpasim-metric
git submodule update --init --recursive
```

Source the hook in `~/.bashrc`:

```bash
echo 'source '"$(pwd)"'/scripts/main.sh' >> ~/.bashrc
```

### 2.1. Conda Environment

Runtime and dev dependencies are declared entirely in `pyproject.toml`. We use Miniconda for Python + system tools, then `uv` for Python dependency management.

```bash
# Optional: accept conda terms
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# Create conda environment
conda create -n alpasim_metric python=3.10 -y
conda activate alpasim_metric

# Install system tools
conda install -c conda-forge parallel tree zip unzip git-lfs uv

# Configure uv to use the active conda env as its virtualenv
mkdir -p $CONDA_PREFIX/etc/conda/activate.d $CONDA_PREFIX/etc/conda/deactivate.d
echo 'export VIRTUAL_ENV=$CONDA_PREFIX' > $CONDA_PREFIX/etc/conda/activate.d/uv.sh
echo 'unset VIRTUAL_ENV'                > $CONDA_PREFIX/etc/conda/deactivate.d/uv.sh

# Reactivate so the export takes effect
conda activate alpasim_metric

# Install Python dependencies (runtime + dev + report)
uv sync --active --extra dev --extra report

# Optional: activate git hooks
pre-commit install
```

uv Cheatsheet

```bash
uv add --active <pkg>                  # Add a runtime dependency
uv add --active --optional dev <pkg>   # Add a dev dependency
uv sync --active --extra dev           # Re-install from pyproject.toml + uv.lock
uv lock                                # Refresh the lock file
```

### 2.2. Setup NAVSIM

This step can be skipped if you do not need to work with NAVSIM data.

#### 2.2.1. Download data

Download NavSim's required splits

```bash
mkdir -p 3rd_party/navsim_workspace/dataset/
cd 3rd_party/navsim_workspace/dataset/
bash 3rd_party/navsim_workspace/navsim/download/download_maps.sh
bash 3rd_party/navsim_workspace/navsim/download/download_test_parallel.sh
bash 3rd_party/navsim_workspace/navsim/download/download_navhard_two_stage.sh
```

And restructure the structure

```bash
mkdir -p 3rd_party/navsim_workspace/dataset/navsim_logs/

mv 3rd_party/navsim_workspace/dataset/test_navsim_logs/test \
   3rd_party/navsim_workspace/dataset/navsim_logs/test

mkdir -p 3rd_party/navsim_workspace/dataset/sensor_blobs/

mv 3rd_party/navsim_workspace/dataset/test_sensor_blobs/test \
   3rd_party/navsim_workspace/dataset/sensor_blobs/test

rm -r 3rd_party/navsim_workspace/dataset/test_sensor_blobs
rm -r 3rd_party/navsim_workspace/dataset/test_navsim_logs
```

#### 2.2.2. Evaluate submissions

This step can be skipped, the evaluations are already stored in `outputs/navhard_evaluations`.

##### 2.2.2.1. Cache EPDMS metrics

Run once before any evaluation. Caches map-based sub-metrics for each scene.

```bash
bash 3rd_party/navsim_workspace/navsim/scripts/evaluation/run_metric_caching_navhard_two_stage.sh
```

Expected: `Completed dataset caching! All 5912 features and targets were cached successfully.`

##### 2.2.2.2. Evaluate route-wise NavHard data

Run NAVHARD evaluations for all submissions. This evaluates every `.pkl` in `data/navhard/submissions/` and writes per-route EPDMS scores.

```bash
bash scripts/submit_all_navhard_evaluations.sh
```

Outputs are saved to `outputs/navhard_evaluations/`.

#### 2.2.3. Visualize NAVSIM Data

Plot the ground truths to `outputs/gt_visualizations_bev`

```bash
python3 scripts/visualize_scenes.py
```

And save submisions plots to `outputs/submission_visualizations`

```bash
python3 scripts/visualize_submissions.py
```
