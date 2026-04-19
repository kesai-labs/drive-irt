## Table of Content

- [Table of Content](#table-of-content)
- [Setup Repository](#setup-repository)
  - [Environments](#environments)
  - [Main environment (`alpasim_metric`)](#main-environment-alpasim_metric)
  - [NavSim environment (`alpasim_metric_navsim`)](#navsim-environment-alpasim_metric_navsim)
  - [Download nuPlan maps and NAVSIM splits](#download-nuplan-maps-and-navsim-splits)
  - [Cache EPDMS metrics](#cache-epdms-metrics)
- [uv Cheatsheet](#uv-cheatsheet)
- [Work Flow](#work-flow)
  - [Prepare NAVHARD Data](#prepare-navhard-data)
  - [Produce Ranking](#produce-ranking)


## Setup Repository

```bash
git clone git@github.com:ln2697/alpasim-metric.git alpasim-metric
cd alpasim-metric
git submodule update --init --recursive
```

Source the hook in `~/.bashrc`:

```bash
echo 'source '"$(pwd)"'/scripts/main.sh' >> ~/.bashrc
```

### Environments

| Conda env               | Python | Purpose                                      |
|-------------------------|--------|----------------------------------------------|
| `alpasim_metric`        | 3.10   | Main metric development (this repo)          |
| `alpasim_metric_navsim` | 3.9    | NavSim evaluation — route-wise EPDMS scoring |

### Main environment (`alpasim_metric`)

Runtime and dev dependencies are declared entirely in `pyproject.toml`. We use Miniconda for Python + system tools, then `uv` for Python dependency management.

```bash
# Optional: accept conda terms
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# Create conda environment
conda create -n alpasim_metric python=3.10 -y
conda activate alpasim_metric

# Install system tools
conda install -c conda-forge ffmpeg parallel tree gcc zip unzip git-lfs uv

# Configure uv to use the active conda env as its virtualenv
mkdir -p $CONDA_PREFIX/etc/conda/activate.d $CONDA_PREFIX/etc/conda/deactivate.d
echo 'export VIRTUAL_ENV=$CONDA_PREFIX' > $CONDA_PREFIX/etc/conda/activate.d/uv.sh
echo 'unset VIRTUAL_ENV'                > $CONDA_PREFIX/etc/conda/deactivate.d/uv.sh

# Reactivate so the export takes effect
conda activate alpasim_metric

# Install Python dependencies (runtime + dev)
uv sync --active --extra dev

# Optional: activate git hooks
pre-commit install
```

### NavSim environment (`alpasim_metric_navsim`)

```bash
conda env create -n alpasim_metric_navsim \
    -f 3rd_party/navsim_workspace/navsim/environment.yml
conda activate alpasim_metric_navsim
pip install -e 3rd_party/navsim_workspace/navsim/
```

### Download nuPlan maps and NAVSIM splits

```bash
mkdir -p 3rd_party/navsim_workspace/dataset/
cd 3rd_party/navsim_workspace/dataset/
bash 3rd_party/navsim_workspace/navsim/download/download_maps.sh
bash 3rd_party/navsim_workspace/navsim/download/download_test_parallel.sh
bash 3rd_party/navsim_workspace/navsim/download/download_navhard_two_stage.sh
```

and restructure

```bash
mkdir -p 3rd_party/navsim_workspace/dataset/navsim_logs/

mv 3rd_party/navsim_workspace/dataset/test_navsim_logs/test \
   3rd_party/navsim_workspace/dataset/navsim_logs/test

mkdir -p 3rd_party/navsim_workspace/dataset/sensor_blobs/

mv 3rd_party/navsim_workspace/dataset/test_sensor_blobs/test \
   3rd_party/navsim_workspace/dataset/sensor_blobs/test
```

### Cache EPDMS metrics

Run once before any evaluation. Caches map-based sub-metrics for each scene.

```bash
conda activate alpasim_metric_navsim

# If on slurm
sbatch 3rd_party/navsim_workspace/navsim/scripts/evaluation/run_metric_caching_navhard_two_stage.sh

# Otherwise
bash 3rd_party/navsim_workspace/navsim/scripts/evaluation/run_metric_caching_navhard_two_stage.sh
```

Expected: `Completed dataset caching! All 5912 features and targets were cached successfully.`

## uv Cheatsheet

```bash
uv add --active <pkg>                  # Add a runtime dependency
uv add --active --optional dev <pkg>   # Add a dev dependency
uv sync --active --extra dev           # Re-install from pyproject.toml + uv.lock
uv lock                                # Refresh the lock file
```

## Work Flow

### Prepare NavHard Data

Run NavHard evaluations for all submissions. This evaluates every `.pkl` in `data/navhard/submissions/` and writes per-route EPDMS scores.

```bash
conda activate alpasim_metric_navsim
bash scripts/submit_all_navhard_evaluations.sh
```

Outputs are saved to `outputs/navhard_evaluations/`.

### Produce Ranking

All ranking algorithms are run via Hydra:

```bash
conda activate alpasim_metric
python -m alpasim_metric ranking_algorithms=<algorithm> [overrides...]
```

Results are saved to `outputs/ranking/<algorithm>/<timestamp>/`.

**Average EPDMS** — single run, no parameters to tune:

```bash
python -m alpasim_metric ranking_algorithms=avg_epdms
```

Outputs in `outputs/ranking/avg_epdms/<timestamp>/`:
- `ranking.csv` — submission_id, score (mean EPDMS, higher = better)
- `item_params.csv` — scene_token, difficulty (1 − mean score)

**Beta³-IRT** — single run, no sweep needed:

```bash
CUDA_VISIBLE_DEVICES=1 python -m alpasim_metric ranking_algorithms=beta3_irt
```

Outputs in `outputs/ranking/beta3_irt/<timestamp>/`:
- `ranking.csv` — submission_id, score (latent ability, higher = better)
- `item_params.csv` — scene_token, difficulty, discrimination
- `loss.txt` — best negative log-likelihood

**2PL-IRT** — sweep binarization threshold from 0.1 to 0.9:

```bash
CUDA_VISIBLE_DEVICES=1 python -m alpasim_metric ranking_algorithms=2pl_irt \
    ranking_algorithms.threshold=0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9 \
    --multirun
```

Each threshold run outputs to `outputs/multirun/<timestamp>/<job_num>/`:
- `ranking.csv` — submission_id, score (latent ability, higher = better)
- `item_params.csv` — scene_token, difficulty, discrimination
- `loss.txt` — best negative log-likelihood
