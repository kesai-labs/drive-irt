# 1. Table of Content

- [1. Table of Content](#1-table-of-content)
- [2. Setup Repository](#2-setup-repository)
- [3. Conda Environment](#3-conda-environment)
- [4. Setup NAVSIM](#4-setup-navsim)
    - [4.0.1. Download data](#401-download-data)
  - [4.1. Evaluate submissions](#41-evaluate-submissions)
  - [4.2. Visualize NAVSIM Data](#42-visualize-navsim-data)
  - [4.3. Marimo Notebooks](#43-marimo-notebooks)
  - [4.4. Build the Docs](#44-build-the-docs)

This guide covers reproducing or extending the research in [docs/](docs/): setting up NAVSIM, evaluating submissions, and running the experiment notebooks.

# 2. Setup Repository

```bash
git clone git@github.com:ln2697/alpasim-metric.git alpasim-metric
cd alpasim-metric

# Download navhard leaderboard data
git submodule update --init --recursive

# Sync the navhard leaderboard's meta datas to this repository
bash scripts/sync_navhard_metas.sh
```

Source the hook in `~/.bashrc`:

```bash
echo 'source '"$(pwd)"'/scripts/main.sh' >> ~/.bashrc
```

# 3. Conda Environment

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

# Install Python dependencies (runtime + dev + docs)
uv sync --active --extra dev --group docs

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

# 4. Setup NAVSIM

This step can be skipped if you do not need to work with NAVSIM data.

### 4.0.1. Download data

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

## 4.1. Evaluate submissions

> [!NOTE]
> This step can be skipped if the submissions are up-to-date. The evaluations' results are already stored in `outputs/navhard_evaluations`.

Caches map-based sub-metrics for each scene.

```bash
bash 3rd_party/navsim_workspace/navsim/scripts/evaluation/run_metric_caching_navhard_two_stage.sh
```

Expected: `Completed dataset caching! All 5912 features and targets were cached successfully.`

Run NAVHARD evaluations for all submissions. This evaluates every `.pkl` in `3rd_party/navhard/submissions/` and writes per-route EPDMS scores.

```bash
bash scripts/submit_all_navhard_evaluations.sh
```

Outputs are saved to `outputs/navhard_evaluations/`.

## 4.2. Visualize NAVSIM Data

Plot the ground truths to `outputs/gt_visualizations_bev`

```bash
python3 scripts/visualize_gt.py
```

And save submisions plots to `outputs/submission_visualizations`

```bash
python3 scripts/visualize_submissions.py
```

## 4.3. Marimo Notebooks

Experiments under [experiments/](experiments/) are [marimo](https://marimo.io) notebooks (pure Python, reactive). Inside VSCode, the official [marimo extension](https://marketplace.visualstudio.com/items?itemName=marimo-team.vscode-marimo) opens these `.py` files in a Jupyter-style editor.

Alternatively, open one with:

```bash
marimo edit experiments/01_1pl_prototype/01_1pl_prototype.py
```

Each experiment ships its commands as bash scripts alongside the notebook. Run the script, then paste the resulting path into the corresponding cell. Every downstream cell re-runs automatically.

Marimo specifics worth knowing:

- Each variable must be defined in exactly one cell. Reassigning across cells errors.
- Cell order on disk does not matter; the dep graph is inferred from each cell's function signature.
- Replace `ipywidgets` with [`mo.ui`](https://docs.marimo.io/api/inputs/) widgets, then read `widget.value` from a downstream cell to react to changes.
- `marimo run notebook.py` serves a read-only dashboard.


## 4.4. Build the Docs

The [docs/](docs/) directory holds the project's written research output: theoretical motivation for the Alpasim metric, IRT model formulation.

The Sphinx sources live in [docs/](docs/). Build the HTML output to `docs/_build/html`:

```bash
make -C docs html
```

Or serve it locally at http://localhost:8000:

```bash
make -C docs serve
```

Clean intermediate build artefacts:

```bash
make -C docs clean
```
