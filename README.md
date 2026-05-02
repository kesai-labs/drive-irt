## 1. Table of Content

- [1. Table of Content](#1-table-of-content)
- [2. Use as a Library](#2-use-as-a-library)
  - [2.1. Install](#21-install)
  - [2.2. Quickstart](#22-quickstart)
  - [2.3. Custom Dataset](#23-custom-dataset)
  - [2.4. Custom Ranking Algorithm](#24-custom-ranking-algorithm)
- [3. Research Experiments](#3-research-experiments)
  - [3.1. Conda Environment](#31-conda-environment)
  - [3.2. Setup NAVSIM](#32-setup-navsim)
    - [3.2.1. Download data](#321-download-data)
    - [3.2.2. Evaluate submissions](#322-evaluate-submissions)
    - [3.2.3. Visualize NAVSIM Data](#323-visualize-navsim-data)
  - [3.3. Marimo Notebooks](#33-marimo-notebooks)
- [4. Build the Docs](#4-build-the-docs)

This repo serves two audiences. **Library users** plug their own dataset and ranking algorithm into [alpasim_metric](alpasim_metric) and only need [section 2](#2-use-as-a-library). **Developers** reproducing or extending the research in [docs/](docs/) follow section 3, which sets up NAVSIM, evaluates submissions, and runs the experiment notebooks.


## 2. Use as a Library

### 2.1. Install

```bash
git clone git@github.com:ln2697/alpasim-metric.git alpasim-metric
cd alpasim-metric
uv pip install -e .
```

Or as a path source in another project's `pyproject.toml`:

```toml
[tool.uv.sources]
alpasim_metric = { path = "<path_to_alpasim_metric>", editable = true }
```

### 2.2. Quickstart

```python
from alpasim_metric import AlpasimMetric
from alpasim_metric.datasets import IRTSyntheticDataset
from alpasim_metric.ranking_algorithms import OnePLIrt

dataset = IRTSyntheticDataset(n_subjects=20, n_items=100, seed=0)
dataset.load()

algo = OnePLIrt(epochs=200, lr=0.1, priors="hierarchical", device="cuda")
result = AlpasimMetric(ranking_algorithm=algo, dataset=dataset).rank()
result.save("outputs/run")
```

Or load hyperparameters from [configs](alpasim_metric/configs) via Hydra and override only what you need:

```python
from hydra import compose, initialize_config_module
from hydra.utils import instantiate

from alpasim_metric import AlpasimMetric

with initialize_config_module(config_module="alpasim_metric.configs", version_base="1.3"):
    cfg = compose(
        config_name="config",
        overrides=[
            "experiment_name=quickstart",
            "datasets=synthetic",
            "ranking_algorithms=1pl_irt",
            "ranking_algorithms.device=cuda",
        ],
    )

dataset = instantiate(cfg.datasets)
dataset.load()
algo = instantiate(cfg.ranking_algorithms)

result = AlpasimMetric(ranking_algorithm=algo, dataset=dataset).rank()
result.save("outputs/run")
```

### 2.3. Custom Dataset

Subclass [Dataset](alpasim_metric/datasets/abstract_dataset.py) and fill the four fields inside `load()`:

```python
class MyDataset(Dataset):
    def load(self) -> None:
        ...

    @property
    def response_matrix(self) -> jt.Float[npt.NDArray, "S N"]:
        ...

    @property
    def subject_ids(self) -> list[str]:
        ...

    @property
    def item_ids(self) -> list[str]:
        ...

    @property
    def metas_dict(self) -> dict[str, Any]:
        ...

```

Reference impls: [synthetic/dataset.py](alpasim_metric/datasets/synthetic/dataset.py) (minimal), [navhard_leaderboard/dataset.py](alpasim_metric/datasets/navhard_leaderboard/dataset.py) (full filtering pipeline).

### 2.4. Custom Ranking Algorithm

Subclass [RankingAlgorithm](alpasim_metric/ranking_algorithms/abstract_ranking_algorithm.py) and implement `fit`, returning subjects sorted best-first:

```python
class MyAlgo(RankingAlgorithm):
    def fit(self, response_matrix, subject_ids, item_ids) -> RankingResult:
        scores = np.nanmean(response_matrix, axis=1)
        order = np.argsort(-scores)
        return RankingResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=scores[order],
            item_ids=item_ids,
            difficulties=np.zeros(len(item_ids), dtype=np.float32),
        )
```

Reference impls: [avg_epdms.py](alpasim_metric/ranking_algorithms/avg_epdms.py) (mean baseline), [one_pl_irt.py](alpasim_metric/ranking_algorithms/one_pl_irt.py) and [beta3_irt.py](alpasim_metric/ranking_algorithms/beta3_irt.py) (Pyro IRT with posterior std).


## 3. Research Experiments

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

### 3.1. Conda Environment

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
uv sync --active --extra dev --extra docs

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

### 3.2. Setup NAVSIM

This step can be skipped if you do not need to work with NAVSIM data.

#### 3.2.1. Download data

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

#### 3.2.2. Evaluate submissions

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

#### 3.2.3. Visualize NAVSIM Data

Plot the ground truths to `outputs/gt_visualizations_bev`

```bash
python3 scripts/visualize_gt.py
```

And save submisions plots to `outputs/submission_visualizations`

```bash
python3 scripts/visualize_submissions.py
```

### 3.3. Marimo Notebooks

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


## 4. Build the Docs

The [docs/](docs/) directory holds the project's written research output: theoretical motivation for the Alpasim metric, IRT model formulation.

The Sphinx sources live in [docs/](docs/). Install dependencies:

```bash
uv sync --active --extra dev --extra docs
```

Build the HTML output to `docs/_build/html`:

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
