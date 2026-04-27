## 1. Table of Content

- [1. Table of Content](#1-table-of-content)
- [2. Use as a Library](#2-use-as-a-library)
  - [2.1. Install](#21-install)
  - [2.2. Quickstart](#22-quickstart)
  - [2.3. Run via Hydra Entry Point](#23-run-via-hydra-entry-point)
  - [2.4. Extending: Custom Dataset](#24-extending-custom-dataset)
  - [2.5. Extending: Custom Ranking Algorithm](#25-extending-custom-ranking-algorithm)
- [3. Setup Repository for Development](#3-setup-repository-for-development)
  - [3.1. Conda Environment](#31-conda-environment)
  - [3.2. Setup NAVSIM](#32-setup-navsim)
    - [3.2.1. Download data](#321-download-data)
    - [3.2.2. Evaluate submissions](#322-evaluate-submissions)
    - [3.2.3. Visualize NAVSIM Data](#323-visualize-navsim-data)


## 2. Use as a Library

`alpasim_metric` exposes three pluggable abstractions:

- `Dataset` (in [alpasim_metric/datasets/abstract_dataset.py](alpasim_metric/datasets/abstract_dataset.py)): produces an `(S, N)` subject-by-item response matrix together with `subject_ids`, `item_ids`, and a free-form `metas_dict`.
- `RankingAlgorithm` (in [alpasim_metric/ranking_algorithms/abstract_ranking_algorithm.py](alpasim_metric/ranking_algorithms/abstract_ranking_algorithm.py)): consumes a response matrix and returns a `RankingResult` sorted best-first.
- `AlpasimMetric` (in [alpasim_metric/alpasim_metric.py](alpasim_metric/alpasim_metric.py)): the thin glue that wires a dataset to an algorithm and runs `.rank()`.

Implement either abstraction to plug your own data source or scoring model into the same pipeline that powers the CLI and the report.

### 2.1. Install

From a clone of this repository (recommended, since it tracks `uv.lock`):

```bash
git clone git@github.com:ln2697/alpasim-metric.git alpasim-metric
cd alpasim-metric
uv pip install -e .                  # runtime only
uv pip install -e ".[dev]"           # add navsim, jupyterlab, pytest, pre-commit
```

Or, from another project's `pyproject.toml`:

```toml
[tool.uv.sources]
alpasim_metric = { path = "../alpasim-metric", editable = true }
```

If you only need the ranking core (no NAVSIM), the runtime extras are enough.

### 2.2. Quickstart

```python
from alpasim_metric import AlpasimMetric
from alpasim_metric.datasets import SyntheticDataset
from alpasim_metric.ranking_algorithms import OnePLIrt

dataset = SyntheticDataset(n_subjects=20, n_items=100, seed=0)
dataset.load()                       # populates response_matrix, ids, metas_dict

algo = OnePLIrt(epochs=200, lr=0.1, priors="hierarchical", device="cpu")
result = AlpasimMetric(ranking_algorithm=algo, dataset=dataset).rank()

for rank, (sid, score) in enumerate(zip(result.subject_ids, result.scores), 1):
    print(f"{rank:3d}. {sid}  ({score:.4f})")

result.save("outputs/quickstart")    # writes ranking.csv + item_params.csv
```

`RankingResult` (see [alpasim_metric/ranking_algorithms/abstract_ranking_algorithm.py:18](alpasim_metric/ranking_algorithms/abstract_ranking_algorithm.py#L18)) carries `subject_ids`, `scores`, `item_ids`, `difficulties`, and optional posterior std arrays. It round-trips through CSVs via `.save()` / `RankingResult.load()`.

To work with the real leaderboard:

```python
from alpasim_metric.datasets import NavHardLeaderboard

dataset = NavHardLeaderboard(
    deduplicate_submissions=True,
    exclude_no_timestamp=True,
    automatic_threshold=True,
)
dataset.load()
```

This requires the NAVSIM evaluation outputs from [Section 3.2](#32-setup-navsim).

### 2.3. Run via Hydra Entry Point

The same pipeline is reachable from the CLI through Hydra:

```bash
python -m alpasim_metric \
    datasets=navhard_leaderboard \
    ranking_algorithms=1pl_irt \
    experiment_name=my_run
```

Override any field on the command line, sweep with `-m`, and inspect outputs under `outputs/ranking/<dataset>/<algo>/<experiment_name>/`. Configs live in [alpasim_metric/configs/](alpasim_metric/configs/).

### 2.4. Extending: Custom Dataset

A new dataset is a subclass of `Dataset` that fills four properties inside `load()`:

```python
# my_pkg/my_dataset.py
from typing import Any
import numpy as np
import numpy.typing as npt
import jaxtyping as jt
from beartype import beartype

from alpasim_metric.datasets.abstract_dataset import Dataset


class MyDataset(Dataset):
    @beartype
    def __init__(self, csv_path: str) -> None:
        self.csv_path = csv_path
        self._response_matrix: npt.NDArray | None = None
        self._subject_ids: list[str] | None = None
        self._item_ids: list[str] | None = None
        self._metas_dict: dict[str, Any] | None = None

    def load(self) -> None:
        # Build a (S, N) float32 matrix and matching id lists.
        ...
        self._response_matrix = matrix.astype(np.float32)
        self._subject_ids = subject_ids
        self._item_ids = item_ids
        self._metas_dict = {"source": self.csv_path}

    @property
    @jt.jaxtyped(typechecker=beartype)
    def response_matrix(self) -> jt.Float[npt.NDArray, "S N"]:
        if self._response_matrix is None:
            raise ValueError("Call load() before accessing.")
        return self._response_matrix

    # subject_ids / item_ids / metas_dict follow the same lazy pattern.
```

Conventions worth keeping:

- `response_matrix` is `np.float32` and shape-checked via jaxtyping. NaNs are allowed (treated as missing by the IRT algorithms).
- All four fields are populated by `load()`; accessing them earlier should raise.
- Stash anything algorithm-specific in `metas_dict` rather than hanging it off the class. See `NavHardLeaderboard.metas_dict` ([dataset.py:202](alpasim_metric/datasets/navhard_leaderboard/dataset.py#L202)) for an example.

To make the dataset Hydra-instantiable, add a YAML next to it under [alpasim_metric/configs/datasets/](alpasim_metric/configs/datasets/):

```yaml
# alpasim_metric/configs/datasets/my_dataset.yaml
_target_: my_pkg.my_dataset.MyDataset
csv_path: data/responses.csv
```

Then `python -m alpasim_metric datasets=my_dataset` picks it up.

### 2.5. Extending: Custom Ranking Algorithm

Subclass `RankingAlgorithm` and implement `fit`:

```python
# my_pkg/my_algo.py
import numpy as np
import numpy.typing as npt
import jaxtyping as jt
from beartype import beartype

from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)


class MyAlgo(RankingAlgorithm):
    @beartype
    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    @jt.jaxtyped(typechecker=beartype)
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> RankingResult:
        scores = self.scale * np.nanmean(response_matrix, axis=1).astype(np.float32)
        order = np.argsort(-scores)               # best-first
        return RankingResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=scores[order],
            item_ids=item_ids,
            difficulties=np.zeros(len(item_ids), dtype=np.float32),
        )
```

Then drop a config in [alpasim_metric/configs/ranking_algorithms/](alpasim_metric/configs/ranking_algorithms/):

```yaml
# alpasim_metric/configs/ranking_algorithms/my_algo.yaml
_target_: my_pkg.my_algo.MyAlgo
scale: 1.0
```

Look at [alpasim_metric/ranking_algorithms/avg_epdms.py](alpasim_metric/ranking_algorithms/avg_epdms.py) for a minimal real example, and [one_pl_irt.py](alpasim_metric/ranking_algorithms/one_pl_irt.py) / [beta3_irt.py](alpasim_metric/ranking_algorithms/beta3_irt.py) for the IRT variants that use Pyro.


## 3. Setup Repository for Development

```bash
git clone git@github.com:ln2697/alpasim-metric.git alpasim-metric
cd alpasim-metric
git submodule update --init --recursive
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
