## 1. Table of Content

- [1. Table of Content](#1-table-of-content)
- [2. Install](#2-install)
- [3. Quickstart](#3-quickstart)
- [4. Custom Dataset](#4-custom-dataset)
- [5. Custom Ranking Algorithm](#5-custom-ranking-algorithm)

This repo serves two audiences.
- **1. Library users**, who only need to plug their own dataset into [alpasim_metric](alpasim_metric).
- **2. Researchers** reproducing or extending the research in [docs/](docs/) follow [DEVELOPING.md](DEVELOPING.md), which sets up NAVSIM, evaluates submissions, and runs the experiment notebooks.

## 2. Install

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

## 3. Quickstart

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

## 4. Custom Dataset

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

## 5. Custom Ranking Algorithm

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
