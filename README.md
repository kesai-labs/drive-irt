# alpasim-metric

> Rank autonomous-driving policies with Item Response Theory instead of plain average Driving Score.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/ln2697/alpasim-metric/actions/workflows/ci.yml/badge.svg)](https://github.com/ln2697/alpasim-metric/actions/workflows/ci.yml)
[![Docs](https://github.com/ln2697/alpasim-metric/actions/workflows/docs.yml/badge.svg)](https://github.com/ln2697/alpasim-metric/actions/workflows/docs.yml)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

A leaderboard metric for the NavHard benchmark and the Alpasim closed-loop driving competition. Averaging Driving Score treats every route as equally informative and ignores how a policy did *relative to its peers on the same route*. `alpasim-metric` models the full subject-by-item response matrix with Item Response Theory (IRT): each policy gets an **ability** estimate, each route gets a **difficulty** (and discrimination), and ranking accounts for which routes actually separate good policies from bad ones, with calibrated uncertainty on every rank.

---

## Table of contents

- [Features](#features)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Concepts](#concepts)
- [Ranking algorithms](#ranking-algorithms)
- [Datasets](#datasets)
- [Command-line interface](#command-line-interface)
- [Output files](#output-files)
- [Leaderboard aggregation](#leaderboard-aggregation)
- [Configuration](#configuration)
- [Runtime type checking](#runtime-type-checking)
- [Project layout](#project-layout)
- [Development](#development)
- [Documentation](#documentation)
- [Citation and license](#citation-and-license)

## Features

- **IRT-based ranking**: 1PL/2PL, Beta, zero/one-inflated Beta, and Poisson models fit by stochastic variational inference ([Pyro](https://pyro.ai/)).
- **Uncertainty everywhere**: posterior standard deviations on abilities and difficulties, plus rank confidence bands.
- **Pluggable design**: swap any [`Dataset`](alpasim_metric/datasets/abstract_dataset.py) with any [`RankingAlgorithm`](alpasim_metric/ranking_algorithms/abstract_ranking_algorithm.py) behind one [`AlpasimMetric`](alpasim_metric/alpasim_metric.py) facade.
- **Hydra CLI**: run, sweep, and multirun across algorithms, datasets, and seeds with config overrides.
- **Reproducible**: full RNG seeding and optional deterministic torch kernels.
- **Elo leaderboard**: aggregate multi-seed runs onto a chess-Elo scale with per-row rank intervals.
- **Bundled benchmark**: the NavHard leaderboard evaluations ship with the package, so no external download is needed to get started.

## Installation

Requires **Python 3.10+**.

```bash
pip install git+https://github.com/ln2697/alpasim-metric.git
```

Or from a clone:

```bash
git clone https://github.com/ln2697/alpasim-metric.git
cd alpasim-metric
pip install .          # add -e for an editable install
```

> [!NOTE]
> The bundled NavHard data is tracked with [Git LFS](https://git-lfs.com/). Run `git lfs install` before cloning if you want the [`NavHardLeaderboard`](alpasim_metric/datasets/navhard_leaderboard/dataset.py) dataset.

For the recommended reproducible development environment (conda for system tools plus `uv` for Python deps), see [Development](#development).

## Quickstart

The pattern is always the same three objects: a **dataset** supplies the response matrix, a **ranking algorithm** turns it into scores, and [`AlpasimMetric`](alpasim_metric/alpasim_metric.py) wires them together.

```python
from alpasim_metric import AlpasimMetric
from alpasim_metric.datasets import IRTSyntheticDataset
from alpasim_metric.ranking_algorithms import Average

# A dataset must be loaded before ranking.
dataset = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0, mode="beta")
dataset.load()

metric = AlpasimMetric(ranking_algorithm=Average(seed=42), dataset=dataset)
result = metric.rank()  # subjects sorted best-first

for rank, (sid, score) in enumerate(zip(result.subject_ids, result.scores), start=1):
    print(f"{rank:3d}. {sid}  ({score:.4f})")

result.save("outputs/demo")  # writes ranking.csv + item_params.csv
```

`Average` is the baseline. The IRT models that motivate this package take more hyperparameters; the easiest way to run them with sensible defaults is the [CLI](#command-line-interface), which loads the tuned values from [`configs/`](alpasim_metric/configs/):

```bash
python -m alpasim_metric experiment_name=demo \
    datasets=synthetic ranking_algorithms=beta_irt
```

## Concepts

Everything operates on a **response matrix** `X` of shape `(S, N)`:

| Symbol | Term | Driving meaning |
| ------ | ---- | --------------- |
| `S` rows | *subjects* | driving policies on the leaderboard |
| `N` cols | *items* | routes in the benchmark |
| `X[s, n]` | response | the score policy `s` obtained on route `n` |

IRT decomposes this matrix into latent traits:

- **Ability** `theta_s` (one per subject): the headline score; higher is better.
- **Difficulty** `beta_n` (one per item): how hard a route is; harder routes carry more ranking signal.
- **Discrimination** `alpha_n` (2PL and beyond): how sharply a route separates strong from weak policies.

The terms *subject/policy* and *item/route* are used interchangeably throughout the code and docs.

## Ranking algorithms

All algorithms implement [`RankingAlgorithm.fit`](alpasim_metric/ranking_algorithms/abstract_ranking_algorithm.py) and return a [`RankingResult`](alpasim_metric/ranking_algorithms/abstract_ranking_algorithm.py) sorted best-first. Import them from `alpasim_metric.ranking_algorithms`.

| Class | Config | Response type | Notes |
| ----- | ------ | ------------- | ----- |
| `Average` | `average` | any | Mean score per subject. Deterministic baseline. |
| `PLIrt` (1PL) | `1pl_irt` | continuous, binarized | Rasch model `sigmoid(theta_s - beta_n)`; scores binarized at a pass threshold. |
| `PLIrt` (2PL) | `2pl_irt` | continuous, binarized | Adds per-item discrimination `sigmoid(alpha_n * (theta_s - beta_n))`. |
| `BetaIrt` | `beta_irt` | continuous in (0, 1) | Beta likelihood; estimates a per-item precision `phi_n`. |
| `ZoiBetaIrt` | `zoi_beta_irt` | continuous in [0, 1] | Zero/one-inflated Beta; models boundary mass `pi0_n`, `pi1_n`. |
| `PoissonIrt` | `poisson_irt` | non-negative counts | Count likelihood where *more = worse* (e.g. infractions). |

The IRT models are fit by stochastic variational inference and expose posterior uncertainty; `Average` is closed-form. Each model writes extra parameters alongside the common output (see [Output files](#output-files)).

## Datasets

Implement the [`Dataset`](alpasim_metric/datasets/abstract_dataset.py) interface (`response_matrix`, `subject_ids`, `item_ids`, `metas_dict`, `load`) to plug in your own data. Bundled datasets, importable from `alpasim_metric.datasets`:

| Class | Config | Description |
| ----- | ------ | ----------- |
| `NavHardLeaderboard` | `navhard_leaderboard` | Real NavHard leaderboard evaluations, with filtering for dedup, team renaming, temporal snapshots, and binarization. |
| `IRTSyntheticDataset` | `synthetic` | Synthetic Beta-IRT or Poisson-IRT draws with known ground-truth latents (for validation). |
| `ZeroOneInflatedSyntheticDataset` | `synthetic_zero_one_inflated` | Boundary-hugging synthetic data with configurable zero/one inflation (for stress testing). |

Synthetic datasets stash their ground-truth `theta` and `beta` in `metas_dict["ground_truth"]`, so you can measure recovery error directly.

## Command-line interface

The package is runnable as a module and driven by [Hydra](https://hydra.cc/). `experiment_name` is required; results land in `outputs/experiments/<experiment_name>/`.

```bash
# Default: 1PL IRT on the NavHard leaderboard.
python -m alpasim_metric experiment_name=baseline

# Pick an algorithm and dataset, override any hyperparameter inline.
python -m alpasim_metric experiment_name=beta_run \
    datasets=synthetic \
    ranking_algorithms=beta_irt \
    ranking_algorithms.epochs=2000 \
    ranking_algorithms.device=cuda

# Multirun: sweep seeds (and GPUs round-robin) for a leaderboard.
python -m alpasim_metric -m experiment_name=seed_sweep \
    ranking_algorithms=2pl_irt \
    ranking_algorithms.seed=1,2,3,4,5
```

Each run prints the ranking and writes its outputs to disk.

## Output files

Every run writes to its output directory via [`RankingResult.save`](alpasim_metric/ranking_algorithms/abstract_ranking_algorithm.py):

| File | Always | Contents |
| ---- | :----: | -------- |
| `ranking.csv` | yes | `subject_id`, `score`, and `score_std` when available; best-first. |
| `item_params.csv` | yes | `item_id`, `difficulty`, plus `difficulty_std` / `discrimination` when estimated. |
| `loss.txt` | IRT only | Negative log-likelihood at the fitted point estimates. |
| `walltime.txt` | CLI only | Fit wall-clock seconds. |
| `precision.csv`, `pi0.csv`, `pi1.csv` | model-specific | Beta precision and inflation parameters for the Beta/ZOIB models. |

Reload any run with `RankingResult.load(directory)`. It is subclass-aware, so `BetaIrtResult.load(...)` restores the precision parameters too.

## Leaderboard aggregation

[`Leaderboard`](alpasim_metric/leaderboard/leaderboard.py) combines several per-seed ranking runs into one stable, human-readable board. It LSQ-aligns every seed onto an anchor seed, rescales subjects onto a **chess-Elo scale** by pinning two anchor policies, and derives a best/worst plausible rank for each row.

```python
from alpasim_metric.leaderboard import Leaderboard

board = Leaderboard(
    directory="outputs/experiments/seed_sweep",  # one subdir per seed
    anchor_low="policy_a",   # maps to elo_low
    anchor_high="policy_b",  # maps to elo_high
    elo_low=1000.0,
    elo_high=1600.0,
    rank_lo_quantile=0.025,
    rank_hi_quantile=0.975,
    uncertainty="total",            # posterior + between-seed variance
    rank_spread_method="monte_carlo",
    rank_spread_n_samples=10_000,
)

print(board.subjects)  # subject_id, score, score_std, rank, rank_lo, rank_hi
print(board.items)     # item_id, difficulty, difficulty_std, rank, rank_lo, rank_hi
```

Rank intervals come from either Monte-Carlo sampling of `N(score, score_std**2)` or a closed-form Gaussian-CDF approximation (`rank_spread_method="analytic"`).

## Configuration

Hydra config groups live under [`alpasim_metric/configs/`](alpasim_metric/configs/):

```
configs/
├── config.yaml                 # top-level defaults (algorithm, dataset, output dirs)
├── leaderboard.yaml            # Leaderboard instantiation defaults
├── datasets/                   # navhard_leaderboard, synthetic, synthetic_zero_one_inflated
└── ranking_algorithms/         # 1pl_irt, 2pl_irt, average, beta_irt, poisson_irt, zoi_beta_irt
```

Override any value on the command line (`group=choice`, `group.field=value`) or compose your own configs. The CLI uses Hydra's `instantiate`, so a config's `_target_` maps directly to the class constructor: the YAML keys are the constructor arguments.

## Runtime type checking

Functions across the package carry [jaxtyping](https://github.com/patrick-kidger/jaxtyping) and [beartype](https://github.com/beartype/beartype) annotations on array shapes and dtypes. An import hook can enforce them at runtime, controlled by an environment variable (default **on**):

```bash
ALPASIM_RUNTIME_TYPECHECK=0 python -m alpasim_metric experiment_name=fast
```

Set it to a falsey value (`0`/`false`/`no`/`off`) to skip the checks and their overhead, recommended for large production runs once you trust your inputs.

## Project layout

```
alpasim_metric/
├── alpasim_metric.py        # AlpasimMetric facade (dataset x algorithm -> result)
├── __main__.py              # Hydra CLI entry point
├── configs/                 # Hydra config groups
├── datasets/                # Dataset interface + bundled datasets
├── ranking_algorithms/      # RankingAlgorithm interface + IRT models
├── leaderboard/             # Multi-seed Elo aggregation
└── common/                  # logging + seeding helpers
docs/                        # Sphinx sources (theory + model formulation)
tests/                       # pytest suite (incl. CLI smoke tests)
```

## Development

Dependencies are declared entirely in [pyproject.toml](pyproject.toml). The reproducible setup uses Miniconda for Python and system tools, then [`uv`](https://docs.astral.sh/uv/) for Python dependency management.

```bash
git clone https://github.com/ln2697/alpasim-metric.git
cd alpasim-metric

# Create the environment with Python + system tools.
conda create -n alpasim_metric python=3.10 -y
conda activate alpasim_metric
conda install -c conda-forge parallel tree zip unzip git-lfs uv

# Point uv at the active conda env as its virtualenv.
mkdir -p $CONDA_PREFIX/etc/conda/activate.d $CONDA_PREFIX/etc/conda/deactivate.d
echo 'export VIRTUAL_ENV=$CONDA_PREFIX' > $CONDA_PREFIX/etc/conda/activate.d/uv.sh
echo 'unset VIRTUAL_ENV'                > $CONDA_PREFIX/etc/conda/deactivate.d/uv.sh
conda activate alpasim_metric  # reactivate so the export takes effect

# Install runtime + dev + docs dependencies and the git hooks.
uv sync --active --extra dev --group docs
pre-commit install
```

Common tasks:

```bash
pytest tests/ -q                # run the test suite
ruff check . && ruff format .   # lint + format
pre-commit run --all-files      # everything CI runs
```

`uv` cheatsheet:

```bash
uv add --active <pkg>                 # add a runtime dependency
uv add --active --optional dev <pkg>  # add a dev dependency
uv sync --active --extra dev          # re-install from pyproject.toml + uv.lock
uv lock                               # refresh the lock file
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs pre-commit and the test suite on every push and pull request.

## Documentation

The [docs/](docs/) directory holds the project's research write-up: the theoretical motivation for the Alpasim metric and the IRT model formulations. Sources are [Sphinx](https://www.sphinx-doc.org/) plus MyST and are published to GitHub Pages on every change to `docs/`.

```bash
make -C docs html      # build HTML into docs/_build/html
make -C docs serve     # serve locally at http://localhost:8000
make -C docs clean     # remove build artefacts
```
