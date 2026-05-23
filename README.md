# alpasim-met

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/ln2697/alpasim-metric/actions/workflows/ci.yml/badge.svg)](https://github.com/ln2697/alpasim-metric/actions/workflows/ci.yml)
[![Docs](https://github.com/ln2697/alpasim-metric/actions/workflows/docs.yml/badge.svg)](https://github.com/ln2697/alpasim-metric/actions/workflows/docs.yml)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

---

## Table of contents

- [alpasim-met](#alpasim-met)
  - [Table of contents](#table-of-contents)
  - [Features](#features)
  - [Installation](#installation)
  - [Development](#development)
  - [Documentation](#documentation)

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

For the recommended reproducible development environment (conda for system tools plus `uv` for Python deps), see [Development](#development).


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
