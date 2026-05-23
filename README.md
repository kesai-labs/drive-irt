# DriveIRT

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/ln2697/drive-irt/actions/workflows/ci.yml/badge.svg)](https://github.com/ln2697/drive-irt/actions/workflows/ci.yml)
[![Docs](https://github.com/ln2697/drive-irt/actions/workflows/docs.yml/badge.svg)](https://github.com/ln2697/drive-irt/actions/workflows/docs.yml)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

---

## Table of contents

- [DriveIRT](#driveirt)
  - [Table of contents](#table-of-contents)
  - [Installation](#installation)
  - [Development](#development)

## Installation

Requires **Python 3.10+**.

```bash
pip install git+https://github.com/ln2697/drive-irt.git
```

Or from a clone:

```bash
git clone https://github.com/ln2697/drive-irt.git
cd drive-irt
pip install .          # add -e for an editable install
```

For the recommended reproducible development environment (conda for system tools plus `uv` for Python deps), see [Development](#development).


## Development

Dependencies are declared entirely in [pyproject.toml](pyproject.toml). The reproducible setup uses Miniconda for Python and system tools, then [`uv`](https://docs.astral.sh/uv/) for Python dependency management.

```bash
git clone https://github.com/ln2697/drive-irt.git
cd drive-irt

# Create the environment with Python + system tools.
conda create -n drive_irt python=3.10 -y
conda activate drive_irt
conda install -c conda-forge parallel tree zip unzip git-lfs uv

# Point uv at the active conda env as its virtualenv.
mkdir -p $CONDA_PREFIX/etc/conda/activate.d $CONDA_PREFIX/etc/conda/deactivate.d
echo 'export VIRTUAL_ENV=$CONDA_PREFIX' > $CONDA_PREFIX/etc/conda/activate.d/uv.sh
echo 'unset VIRTUAL_ENV'                > $CONDA_PREFIX/etc/conda/deactivate.d/uv.sh
conda activate drive_irt  # reactivate so the export takes effect

# Install runtime + dev + docs dependencies and the git hooks.
uv sync --active --extra dev --group docs
pre-commit install
```

Documentation

```bash
make -C docs html      # build HTML into docs/_build/html
make -C docs serve     # serve locally at http://localhost:8000
make -C docs clean     # remove build artefacts
```
