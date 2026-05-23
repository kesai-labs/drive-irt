# 1. Table of Content

- [1. Table of Content](#1-table-of-content)
- [2. Setup Repository](#2-setup-repository)
- [3. Conda Environment](#3-conda-environment)
- [4. Build the Docs](#4-build-the-docs)

# 2. Setup Repository

```bash
git clone git@github.com:ln2697/alpasim-metric.git alpasim-metric
cd alpasim-metric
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

# 4. Build the Docs

The [docs/](docs/) directory holds the project's written research output: theoretical motivation for the Alpasim metric, IRT model formulation.

The Sphinx sources live in [docs/](docs/). Build the HTML output to `docs/_build/html`:

```bash
make -C docs html
```

Or serve it locally at http://localhost:8000:a

```bash
make -C docs serve
```

Clean intermediate build artefacts:

```bash
make -C docs clean
```
