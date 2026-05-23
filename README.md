# DriveIRT

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/ln2697/drive-irt/actions/workflows/ci.yml/badge.svg)](https://github.com/ln2697/drive-irt/actions/workflows/ci.yml)
[![Docs](https://github.com/ln2697/drive-irt/actions/workflows/docs.yml/badge.svg)](https://github.com/ln2697/drive-irt/actions/workflows/docs.yml)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

---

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


## Quick start

Given a response matrix `R[s, n]` in `[0, 1]` (subject `s`'s score on item `n`), fit a
model and read off its parameters. Algorithms are built from the default configs shipped
under `configs/irt/` (`1pl_irt`, `2pl_irt`, `beta_irt`, `poisson_irt`, `average`).

Shared setup:

```python
from pathlib import Path

import drive_irt
from hydra.utils import instantiate
from omegaconf import OmegaConf

CFG = Path(drive_irt.__file__).parent / "configs" / "irt"

# response_matrix: float array, shape (S, N), values in [0, 1].
S, N = response_matrix.shape
subject_ids = [f"model_{s}" for s in range(S)]   # length S
item_ids = [f"scenario_{n}" for n in range(N)]   # length N
```

**2PL logistic IRT** binarizes scores at `threshold` and learns a per-item slope. Use
`1pl_irt.yaml` instead for 1PL / Rasch (no per-item slope).

```python
pl = instantiate(OmegaConf.load(CFG / "2pl_irt.yaml"))
res = pl.fit(response_matrix, subject_ids, item_ids)

res.subject_ids        # subjects ranked best-first
res.scores             # latent ability theta, aligned with subject_ids
res.difficulties       # per-item difficulty b, aligned with item_ids
res.discriminations    # per-item slope a (None for 1PL)
res.score_uncertainty  # posterior std of each score (likewise difficulty_uncertainty)
```

**Zero-and-one-inflated Beta 1PL IRT** models scores in `[0, 1]` directly.

```python
beta = instantiate(OmegaConf.load(CFG / "beta_irt.yaml"))
bres = beta.fit(response_matrix, subject_ids, item_ids)

bres.scores        # latent ability theta
bres.difficulties  # per-item difficulty b
bres.precision     # per-item Beta precision phi
bres.pi0_loc       # per-item P(exact 0) inflation spike
bres.pi1_loc       # per-item P(exact 1) inflation spike
```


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
