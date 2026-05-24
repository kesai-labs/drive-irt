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
model and read off its parameters.

```python
# response_matrix: float array, shape (S, N), values in [0, 1].
S, N = response_matrix.shape
subject_ids = [f"model_{s}" for s in range(S)]   # length S
item_ids = [f"scenario_{n}" for n in range(N)]   # length N
```

### Scoring

**2PL logistic IRT** expects a *binary* response matrix and learns a per-item slope. Pass
`fix_a=True` for 1PL / Rasch (no per-item slope).

```python
from drive_irt.irt import PLIrt

binary = (response_matrix >= 0.5).astype("float32")  # threshold continuous scores
res = PLIrt(fix_a=False).fit(binary, subject_ids, item_ids)

res.subject_ids        # subjects ranked best-first
res.scores             # latent ability theta, aligned with subject_ids
res.difficulties       # per-item difficulty b, aligned with item_ids
res.discriminations    # per-item slope a (None for 1PL)
res.score_uncertainty  # posterior std of each score (likewise difficulty_uncertainty)
```

**Beta-IRT** models scores in `[0, 1]` directly.

```python
from drive_irt.irt import BetaIrt

bres = BetaIrt().fit(response_matrix, subject_ids, item_ids)

bres.scores        # latent ability theta
bres.difficulties  # per-item difficulty b
bres.precision     # per-item Beta precision phi
bres.pi0_loc       # per-item P(exact 0) inflation spike
bres.pi1_loc       # per-item P(exact 1) inflation spike
```

### Ranking

Aggregate one `IRTResult` per seed onto a shared Elo scale, ranking subjects and items.
Two anchor subjects pin the scale; `results[0]` is the anchor seed.

```python
from drive_irt.ranking import Ranking

# One IRTResult per seed; results[0] is the anchor.
results = [PLIrt(fix_a=False, seed=s).fit(binary, subject_ids, item_ids) for s in range(5)]

board = Ranking(
    results,
    anchor_low="model_0",   # pinned to elo_low  (default 1000)
    anchor_high="model_1",  # pinned to elo_high (default 1600)
)

board.subjects  # pd.DataFrame: subject_id, score, score_std, rank, rank_lo, rank_hi (best-first)
board.items     # pd.DataFrame: item_id, difficulty, difficulty_std, rank, rank_lo, rank_hi (hardest-first)
board.n_seeds   # number of results aggregated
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
uv sync --active --group docs
pre-commit install
```

Documentation

```bash
make -C docs html      # build HTML into docs/_build/html
make -C docs serve     # serve locally at http://localhost:8000
make -C docs clean     # remove build artefacts
```
