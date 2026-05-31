# DriveIRT

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/kesai-labs/drive-irt/actions/workflows/ci.yml/badge.svg)](https://github.com/kesai-labs/drive-irt/actions/workflows/ci.yml)

---

## Installation

```bash
pip install git+https://github.com/kesai-labs/drive-irt.git
```

Or from a clone:

```bash
git clone https://github.com/kesai-labs/drive-irt.git
cd drive-irt
pip install .          # add -e for an editable install
```

## Quick start

Given a response matrix in `[0, 1]`, we fit a model and read off its parameters.

```python
# response_matrix: float array, shape (S, N), values in [0, 1].
S, N = response_matrix.shape
subject_ids = [f"model_{s}" for s in range(S)]   # length S
item_ids = [f"scenario_{n}" for n in range(N)]   # length N
```

If a subject was never evaluated on an item, encode that cell as `NaN`.

### Scoring

A response matrix in `[0, 1]` is continuous, so Beta-IRT is the natural default.

```python
from drive_irt.irt import BetaIrt

bres: BetaIrtPosteriorSummary = BetaIrt().fit(
  response_matrix,
  subject_ids,
  item_ids
)

bres.scores        # latent ability theta
bres.difficulties  # per-item difficulty b
bres.precision     # per-item Beta precision phi
bres.pi0_loc       # per-item P(exact 0) inflation spike
bres.pi1_loc       # per-item P(exact 1) inflation spike
```

To use 1PL/2PL-IRT instead, the matrix has to be binary. `binarize_response_matrix`
thresholds it at a pass/fail cut. With no threshold given it auto-selects the cut
that maximizes the mean per-item Bernoulli entropy, i.e. the most informative
pass/fail split that minimzes information-loss. Missing (`NaN`) cells stay `NaN`.

```python
from drive_irt.common.help import binarize_response_matrix

binary = binarize_response_matrix(response_matrix)            # auto (max-entropy) cut
# binary = binarize_response_matrix(response_matrix, 0.7)     # or a fixed threshold
```

Then 1PL-IRT is the default choice. Set `fix_discrimination=False` to switch to 2PL-IRT.

```python
from drive_irt.irt import PLIrt

res: PlIrtPosteriorSummary = PLIrt(
  fix_discrimination=False
).fit(binary, subject_ids, item_ids)

res.subject_ids        # subjects ids, sorted from best to worst
res.scores             # latent ability theta, same order as subjects_ids
res.difficulties       # per-item difficulty b, same order as item_ids
res.discriminations    # per-item slope a (None for 1PL)
res.score_uncertainty  # posterior std of ability
res.difficulty_uncertainty # posterior std of difficulty

res.posterior_predictive()  # E[X|s,n] at the posterior means, shape (S, N)
```

### Ranking

Fit multiple seeds and aggregate one `PosteriorSummary` per seed onto a shared scale, ranking subjects and items.
Two anchor subjects pin the scale.

```python
from drive_irt.ranking import Ranking

# One PosteriorSummary per seed; results[0] is the anchor.
results = [
    PLIrt(fix_discrimination=False, seed=s).fit(binary, subject_ids, item_ids)
    for s in range(5)
]

board = Ranking(
    results,
    anchor_low="model_0",   # pinned to elo_low  (default 1000)
    anchor_high="model_1",  # pinned to elo_high (default 1600)
)

board.subjects  # pd.DataFrame: subject_id, score, score_std, rank, rank_lo, rank_hi
board.items     # pd.DataFrame: item_id, difficulty, difficulty_std, rank, rank_lo, rank_hi
```

### Hyperparameter tuning

Defaults work for small leaderboards. For larger matrices or noisier signals the most
useful knobs to turn *up* are:

```python
PLIrt(
    epochs=2000,        # more SVI steps; the default is intentionally cheap
    num_particles=32,   # more ELBO Monte-Carlo samples; reduces gradient noise
    lr=0.05,            # try lowering if loss oscillates; raising if convergence is slow
).fit(...)
```

Same knobs on `BetaIrt`. Watch `best_loss` and the loss curve printed every
`log_every` steps: if it has not flattened, increase `epochs`; if the curve
is very jagged, lower `lr` or raise `num_particles`. `seed` is the cheapest
sanity check: re-fit with two or three seeds and confirm the ranking is
stable.

## Tutorials

Two end-to-end notebooks under [tutorials/](tutorials/):

- [synthetic_data.ipynb](tutorials/synthetic_data.ipynb): fit 1PL/2PL/Beta-IRT on a synthetic
  leaderboard, recover the planted skills and difficulties, and learn the API. Start here.
- [navhard_leaderboard.ipynb](tutorials/navhard_leaderboard.ipynb): the same workflow on real
  NAVSIMv2 NavHard submissions (average vs. IRT, route difficulty, 2PL discrimination, and a
  final Elo ranking with uncertainty).

The notebooks use `matplotlib`, `seaborn`, and JupyterLab, which are not part of the runtime
install. Pull them in via the dev extra:

```bash
pip install -e ".[dev]"          # from a clone
# or
pip install "drive-irt[dev] @ git+https://github.com/kesai-labs/drive-irt.git"
```

## Documentation

The Sphinx documentation lives under [docs/](docs/).

```bash
uv sync --group docs
uv run sphinx-build -b html docs docs/_build/html   # build
python -m http.server -d docs/_build/html           # preview at http://localhost:8000
```

Pushing to `main` builds and deploys to GitHub Pages via
[.github/workflows/deploy-docs.yml](.github/workflows/deploy-docs.yml).
