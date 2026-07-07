<h1> DriveIRT </h1>

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/kesai-labs/drive-irt/actions/workflows/ci.yml/badge.svg)](https://github.com/kesai-labs/drive-irt/actions/workflows/ci.yml)

---

# 1. Installation

```bash
pip install git+https://github.com/kesai-labs/drive-irt.git
```

Or from a clone:

```bash
git clone https://github.com/kesai-labs/drive-irt.git
cd drive-irt
pip install .          # add -e for an editable install
```

# 2. Prepare Inputs

The API requires score matrix and the two id lists that
label its rows and columns.

```python
# response_matrix: float array, shape (S, N), values in [0, 1]. NaN = not evaluated.
S, N = response_matrix.shape
subject_ids = [f"model_{s}" for s in range(S)]   # length S
item_ids = [f"scenario_{n}" for n in range(N)]   # length N
```

For quickstart, we also include two datasets: one for the NavHard leaderboard and one synthethic dataset

```python
from drive_irt.datasets import NavHardLeaderboard, IRTSyntheticDataset

ds = NavHardLeaderboard()                                     # real NavHard submissions
ds = IRTSyntheticDataset(n_subjects=40, n_items=120, seed=0)  # or synthetic
ds.load()

response_matrix, subject_ids, item_ids = (
    ds.response_matrix, ds.subject_ids, ds.item_ids
)
```

# 3. Basic IRT Fitting

As first step, we choose `BetaIrt` for when the matrix score has `[0, 1]` continuous scores. Returns a `PosteriorSummary`, subjects sorted best-first.

```python
from drive_irt.irt import BetaIrt

res = BetaIrt().fit(response_matrix, subject_ids, item_ids)
```

Outputs:

| field | shape | meaning |
|---|---|---|
| `res.subject_ids` | S | subjects, best → worst |
| `res.scores` | S | ability, `subject_ids` order |
| `res.difficulties` | N | item difficulty, `item_ids` order |
| `res.score_uncertainty` | S | posterior std of ability |
| `res.difficulty_uncertainty` | N | posterior std of difficulty |
| `res.posterior_predictive()` | (S, N) | predicted response per cell |


If the matrix is binary, we choose `PLIrt`. For PL, binarize first:

```python
from drive_irt.common.help import binarize_response_matrix

# Binarization option 1
binary = binarize_response_matrix(response_matrix)        # auto max-entropy cut

# Binarization option 2
binary = binarize_response_matrix(response_matrix, 0.7)   # or fixed threshold

# PL algorithm
res = PLIrt().fit(binary, subject_ids, item_ids)
```

# 4. Bootstrap to Estimate Uncertainty

While the basic algorithm already reports its own uncertainty, we sometimes want an alternative, model-agnostic way to
estimate it. By resampling the data and refitting, we let the spread of the
point estimates across bootstrap replicates speak for itself.

```python
from drive_irt.irt import BootstrapIRT

bfit = BootstrapIRT(
    BetaIrt(epochs=500, seed=0),
    n_boot=200,
).fit(response_matrix, subject_ids, item_ids)
```

`bfit` is a plain fit of the base model — same point estimates, fields, and
methods — with `score_uncertainty` / `difficulty_uncertainty` swapped for the
bootstrap std instead of the base model's posterior std.

# 5. Ensemble Multiple Seeds

Combines many seed fits into one ranking. Seeds are aligned onto the
first seed's scale.

```python
from drive_irt.ensemble import EnsembleIRT

results = [
    PLIrt(fix_discrimination=False, seed=s).fit(binary, subject_ids, item_ids)
    for s in range(5)
]
board = EnsembleIRT(results)
```

`board.subjects` / `board.items` are DataFrames with the per-fit columns
(`score` / `difficulty`, `_std`, `rank`) plus the ensemble-only additions:

| column | meaning |
|---|---|
| `rank_lo`, `rank_hi` | Monte-Carlo rank band |
| `rank_spread` | max − min rank across seeds (0 = stable) |

`board.write("ranking.json")` dumps `n_seeds` and both tables.

# 6. ELO Scale

Raw IRT scores land on an arbitrary scale. `EloScale` pins two anchor subjects to
two fixed Elo endpoints; the affine through them puts any fit on the Elo scale.
The anchors must exist in the fit, have different scores, and keep the low → high
order.

```python
from drive_irt.elo_scale import EloScale

scale = EloScale(
    anchor_low="model_0",   # → elo_low  (default 1000)
    anchor_high="model_1",  # → elo_high (default 1600)
)
```

One `scale` applies to every fit type:

```python
# basic IRT — rescale a single fit
res = BetaIrt().fit(response_matrix, subject_ids, item_ids)
res = scale.apply(res)

# bootstrap IRT — same call; uncertainties rescale with the scores
bfit = scale.apply(BootstrapIRT(BetaIrt()).fit(response_matrix, subject_ids, item_ids))

# ensemble IRT — pass it in; every seed is aligned onto the Elo scale
board = EnsembleIRT(results, scale=scale)
board = EnsembleIRT.from_directory("runs/", scale=scale)
```

# 7. Debug Goodness of Fit

Every fit carries a `self_test`, and the ensemble adds a cross-seed check on top.

Per-fit — `self_test(...)` returns a report of the confident-violation rate
(confident orderings contradicted by the data; lower is better). Pass the same
`(response_matrix, subject_ids, item_ids)` you fit on. `print(report)` renders
the human-readable block:

```python
report = res.self_test(binary, subject_ids, item_ids)
print(report)             # human-readable block

report.violation_rate     # contradicted / observed
report.possible_rate      # disjoint-CI / observed
report.conditional_rate   # violations / possible
report.worst_subjects(k=5)
report.worst_items(k=5)
```

`print(report)` could look like this:

```
IRT self-test — BetaIrtPosteriorSummary, continuous matrix (40 subjects x 120 items, 4800 observed cells)

  Confident violations (graded g-tilde):  rate 0.0208  of  possible 0.7090  (3403/4800 cells have disjoint CIs)
    conditional rate (violations among possible): 0.0293
    worst subjects: subject_32=5.11, subject_37=5.11, subject_24=4.95, subject_6=4.74, subject_23=4.74
    worst items:    item_112=1.29, item_62=1.28, item_46=1.27, item_54=1.25, item_57=1.25

  Verdict: adequate — a few confident violations to inspect
```

Cross-seed — an `EnsembleIRT` board also runs `self_test()` (no arguments): a
stable ranking barely moves across seeds. It reports the per-id rank spread.

```python
report = board.self_test()
print(report)

report.subjects.n_stable   # ids that never change rank
report.subjects.movers     # [(id, rank, rank_spread), ...] worst first
```

`print(report)` looks like this (a 4-seed Beta-IRT ensemble on the synthetic board):

```
Rank spread across 4 seeds (max - min rank)
  subjects: mean 0.15, max 2, stable (spread=0) 35/40
    subject_4: rank 26 (±2 across seeds)
    subject_9: rank 20 (±1 across seeds)
    subject_25: rank 19 (±1 across seeds)
  items: mean 1.47, max 6, stable (spread=0) 30/120
    item_1: rank 25 (±6 across seeds)
    item_111: rank 18 (±4 across seeds)
    item_32: rank 11 (±4 across seeds)

  Verdict: weak — many ids change rank across seeds
```

# 8. Hyperparameter tuning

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

# 9. Tutorials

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

# 10. Documentation

The Sphinx documentation lives under [docs/](docs/).

```bash
uv sync --group docs
uv run sphinx-build -b html docs docs/_build/html   # build
python -m http.server -d docs/_build/html           # preview at http://localhost:8000
```

Pushing to `main` builds and deploys to GitHub Pages via
[.github/workflows/deploy-docs.yml](.github/workflows/deploy-docs.yml).
