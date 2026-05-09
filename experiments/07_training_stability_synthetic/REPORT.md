# Seed Stability vs `num_particles`, Synthetic

**Question.** With every YAML knob at its default (in particular `average_iterate_tail_percentage=0.025` and `clip_norm=10.0` left in place), how stable are the fitted ability scores and item difficulties between seeds on the zero-one-inflated synthetic dataset? Companion to [05_training_stability_default_yaml](../05_training_stability_default_yaml/REPORT.md): same protocol on a different response matrix. exp05 measures the seed stability you get under the production configuration on the live NavHard leaderboard; exp07 asks whether that stability ranking transfers to known-corrupted synthetic noise where the data-generating process is pinned.

The matrix is 30 subjects by 120 items (`datasets=synthetic_zero_one_inflated`: 1PL Beta-IRT base draw with 15% i.i.d. zero-spike and 1% i.i.d. one-spike layered on top). Ground-truth $\theta^\star$ and $\beta^\star$ live in $(-1, 1)$; the inflation is i.i.d. across cells.

## Protocol

For each method in `{1PL, 2PL, Beta, Beta3, ZOIB, ZOIB3}`:

- Sweep `num_particles` over `{1, 2, 4, 8, 16}` and seed over `range(0, 20)`, giving 100 fits per method, 600 in total.
- Every YAML default kept, including:
  - `ranking_algorithms.average_iterate_tail_percentage=0.025` (iterate-average the surfaced guide params over the last 2.5% of epochs to cancel SVI gradient noise).
  - `ranking_algorithms.clip_norm=10.0` (per-step gradient norm clip; absorbs rare exploding-gradient draws the Beta likelihood can produce).
- Per `num_particles` cell, form the `(S, 20)` ability matrix and `(N, 20)` difficulty matrix, take the off-diagonal of the `20 x 20` seed-by-seed correlation matrix, and report the `min` (worst pair) and `mean` (typical pair) of pairwise Pearson and Spearman, on raw values and on per-seed rank vectors. Higher is better; `+1.0` means seed-to-seed agreement is exact.

Run: [script.sh](script.sh) (top-level wrapper) or any of the per-method `script.sh` files. Aggregation: [aggregate.py](aggregate.py); per-method drill-downs: `<method>/notebook.py`.

Outputs:
- `summary_subjects.csv`, `summary_items.csv`: per `(method, num_particles)` stability rows.
- `knee.csv`: cheapest `num_particles` whose worst-pair Spearman on subject ability is within 0.005 of the best cell, per method.
- `synthesis.png`: 2x6 grid of stability vs `num_particles`.

## Headline

_Filled in after the sweep + aggregate run._
