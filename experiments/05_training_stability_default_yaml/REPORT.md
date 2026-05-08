# Seed Stability vs `num_particles`, Default YAML

**Question.** With every YAML knob at its default (in particular `average_iterate_tail_percentage=0.025` and `clip_norm=10.0` left in place), how stable are the fitted ability scores and item difficulties between seeds? This is the production configuration; [01_training_stability_num_particles](../01_training_stability_num_particles/script.sh) strips both knobs to expose Monte Carlo gradient noise as the only source of seed-to-seed variation, while exp05 measures the stability you actually get when running each method out of the box.

The matrix is 91 subjects (every dedup'd leaderboard submission) by 225 scenes, identical to exp01.

## Protocol

For each method in `{1PL, 2PL, Beta, Beta3, ZOIB, ZOIB3}`:

- Sweep `num_particles` over `{1, 2, 4, 8, 16}` and seed over `range(0, 30)`, giving 150 fits per method, 900 in total.
- Every YAML default kept, including:
  - `ranking_algorithms.average_iterate_tail_percentage=0.025` (iterate-average the surfaced guide params over the last 2.5% of epochs to cancel SVI gradient noise).
  - `ranking_algorithms.clip_norm=10.0` (per-step gradient norm clip; absorbs rare exploding-gradient draws the Beta likelihood can produce).
- Per `num_particles` cell, form the `(S, 30)` ability matrix and `(N, 30)` difficulty matrix, take the off-diagonal of the `30 x 30` seed-by-seed correlation matrix, and report the `min` (worst pair) and `mean` (typical pair) of pairwise Pearson and Spearman, on raw values and on per-seed rank vectors. Higher is better; `+1.0` means seed-to-seed agreement is exact.

Run: [script.sh](script.sh) (top-level wrapper) or any of the per-method `script.sh` files. Aggregation: [aggregate.py](aggregate.py); per-method drill-downs: `<method>/notebook.py`.

Outputs:
- `summary_subjects.csv`, `summary_items.csv`: per `(method, num_particles)` stability rows.
- `knee.csv`: cheapest `num_particles` whose worst-pair Spearman on subject ability is within 0.005 of the best cell, per method.
- `synthesis.png`: 2x6 grid of stability vs `num_particles`.

## Headline

_Filled in after the sweep + aggregate run._
