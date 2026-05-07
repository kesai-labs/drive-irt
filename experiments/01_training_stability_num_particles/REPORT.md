# Seed Stability vs `num_particles`

**Question.** On the live NavHard leaderboard, how many SVI particles does each IRT family member need before its fitted ability scores and item difficulties stop drifting between seeds?

The matrix is 91 subjects (every dedup'd leaderboard submission) by 225 scenes. The companion sweep [02_training_stability_excl_teams](../02_training_stability_excl_teams/script.sh) repeats this protocol on the same matrix with `{DriveFuture, Coda, IRL-VLA}` (29 subjects, ~32% of the rows) dropped, to test whether stability ceilings are matrix-size dependent.

## Protocol

For each method in `{1PL, 2PL, Beta, Beta3, ZOIB, ZOIB3}`:

- Sweep `num_particles` over `{1, 2, 4, 8, 16}` and seed over `range(0, 30)`, giving 150 fits per method, 900 in total.
- All YAML defaults kept except two SVI knobs that mask seed variance and so are stripped to expose Monte Carlo gradient noise as the only thing varying between seeds:
  - `ranking_algorithms.average_iterate_tail_percentage=null` (use the final SVI iterate, no tail averaging across the last 2.5% of epochs).
  - `ranking_algorithms.clip_norm=10000.0` (effectively disable per-step gradient norm clipping; the YAML default of 10.0 hides part of the seed-induced variance).
- Per `num_particles` cell, form the `(S, 30)` ability matrix and `(N, 30)` difficulty matrix, take the off-diagonal of the `30 x 30` seed-by-seed correlation matrix, and report the `min` (worst pair) and `mean` (typical pair) of pairwise Pearson and Spearman, on raw values and on per-seed rank vectors. Higher is better; `+1.0` means seed-to-seed agreement is exact. The `min` is the operating-point indicator (how bad a single rerun can look); the `mean` is typical.

Run: [script.sh](script.sh) (top-level wrapper) or any of the per-method `script.sh` files. Aggregation: [aggregate.py](aggregate.py); per-method drill-downs: `<method>/notebook.py`.

Outputs:
- `summary_subjects.csv`, `summary_items.csv`: per `(method, num_particles)` stability rows.
- `knee.csv`: cheapest `num_particles` whose worst-pair Spearman on subject ability is within 0.005 of the best cell, per method.
- `synthesis.png`: 2x6 grid below.

## Headline

Per-method operating point. **Knee** is the cheapest `num_particles` whose worst-pair Spearman on subject ability is within 0.005 of the best cell observed in the sweep. **Best Min Spearman** is that ceiling. Numbers in parentheses are Pearson on raw values at the same cell, included to flag scale drift that rank correlation hides.

| Method | Knee | Best Min Spearman (Subjects) | At Knee, Min/Mean Spearman (Subjects) | At Knee, Min/Mean Spearman (Items) |
|--------|-----:|-----------------------------:|---------------------------------------:|------------------------------------:|
| 1PL    |    1 | 0.9983                       | 0.9969 / 0.9985                        | 0.9671 / 0.9885                     |
| 2PL    |   16 | 0.9652                       | 0.9652 / 0.9933                        | 0.9164 / 0.9690                     |
| Beta   |    4 | 0.9976                       | 0.9950 / 0.9978                        | 0.9906 / 0.9980                     |
| Beta3  |    8 | 0.9297                       | 0.9297 / 0.9609                        | 0.9314 / 0.9474                     |
| ZOIB   |    4 | 0.9985                       | 0.9959 / 0.9980                        | 0.9606 / 0.9921                     |
| ZOIB3  |    8 | 0.7922                       | 0.7922 / 0.8907                        | 0.8412 / 0.8869                     |

Three families behave well: **1PL** is fully stable at one particle, **Beta** and **ZOIB** plateau at four. **2PL** only reaches its (lower) ceiling at the largest cell tried, `num_particles=16`, so it is the noisiest of the three single-skill families on this matrix. **Beta3** and **ZOIB3** are unstable on this matrix at every `num_particles` tried; both top out below the 0.95 mark on the worst seed pair.

## Per-Method Stability Curves

Each panel: pairwise cross-seed correlation against `num_particles`, abilities top row, difficulties bottom row, one column per method. Independent y-axis per panel because the variation across methods spans an order of magnitude in `(1 - corr)`; comparing methods means reading the y-tick range, not eyeballing line height.

![Synthesis: stability vs num_particles, per method](synthesis.png)

Noteworthy patterns:

- **1PL** sits at `>= 0.997` worst-pair Spearman across the entire sweep on subjects. The Pearson dashed orange curve at `num_particles=1` dipping to ~0.997 while the higher cells climb to 0.999 is the only seed-induced effect, and it is on the value scale, not the ranking scale.
- **2PL** worst-pair Spearman on subjects sits at 0.90 to 0.93 for `num_particles in {1, 2, 4, 8}` and only jumps to 0.965 at `num_particles=16`. Item-side worst-pair shows the same shape, climbing from 0.84 at one particle to 0.92 at 16. The discrimination parameter is what is buying the extra noise relative to 1PL.
- **Beta** has a clean knee at `num_particles=4` (worst-pair Spearman 0.995 on subjects, 0.991 on items) and keeps tightening through 8 and 16; the gain past four is marginal.
- **Beta3** worst-pair Spearman on subjects plateaus at 0.92 to 0.93 for `num_particles in {1, 2, 4, 8, 16}` and never breaks through. Item-side worst-pair climbs monotonically (0.89 -> 0.91 -> 0.92 -> 0.93 -> 0.94) and is the binding constraint at the smaller cells.
- **ZOIB** has the same shape as Beta and a slightly higher ceiling at `num_particles=16` (0.9985 worst-pair Spearman on subjects). At four particles the two families are indistinguishable.
- **ZOIB3** worst-pair Spearman on subjects climbs from 0.68 at one particle to a peak of 0.79 at `num_particles=8` and then drops to 0.77 at 16; item-side worst-pair (0.76 -> 0.81 -> 0.84 -> 0.84 -> 0.85) keeps rising through 16. Cross-seed agreement on the *ranking* induced by ZOIB3 never gets close to the other methods' worst-pair on this 91-subject matrix.

Per-method drill-downs (per-cell tables, stability curves, and per-subject rank-range bars across the 30 seeds) live in `<method>/notebook.py`.

## Conclusions

- Use `num_particles=1` for **1PL** and `num_particles=4` for **Beta** and **ZOIB** on the live NavHard leaderboard. These three give worst-pair Spearman `>= 0.995` on subjects and `>= 0.961` on items at the knee, and adding more particles buys nothing visible.
- Use `num_particles=16` for **2PL** if it is needed at all. The stability ceiling is 0.97 worst-pair Spearman on subjects, materially below the four well-behaved methods, and the cheaper cells (1 to 8 particles) are still in the 0.90 to 0.93 worst-pair range on subjects. Treat 2PL output as the noisier lever on this matrix.
- Treat **Beta3** and **ZOIB3** outputs on this 91-subject matrix as seed-sensitive. Beta3 plateaus around 0.93 worst-pair Spearman on subjects from `num_particles=8` onward; ZOIB3 peaks at `num_particles=8` with worst-pair Spearman 0.79 on subjects and 0.84 on items. Pick a different family or budget extra reruns and average if Beta3 / ZOIB3 outputs feed any downstream decision.
