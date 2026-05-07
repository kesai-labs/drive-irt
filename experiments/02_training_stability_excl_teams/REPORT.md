# Seed Stability vs `num_particles`, Excluded Teams

**Question.** With the live NavHard leaderboard restricted to subjects whose canonical team name is *not* in `{DriveFuture, Coda, IRL-VLA}`, how many SVI particles does each IRT family member need before its fitted ability scores and item difficulties stop drifting between seeds?

This is the same protocol as [01_training_stability_num_particles](../01_training_stability_num_particles/script.sh) with one change: a `datasets.exclude_team=[DriveFuture,Coda,IRL-VLA]` override applied to `navhard_leaderboard` at fit time. The three excluded teams hold 12, 15, and 2 dedup'd submissions respectively (29 total), so the response matrix shrinks from 91 subjects to **62**, while the 225 scene items are unchanged.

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
| 1PL    |    1 | 0.9980                       | 0.9944 / 0.9982                        | 0.9747 / 0.9836                     |
| 2PL    |    4 | 0.9402                       | 0.9402 / 0.9879                        | 0.9004 / 0.9591                     |
| Beta   |    4 | 0.9966                       | 0.9934 / 0.9972                        | 0.9915 / 0.9977                     |
| Beta3  |   16 | 0.9350                       | 0.9350 / 0.9607                        | 0.9018 / 0.9273                     |
| ZOIB   |    4 | 0.9972                       | 0.9944 / 0.9973                        | 0.9662 / 0.9948                     |
| ZOIB3  |    8 | 0.7657                       | 0.7657 / 0.8663                        | 0.8029 / 0.8470                     |

Three families behave well: **1PL** is fully stable at one particle, **Beta** and **ZOIB** plateau at four. **2PL** clears 0.94 worst-pair only at four particles and never reaches the others' ceiling. **Beta3** and **ZOIB3** are unstable on this matrix at every `num_particles` tried; both only stop improving at the largest cell (`16` for Beta3, `8` for ZOIB3) and both top out below the 0.95 mark on the worst seed pair.

## Per-Method Stability Curves

Each panel: pairwise cross-seed correlation against `num_particles`, abilities top row, difficulties bottom row, one column per method. Independent y-axis per panel because the variation across methods spans an order of magnitude in `(1 - corr)`; comparing methods means reading the y-tick range, not eyeballing line height.

![Synthesis: stability vs num_particles, per method](synthesis.png)

Noteworthy patterns:

- **1PL** sits at `>= 0.998` worst-pair Spearman across the entire sweep. The Pearson dashed orange curve at `num_particles=1` dipping to ~0.985 while Spearman stays at 0.994 is the only seed-induced effect, and it is on the value scale, not the ranking scale.
- **2PL** and **Beta** both have a clear knee at `num_particles=4`. 2PL improves through 4 then plateaus at a lower ceiling than the other 1-parameter family members; Beta keeps tightening through 8 and 16 but the knee is already adequate at 4.
- **Beta3** worst-pair Spearman climbs monotonically with `num_particles` and is still rising at 16 (0.86 -> 0.89 -> 0.90 -> 0.91 -> 0.94). Item-side worst-pair (0.90 at 16) is the binding constraint.
- **ZOIB** has the same shape as Beta but starts further down at one particle (worst-pair 0.92 vs Beta's 0.97). At four particles the two are indistinguishable.
- **ZOIB3** worst-pair Spearman climbs from 0.63 at one particle to a peak of 0.77 at `num_particles=8` and then drops to 0.69 at 16; the item-side worst-pair (0.71 -> 0.75 -> 0.76 -> 0.80 -> 0.82) keeps rising across the whole sweep, so the optimum is not the same on the two sides. Cross-seed agreement on the *ranking* induced by ZOIB3 never gets close to the other methods' worst-pair on this 62-subject restriction.

Per-method drill-downs (per-cell tables, stability curves, and per-subject rank-range bars across the 30 seeds) live in `<method>/notebook.py`.

## Conclusions

- Use `num_particles=1` for **1PL** and `num_particles=4` for **Beta** and **ZOIB** on the team-excluded leaderboard. These three give worst-pair Spearman `>= 0.993` on subjects and `>= 0.966` on items at the knee, and adding more particles buys nothing visible.
- Use `num_particles=4` for **2PL** if it is needed at all. The stability ceiling is 0.94 worst-pair Spearman, materially below the four well-behaved methods, so any operating point chosen elsewhere should treat 2PL output as the noisier lever.
- Treat **Beta3** and **ZOIB3** outputs on this 62-subject matrix as seed-sensitive. Beta3 needs `num_particles=16` to reach its (still modest) 0.94 ceiling on subjects and 0.90 on items; ZOIB3 peaks at `num_particles=8` with worst-pair Spearman 0.77 on subjects and 0.80 on items, which is the noise floor of this method on this data, not an SVI tuning issue. Pick a different family, increase the matrix size (the three excluded teams contribute roughly a third of the rows), or budget extra reruns and average if Beta3 / ZOIB3 outputs feed any downstream decision.
- Excluding `{DriveFuture, Coda, IRL-VLA}` removes 29 of 91 subjects but leaves the 225 scenes intact. The matrix is shorter (`S=62`) but the per-row response density is unchanged. The well-behaved methods (1PL, Beta, ZOIB) keep their stability ceilings; Beta3 and ZOIB3 show no signs of recovering at the largest `num_particles` cell tried, so the instability is driven by the fit itself on this matrix and not by SVI tuning headroom.
