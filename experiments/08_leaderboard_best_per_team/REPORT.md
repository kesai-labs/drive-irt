# Chess-Elo Leaderboard, Best Submission Per Team

**Question.** What does each IRT family's per-team chess-Elo leaderboard look like once same-team submissions collapse to a single best entry, with rank uncertainty bands aggregated across 20 seeds?

The dataset filter `datasets.best_per_team=true` keeps only the highest-mean-score submission per canonical team name. Every other YAML default for `navhard_leaderboard` stays in place (dedup, exclude_submission, team_names_conversion, number_submissions). The matrix shrinks from 91 dedup'd submissions to one row per team, while the 225 scene items are unchanged.

## Protocol

For each method in `{1PL, 2PL, Beta, Beta3, ZOIB, ZOIB3}`:

- 20 seeds (`range(0, 20)`), `num_particles=16` (YAML default), all other algorithm knobs at their YAML defaults including `average_iterate_tail_percentage=0.025` and `clip_norm=10.0`. This is the production configuration.
- Per-seed runs land at `outputs/experiments/08_leaderboard_best_per_team/<method>/sweep/<job>/` with `ranking.csv` and `item_params.csv`.
- `alpasim_metric.leaderboard.Leaderboard` reads the per-seed runs, LSQ-aligns each non-anchor seed onto the anchor seed's scale, pins `anchor_low` (lowest-score subject in the anchor seed) to `elo_low=1000` and `anchor_high` (highest-score) to `elo_high=1600`, and aggregates per-team `score`, `score_std`, `rank`, `rank_lo`, `rank_hi`.
- Rank bands use `rank_spread_method=monte_carlo` with 10000 draws per team and `uncertainty=total` (posterior plus between-seed variance, via the law of total variance).

Run: [script.sh](script.sh) (top-level wrapper) or any per-method `script.sh`. Aggregation and plots: [leaderboard.py](leaderboard.py).

Outputs:
- `subjects_<method>.csv`: chess-Elo subject table (one row per team, sorted best-first), with `subject_id`, `team_name`, `score`, `score_std`, `rank`, `rank_lo`, `rank_hi`.
- `items_<method>.csv`: chess-Elo item table (sorted hardest-first).
- `leaderboard_<method>.png`: horizontal errorbar plot, chess-Elo score on the x-axis with `score_std` whiskers, teams sorted top-down by Elo.

## Headline

_Filled in after the sweep + leaderboard run._

## Conclusions

- _Filled in after the sweep + leaderboard run._
