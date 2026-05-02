# 1. 01_1pl_prototype


- [1. 01\_1pl\_prototype](#1-01_1pl_prototype)
  - [1.1. device\_benchmark](#11-device_benchmark)
  - [1.2. hp\_search\_pyirt](#12-hp_search_pyirt)
  - [1.3. hp\_search](#13-hp_search)
  - [1.4. explore\_navhard](#14-explore_navhard)
  - [1.5. seed\_stability](#15-seed_stability)
  - [1.6. tail\_averaging\_seed\_stability](#16-tail_averaging_seed_stability)
  - [1.7. rank\_stability](#17-rank_stability)
  - [1.8. rank\_stability\_old\_leaderboard](#18-rank_stability_old_leaderboard)
  - [1.9. rank\_change](#19-rank_change)
  - [1.10. leaderboard](#110-leaderboard)
  - [1.11. mcmc\_hp](#111-mcmc_hp)
  - [1.12. leaderboard\_best\_per\_team](#112-leaderboard_best_per_team)
  - [1.13. fit\_accuracy](#113-fit_accuracy)

A first end-to-end pass at 1PL-IRT (Rasch) ranking on NavHard, asking the basic questions you should ask before trusting any latent-variable leaderboard: is the fit reasonable, are the estimates stable, do they actually disagree with the simple baseline, and how do those answers shift under different framings of the data.

Each sub-experiment is a self-contained directory (marimo notebook plus the bash scripts that produce its inputs). Run them in the order below. Each script sets a unique Hydra `experiment_name` so outputs land in `outputs/experiments/01_1pl_prototype/<sub_experiment>/<sweep>/`.

## 1.1. device_benchmark

Wall-time sweep over `device` $\times$ `epochs` on the synthetic dataset (`n_subjects=20`, `n_items=100`), to settle whether the 1PL fit is worth pushing to GPU at this problem size.

| device | epochs | walltime (s) |
| ------ | -----: | -----------: |
| cpu    |    200 |         7.06 |
| cpu    |   1000 |        13.46 |
| cpu    |   5000 |        42.42 |
| cpu    |  20000 |       152.92 |
| cuda   |    200 |        10.01 |
| cuda   |   1000 |        22.45 |
| cuda   |   5000 |        87.37 |
| cuda   |  20000 |       324.12 |

**Finding:** on this machine CPU is roughly 2x faster than CUDA across the full epoch range, and the gap widens with epochs rather than closing. Similar finding when sweep over many seeds.

## 1.3. hp_search

Our own implementation of 1PL.

| job | epochs | lr   | lr_decay | priors       | loss        |
| --- | ------ | ---- | -------- | ------------ | ----------- |
| 92  | 5000   | 0.1  | 0.995    | vague        | 5840.291992 |
| 74  | 2000   | 0.1  | 0.995    | vague        | 5840.296875 |
| 56  | 1000   | 0.1  | 0.995    | vague        | 5840.392578 |
| 38  | 500    | 0.1  | 0.995    | vague        | 5843.233887 |
| 72  | 2000   | 0.1  | 0.999    | vague        | 5843.631348 |
| 90  | 5000   | 0.1  | 0.999    | vague        | 5843.631348 |
| 36  | 500    | 0.1  | 0.999    | vague        | 5846.697266 |
| 54  | 1000   | 0.1  | 0.999    | vague        | 5847.96582  |
| 18  | 200    | 0.1  | 0.999    | vague        | 5850.882324 |
| 20  | 200    | 0.1  | 0.995    | vague        | 5867.352051 |
| 3   | 100    | 0.1  | 0.995    | hierarchical | 5891.78418  |
| 1   | 100    | 0.1  | 0.999    | hierarchical | 5904.705566 |
| 97  | 5000   | 0.01 | 0.999    | hierarchical | 5927.637207 |
| 79  | 2000   | 0.01 | 0.999    | hierarchical | 5927.637207 |
| 61  | 1000   | 0.01 | 0.999    | hierarchical | 5928.958496 |
| 39  | 500    | 0.1  | 0.995    | hierarchical | 5940.63623  |
| 21  | 200    | 0.1  | 0.995    | hierarchical | 5940.63623  |
| 96  | 5000   | 0.01 | 0.999    | vague        | 5944.603027 |
| 55  | 1000   | 0.1  | 0.999    | hierarchical | 5955.414551 |
| 57  | 1000   | 0.1  | 0.995    | hierarchical | 5964.79541  |
| 93  | 5000   | 0.1  | 0.995    | hierarchical | 5964.79541  |
| 75  | 2000   | 0.1  | 0.995    | hierarchical | 5964.79541  |
| 77  | 2000   | 0.1  | 0.975    | hierarchical | 5965.177246 |
| 95  | 5000   | 0.1  | 0.975    | hierarchical | 5965.177246 |
| 59  | 1000   | 0.1  | 0.975    | hierarchical | 5965.177246 |
| 41  | 500    | 0.1  | 0.975    | hierarchical | 5965.177734 |
| 19  | 200    | 0.1  | 0.999    | hierarchical | 5967.0625   |
| 37  | 500    | 0.1  | 0.999    | hierarchical | 5967.0625   |
| 23  | 200    | 0.1  | 0.975    | hierarchical | 5969.707031 |
| 91  | 5000   | 0.1  | 0.999    | hierarchical | 5970.550781 |

## 1.4. explore_navhard

The data is complete.

## 1.5. seed_stability

Grid search over `epochs`, `num_particles`, `lr`, `lr_decay` with 20 seeds per cell ([seed_sweep.sh](seed_stability/seed_sweep.sh)). For each config the notebook ([seed_stability.py](seed_stability/seed_stability.py)) computes pairwise cross-seed correlations of subject scores and reports `avg_loss`, `{min,mean}_pearson`, `{min,mean}_spearman`. Pearson is invariant to the 1PL shift indeterminacy and tracks point-estimate noise; Spearman picks up rank flips that matter for the leaderboard.

|     | epochs | num_particles | lr  | lr_decay | n_seeds | avg_loss      | min_pearson  | mean_pearson | min_spearman | mean_spearman |
| --- | ------ | ------------- | --- | -------- | ------- | ------------- | ------------ | ------------ | ------------ | ------------- |
| 6   | 1000   | 8             | 0.1 | 0.995    | 20      | 5859.30595695 | 0.9997851718 | 0.9999046091 | 0.9983596114 | 0.9987659785  |
| 32  | 2000   | 8             | 0.1 | 0.975    | 20      | 5936.15190425 | 0.9973025912 | 0.9994731384 | 0.9983118331 | 0.9987810664  |
| 33  | 1000   | 8             | 0.1 | 0.975    | 20      | 5936.1825683  | 0.9972792925 | 0.9994706751 | 0.9983118331 | 0.9987816531  |
| 34  | 500    | 8             | 0.1 | 0.975    | 20      | 5936.3616211  | 0.9972792925 | 0.9994683383 | 0.9983118331 | 0.9987819884  |
| 16  | 1000   | 8             | 0.1 | 0.99     | 20      | 5876.094165   | 0.9999213784 | 0.999962372  | 0.9982799809 | 0.9987838325  |
| 15  | 2000   | 8             | 0.1 | 0.99     | 20      | 5875.94704585 | 0.9999344616 | 0.9999680603 | 0.9982640548 | 0.9987853413  |
| 4   | 2000   | 8             | 0.1 | 0.995    | 20      | 5858.82968735 | 0.9998975961 | 0.9999753619 | 0.9982481287 | 0.9987915646  |
| 39  | 1000   | 4             | 0.1 | 0.975    | 20      | 5946.1275634  | 0.9944497755 | 0.9988523942 | 0.9981844243 | 0.9986949816  |
| 37  | 2000   | 4             | 0.1 | 0.975    | 20      | 5945.9510986  | 0.9944497719 | 0.9988508541 | 0.9981844243 | 0.9986948978  |
| 41  | 500    | 4             | 0.1 | 0.975    | 20      | 5946.57932115 | 0.9944580255 | 0.9988375801 | 0.9981844243 | 0.9986946463  |

## 1.6. tail_averaging_seed_stability

Replaces py-irt's lowest-loss snapshot with an iterate average of the guide params over the last X% of epochs (`average_iterate_tail_percentage` in [one_pl_irt.py](../../alpasim_metric/ranking_algorithms/one_pl_irt.py)). Under stochastic ELBO, the lowest-loss step is the luckiest noise draw, not the best estimate of the variational mean.

[tail_averaging_seed_sweep.sh](tail_averaging_seed_stability/tail_averaging_seed_sweep.sh) holds the 1.5 winner fixed and varies `average_iterate_tail_percentage` over {null, 0.025, 0.05, 0.1, 0.2}, 20 seeds per cell. The empty bottom row is `null` (the py-irt-style snapshot baseline).

| average_iterate_tail_percentage | n_seeds | avg_loss      | min_pearson  | mean_pearson | min_spearman | mean_spearman | route_min_pearson | route_mean_pearson | route_min_spearman | route_mean_spearman |
| ------------------------------- | ------- | ------------- | ------------ | ------------ | ------------ | ------------- | ----------------- | ------------------ | ------------------ | ------------------- |
| 0.025                           | 20      | 5858.9021484  | 0.9999454087 | 0.9999610648 | 0.9982640548 | 0.9987771268  | 0.9999281369      | 0.9999755385       | 0.9869068689       | 0.9901870606        |
| 0.05                            | 20      | 5858.9302246  | 0.9999445835 | 0.9999610931 | 0.9982640548 | 0.9987815693  | 0.9999276077      | 0.9999753587       | 0.9866750948       | 0.9901877592        |
| 0.1                             | 20      | 5858.9656005  | 0.999946909  | 0.9999624898 | 0.9981844243 | 0.9987996748  | 0.9999279674      | 0.9999748573       | 0.9867024863       | 0.9901837281        |
| 0.2                             | 20      | 5859.02622075 | 0.9999514278 | 0.9999659021 | 0.9982640548 | 0.998810823   | 0.9999279669      | 0.9999741146       | 0.9866097767       | 0.990203928         |
|                                 | 20      | 5859.30595695 | 0.9997851718 | 0.9999046091 | 0.9983596114 | 0.9987659785  | 0.9998920362      | 0.9999601545       | 0.9865971344       | 0.9902040666        |

**Findings:**

- `min_pearson` rises from 0.99979 to ~0.99995, roughly 4x less worst-pair noise in (1 - corr). Middle-item jitter, fixed.
- `min_spearman` is flat at ~0.9982 across all settings. Rank flips are structural, not SVI noise.
- Tail width 0.025 vs 0.2 is indistinguishable. Default 0.1.

## 1.7. rank_stability

How many positions does each subject's leaderboard slot drift across seeds at the default config? 1.5 and 1.6 measured cross-seed correlation of the score and difficulty vectors; this one ranks within each seed and looks at the rank itself.

[rank_sweep.sh](rank_stability/rank_sweep.sh) runs 30 seeds at the YAML defaults. The notebook ([rank_stability.py](rank_stability/rank_stability.py)) ranks subjects (1 = best) and routes (1 = hardest) within each seed, then per item reports:

- `min`, `mean`, `max` rank across the 30 seeds, drawn as a vlines chart sorted by mean rank.
- A histogram of the rank spread `max - min`. A spike at 0 = item never moved; a long right tail = a handful of items can swing many positions.

|                       | min | mean          | max | spread |
| --------------------- | --- | ------------- | --- | ------ |
| HistVLA-4             | 1   | 1             | 1   | 0      |
| Coda-14               | 2   | 2             | 2   | 0      |
| DriveFuture-12        | 3   | 3             | 3   | 0      |
| WMAA-5                | 4   | 4.3           | 5   | 1      |
| Coda-13               | 4   | 4.7           | 5   | 1      |
| Coda-11               | 6   | 6             | 6   | 0      |
| WMAA-2                | 7   | 7             | 7   | 0      |
| Davar-10              | 8   | 8             | 8   | 0      |
| HistVLA-1             | 9   | 9.3666666667  | 10  | 1      |
| Coda-12               | 9   | 9.6333333333  | 10  | 1      |
| HistVLA-2             | 11  | 11            | 11  | 0      |
| WMAA-1                | 12  | 12            | 12  | 0      |
| Davar-9               | 13  | 13            | 13  | 0      |
| DrivoR-5              | 14  | 14.4666666667 | 15  | 1      |
| Davar-11              | 14  | 14.5333333333 | 15  | 1      |
| GuideFlow-1           | 16  | 16.8          | 18  | 2      |
| HistVLA-3             | 16  | 17.1          | 18  | 2      |
| Coda-10               | 16  | 17.1          | 18  | 2      |
| DrivoR-2              | 19  | 19            | 19  | 0      |
| IRL-VLA-1             | 20  | 20            | 20  | 0      |
| Davar-8               | 21  | 21.3666666667 | 22  | 1      |
| Davar-7               | 21  | 21.6333333333 | 22  | 1      |
| DrivoR-1              | 23  | 23.4333333333 | 24  | 1      |
| DrivoR-7              | 23  | 23.5666666667 | 24  | 1      |
| Turing-1              | 25  | 25.4666666667 | 26  | 1      |
| PFTW-2                | 25  | 25.5333333333 | 26  | 1      |
| RAP-2                 | 27  | 27            | 27  | 0      |
| Turing-4              | 28  | 29.4333333333 | 31  | 3      |
| Coda-15               | 28  | 29.4333333333 | 31  | 3      |
| PFTW-1                | 28  | 29.5          | 31  | 3      |
| Davar-6               | 28  | 29.6333333333 | 31  | 3      |
| Westwell-2            | 32  | 33.2666666667 | 35  | 3      |
| SimScale-2            | 32  | 33.5333333333 | 35  | 3      |
| Westwell-1            | 32  | 33.5666666667 | 35  | 3      |
| Coda-8                | 32  | 33.6333333333 | 35  | 3      |
| Coda-9                | 36  | 36            | 36  | 0      |
| Coda-6                | 37  | 37.8666666667 | 39  | 2      |
| RAP-1                 | 37  | 38            | 39  | 2      |
| Westwell-3            | 37  | 38.1333333333 | 39  | 2      |
| DriveFuture-2         | 40  | 40.4333333333 | 41  | 1      |
| Turing-3              | 40  | 40.5666666667 | 41  | 1      |
| Davar-1               | 42  | 43.4333333333 | 45  | 3      |
| Turing-5              | 42  | 43.4666666667 | 45  | 3      |
| SimScale-3            | 42  | 43.5333333333 | 45  | 3      |
| SimScale-1            | 42  | 43.5666666667 | 45  | 3      |
| Coda-7                | 46  | 47.7333333333 | 50  | 4      |
| DrivoR-8              | 46  | 47.9333333333 | 50  | 4      |
| Turing-6              | 46  | 47.9333333333 | 50  | 4      |
| WMAA-6                | 46  | 48.0666666667 | 50  | 4      |
| ZTRS-1                | 46  | 48.3333333333 | 50  | 4      |
| LTFv6-1               | 51  | 51            | 51  | 0      |
| DriveFuture-7         | 52  | 52.3333333333 | 53  | 1      |
| DriveFuture-4         | 52  | 52.6666666667 | 53  | 1      |
| DriveFuture-3         | 54  | 55.3          | 57  | 3      |
| Coda-1                | 54  | 55.4666666667 | 57  | 3      |
| DriveFuture-11        | 54  | 55.5666666667 | 57  | 3      |
| WMAA-7                | 54  | 55.6666666667 | 57  | 3      |
| DrivoR-6              | 58  | 58.4333333333 | 59  | 1      |
| Turing-2              | 58  | 58.5666666667 | 59  | 1      |
| P-1                   | 60  | 62.3          | 65  | 5      |
| Coda-5                | 60  | 62.4          | 65  | 5      |
| DriveFuture-8         | 60  | 62.4333333333 | 65  | 5      |
| Coda-2                | 60  | 62.5333333333 | 65  | 5      |
| Coda-3                | 60  | 62.6333333333 | 65  | 5      |
| WMAA-4                | 60  | 62.7          | 65  | 5      |
| DrivoR-3              | 66  | 67.5333333333 | 70  | 4      |
| Davar-5               | 66  | 67.7666666667 | 70  | 4      |
| WMAA-3                | 66  | 68.0333333333 | 70  | 4      |
| DriveFuture-10        | 66  | 68.2666666667 | 70  | 4      |
| DrivoR-4              | 66  | 68.4          | 70  | 4      |
| test-3                | 71  | 72            | 73  | 2      |
| Baseline: NavFormer-1 | 71  | 72            | 73  | 2      |
| Coda-4                | 71  | 72            | 73  | 2      |
| DriveFuture-6         | 74  | 74.4666666667 | 75  | 1      |
| Davar-2               | 74  | 74.5333333333 | 75  | 1      |
| DriveFuture-9         | 76  | 76.7666666667 | 78  | 2      |
| Davar-3               | 76  | 77.0666666667 | 78  | 2      |
| Davar-4               | 76  | 77.1666666667 | 78  | 2      |
| test-4                | 79  | 79.5          | 80  | 1      |
| test-1                | 79  | 79.5          | 80  | 1      |
| DriveFuture-1         | 81  | 81            | 81  | 0      |
| ANBC-2                | 82  | 82            | 82  | 0      |
| Baseline: LTF-1       | 83  | 83            | 83  | 0      |
| ANBC-3                | 84  | 84            | 84  | 0      |
| ANBC-1                | 85  | 85            | 85  | 0      |
| test-2                | 86  | 87.3666666667 | 89  | 3      |
| DriveFuture-5         | 86  | 87.4          | 89  | 3      |
| Baseline: MLP-1       | 86  | 87.6          | 89  | 3      |
| static_planner-1      | 86  | 87.6333333333 | 89  | 3      |
| IRL-VLA-2             | 90  | 90            | 90  | 0      |
| Baseline: CV-1        | 91  | 91            | 91  | 0      |


## 1.8. rank_stability_old_leaderboard

Same sweep as 1.7, but on the leaderboard snapshot before `DriveFuture`, `WMAA` and `Coda` joined. Exclusion is handled at the dataset level via the new `exclude_team` field on `NavHardLeaderboard`, so subject_ids and item_ids stay canonical and comparable to 1.7.

[rank_sweep.sh](rank_stability_old_leaderboard/rank_sweep.sh) overrides `datasets.exclude_team=[DriveFuture,WMAA,Coda]` and runs 30 seeds at the default `1pl_irt.yaml`. The notebook ([rank_stability_old_leaderboard.py](rank_stability_old_leaderboard/rank_stability_old_leaderboard.py)) reproduces 1.7's plots; placing the two side by side shows how each remaining subject's min / mean / max rank shifted once the new teams' submissions entered the fit.

## 1.9. rank_change

How does the 1PL leaderboard differ from the simple `avg_epdms` baseline that ranks subjects by their mean per-route score? Per seed we compute `rank_delta = baseline_rank - 1pl_rank`, then average and std across the 30 seeds. Positive `rank_delta`: the 1PL fit promoted this subject relative to the simple average. Negative: it demoted them. `rank_delta_std` is the seed-to-seed wobble of the shift.

[rank_sweep.sh](rank_change/rank_sweep.sh) runs 30 seeds at the default config and excludes `DriveFuture`, `WMAA`, `Coda` so the leaderboard matches the 1.8 snapshot. The notebook ([rank_change.py](rank_change/rank_change.py)) emits a single `RdYlGn`-coloured table sorted ascending by `rank_delta`: subjects 1PL demoted most against `avg_epdms` at the top, subjects 1PL promoted most at the bottom.

## 1.10. leaderboard

Aggregate 30 per-seed 1PL runs into a single chess-Elo leaderboard. Each seed is LSQ-aligned onto a reference seed; two anchor subjects in that reference seed pin the scale (`Baseline: CV-1` to 1000, `RAP-2` to 1600). The `score_std` column is configurable via [leaderboard.yaml](../../alpasim_metric/configs/leaderboard.yaml)'s `uncertainty` key:

- `posterior`: mean posterior variance across seeds (what the IRT fit says about each subject given the data).
- `seed`: between-seed variance (how much the SVI optimiser wandered between random seeds).
- `total`: both combined via the law of total variance.

The rank CI is always the 2.5 / 97.5 percentile of per-seed ranks. [seed_sweep.sh](leaderboard/seed_sweep.sh) runs 30 seeds at the default `1pl_irt.yaml`. The notebook ([leaderboard.py](leaderboard/leaderboard.py)) loads the yaml, resolves friendly anchor names to eval_dir hashes, and lets Hydra `instantiate` build the [Leaderboard](../../alpasim_metric/leaderboard/leaderboard.py).

Headline at `uncertainty: seed`:

| rank | team           |  score | score_std (seed) | rank_lo | rank_hi |
| ---: | -------------- | -----: | ---------------: | ------: | ------: |
|    1 | HistVLA-4      | 1887.8 |             0.76 |       1 |       1 |
|    2 | Coda-14        | 1874.6 |             0.87 |       2 |       2 |
|    3 | DriveFuture-12 | 1868.5 |             1.20 |       3 |       3 |
|    4 | WMAA-5         | 1849.1 |             0.79 |       4 |       5 |
|    5 | Coda-13        | 1848.7 |             0.90 |       4 |       5 |
|  ... |                |        |                  |         |         |
|   27 | RAP-2          | 1600.7 |             1.16 |      27 |      27 |
|  ... |                |        |                  |         |         |
|   90 | IRL-VLA-2      | 1092.6 |             1.38 |      90 |      90 |
|   91 | Baseline: CV-1 |  999.8 |             1.37 |      91 |      91 |

**Findings:**

- Anchors land where they were pinned: CV-1 at 999.8, RAP-2 at 1600.7 (slack from exact 1000 / 1600 because anchors are pinned only in seed 0 and the mean across LSQ-aligned seeds drifts by O(1) Elo).
- Seed-to-seed wobble is tiny on the Elo scale (~0.8-1.4 std across the board). Switch the yaml to `uncertainty: posterior` or `total` to see the IRT fit's data-side uncertainty: rank-1 std jumps from 0.76 (seed-only) to 36.5 (posterior dominates), so posterior is two orders of magnitude larger and total ≈ posterior.
- Rank CIs are mostly width-0 (a single integer rank); the visible rank ambiguity comes in tight clusters of 4-5 mutually-tied subjects (ranks 28-31, 32-35, 60-65, 66-70).
- Item ranks have huge CIs at the hard end (top 50 items all within one std of each other in difficulty); the easy end is pinned, matching the boundary-effects prediction in [07_ranking_uncertainty_quantification.md](../../docs/preliminary/07_ranking_uncertainty_quantification.md).

## 1.11. mcmc_hp

NUTS MCMC alternative to the SVI fit (`inference: mcmc` in [1pl_irt.yaml](../../alpasim_metric/configs/ranking_algorithms/1pl_irt.yaml)). Sweeps `num_samples` $\times$ `warmup_steps` on the NavHard leaderboard with `priors: vague` (matching py-irt's `fit_MCMC`, and avoiding the centered-hierarchical funnel that NUTS handles poorly).

[mcmc_hp_sweep.sh](mcmc_hp/mcmc_hp_sweep.sh) is a Hydra multirun over `num_samples` $\in$ {500, 1000, 2000} $\times$ `warmup_steps` $\in$ {50, 100, 200, 500}. To keep walltime measurements free of joblib contention the launcher is pinned to `n_jobs=1` (sequential); bump it for faster turnaround when only loss matters. Walltime is captured by [`__main__.py`](../../alpasim_metric/__main__.py) around `metric.rank()` (with `torch.cuda.synchronize` when relevant) and written to `walltime.txt` next to `loss.txt`. The notebook ([mcmc_hp.py](mcmc_hp/mcmc_hp.py)) joins per-cell `loss.txt`, `walltime.txt`, and the resolved Hydra config, then pivots into `warmup_steps` $\times$ `num_samples` grids for loss and walltime.

**Findings:** Slow and not worth it.

## 1.12. leaderboard_best_per_team

Most teams submit multiple times. Treating each submission as an independent subject inflates the row count and lets a single team dominate the latent ability distribution. This sub-experiment keeps only each team's highest-scoring submission and reruns the seed.

| subject_id          | score           | score_std     | rank | rank_lo | rank_hi |
| ------------------- | --------------- | ------------- | ---- | ------- | ------- |
| HistVLA             | 1849.7796614372 | 32.1152159418 | 1    | 1       | 4       |
| Coda                | 1838.7058745107 | 32.0564025312 | 2    | 1       | 4       |
| DriveFuture         | 1833.2919670362 | 32.2730911042 | 3    | 1       | 4       |
| WMAA                | 1816.2588853836 | 32.4780514592 | 4    | 1       | 4       |
| Davar               | 1708.6720490651 | 34.2343624596 | 5    | 5       | 8       |
| DrivoR              | 1708.4356361602 | 34.2418414582 | 6    | 5       | 8       |
| GuideFlow           | 1689.3869840701 | 34.5895813979 | 7    | 5       | 9       |
| IRL-VLA             | 1649.3792832056 | 35.6013498135 | 8    | 5       | 11      |
| PFTW                | 1606.156663057  | 36.7657700607 | 9    | 7       | 14      |
| RAP                 | 1599.0476834451 | 37.1685728756 | 10   | 7       | 14      |
| Westwell            | 1575.9837483544 | 37.9341342521 | 11   | 8       | 15      |
| SimScale            | 1544.2062708129 | 39.1438112403 | 12   | 9       | 17      |
| ZTRS                | 1535.597185044  | 39.5187442918 | 13   | 9       | 17      |
| Turing              | 1535.4189562889 | 39.3960102018 | 14   | 9       | 17      |
| LTFv6               | 1526.7144052547 | 39.9058901621 | 15   | 10      | 18      |
| P                   | 1491.4695258294 | 41.3302482689 | 16   | 11      | 19      |
| Baseline: NavFormer | 1472.2227093282 | 42.2853130755 | 17   | 12      | 19      |
| test                | 1441.5761938505 | 43.9104388948 | 18   | 14      | 20      |
| ANBC                | 1384.9941524613 | 47.2156890483 | 19   | 17      | 20      |
| Baseline: LTF       | 1346.5408118997 | 49.9064909201 | 20   | 18      | 21      |
| static_planner      | 1166.498214874  | 66.8489780707 | 21   | 21      | 23      |
| Baseline: MLP       | 1166.487113641  | 66.9848054031 | 22   | 21      | 23      |
| Baseline: CV        | 1002.0540937609 | 88.9033262402 | 23   | 22      | 23      |

## 1.13. fit_accuracy

How well does the 1PL Bernoulli likelihood reproduce the binarized leaderboard at the default config? The fit binarizes each cell at `threshold` (default 0.7) and models $Y_{s,n} \sim \mathrm{Bernoulli}(\sigma(\theta_s - \delta_n))$; this sub-experiment reads back $\theta, \delta$, recomputes $p_{s,n} = \sigma(\theta_s - \delta_n)$, and reports cell-level classification metrics, calibration, and per-row breakdowns at a single seed.

[fit_accuracy_sweep.sh](fit_accuracy/fit_accuracy_sweep.sh) runs one seed at the default `1pl_irt.yaml`. The notebook ([fit_accuracy.py](fit_accuracy/fit_accuracy.py)) reports headline metrics, predicted-probability and reliability diagrams, an ROC curve, and per-subject / per-route accuracy + F1 tables sorted worst-fit-first.

| metric    |  value |
| --------- | -----: |
| accuracy  | 0.8722 |
| log_loss  | 0.2861 |
| brier     | 0.0899 |
| precision | 0.6978 |
| recall    | 0.4447 |
| f1        | 0.5432 |
| auroc     | 0.8959 |

**Findings:**

- AUROC 0.896 says the model orders pass and fail cells well; the threshold-free ranking is solid.
- Recall (0.44) is well below precision (0.70): at the 0.5 decision boundary 1PL under-predicts the positive class. F1 = 0.54 is the more honest summary on this imbalanced binarization than 87% accuracy.
- The ranking ability (AUROC) and the calibration at the 0.5 cutoff (recall) come apart: tuning the decision boundary, or shifting the binarization `threshold`, would move accuracy / F1 without changing AUROC.
