# 1. 01_1pl_prototype


- [1. 01\_1pl\_prototype](#1-01_1pl_prototype)
  - [1.1. device\_benchmark](#11-device_benchmark)
  - [1.2. hp\_search\_pyirt](#12-hp_search_pyirt)
  - [1.3. hp\_search](#13-hp_search)
  - [1.4. explore\_navhard](#14-explore_navhard)
  - [1.5. seed\_stability](#15-seed_stability)
  - [1.6. tail\_averaging\_seed\_stability](#16-tail_averaging_seed_stability)
  - [1.7. rank\_stability](#17-rank_stability)
  - [1.8. auto\_threshold](#18-auto_threshold)
  - [1.9. best\_per\_team](#19-best_per_team)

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

## 1.2. hp_search_pyirt

Sweeps `epochs`, `lr`, `lr_decay`, and prior choice (`vague` vs `hierarchical`) and picks the lowest-loss config. The winner gets baked into `alpasim_metric/configs/ranking_algorithms/1pl_irt_pyrt.yaml` and used by every later sub-experiment. This will also be used as reference for our own implementations.

| job | epochs | lr    | lr_decay | priors       | loss        |
| --- | ------ | ----- | -------- | ------------ | ----------- |
| 91  | 5000   | 0.1   | 0.999    | hierarchical | 5835.551368 |
| 73  | 2000   | 0.1   | 0.999    | hierarchical | 5837.766821 |
| 55  | 1000   | 0.1   | 0.999    | hierarchical | 5846.983953 |
| 37  | 500    | 0.1   | 0.999    | hierarchical | 5860.766099 |
| 93  | 5000   | 0.1   | 0.995    | hierarchical | 5865.440735 |
| 57  | 1000   | 0.1   | 0.995    | hierarchical | 5882.943666 |
| 75  | 2000   | 0.1   | 0.995    | hierarchical | 5882.943666 |
| 39  | 500    | 0.1   | 0.995    | hierarchical | 5882.943666 |
| 19  | 200    | 0.1   | 0.999    | hierarchical | 5892.769709 |
| 21  | 200    | 0.1   | 0.995    | hierarchical | 5923.088258 |
| 1   | 100    | 0.1   | 0.999    | hierarchical | 5984.999067 |
| 3   | 100    | 0.1   | 0.995    | hierarchical | 6031.989284 |
| 97  | 5000   | 0.01  | 0.999    | hierarchical | 6164.048938 |
| 95  | 5000   | 0.1   | 0.975    | hierarchical | 6373.920011 |
| 77  | 2000   | 0.1   | 0.975    | hierarchical | 6373.920011 |
| 59  | 1000   | 0.1   | 0.975    | hierarchical | 6374.172065 |
| 41  | 500    | 0.1   | 0.975    | hierarchical | 6374.172065 |
| 23  | 200    | 0.1   | 0.975    | hierarchical | 6388.928348 |
| 79  | 2000   | 0.01  | 0.999    | hierarchical | 6397.787135 |
| 5   | 100    | 0.1   | 0.975    | hierarchical | 6558.060162 |
| 61  | 1000   | 0.01  | 0.999    | hierarchical | 6853.710586 |
| 90  | 5000   | 0.1   | 0.999    | vague        | 7310.792878 |
| 43  | 500    | 0.01  | 0.999    | hierarchical | 7511.643633 |
| 24  | 200    | 0.01  | 0.999    | vague        | 8240.709393 |
| 26  | 200    | 0.01  | 0.995    | vague        | 8286.635792 |
| 72  | 2000   | 0.1   | 0.999    | vague        | 8344.682583 |
| 102 | 5000   | 0.001 | 0.999    | vague        | 8378.283905 |
| 6   | 100    | 0.01  | 0.999    | vague        | 8448.0093   |
| 84  | 2000   | 0.001 | 0.999    | vague        | 8629.599367 |
| 44  | 500    | 0.01  | 0.995    | vague        | 8715.324931 |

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

## 1.8. auto_threshold

`avg_epdms` is continuous; 1PL needs binary responses, so we threshold. Instead of picking a threshold by hand, the dataset can pick the one that maximises mean per-task Bernoulli entropy. Two questions:

- What threshold gets chosen, and how does it drift as submissions accumulate.
- Once we use it, does the auto-thresholded 1PL leaderboard differ from the baseline more, less, or in a different shape than the hand-thresholded one in `seed_stability`.

## 1.9. best_per_team

Most teams submit multiple times. Treating each submission as an independent subject inflates the row count and lets a single team dominate the latent ability distribution. This sub-experiment keeps only each team's highest-scoring submission and reruns the seed and temporal analyses, isolating the team-level signal.
