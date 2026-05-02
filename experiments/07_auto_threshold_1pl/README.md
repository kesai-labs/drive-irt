# 7. 07_auto_threshold_1pl

- [7. 07\_auto\_threshold\_1pl](#7-07_auto_threshold_1pl)
  - [7.1. rank\_stability](#71-rank_stability)
  - [7.2. fit\_accuracy](#72-fit_accuracy)
  - [7.3. rank\_change](#73-rank_change)

Re-runs the three classic 1PL diagnostics from
[01_1pl_prototype](../01_1pl_prototype/README.md) against the NavHard
leaderboard binarized at the max-entropy auto-threshold $\tau^*$
([1.1's auto_threshold sub-experiment](../01_1pl_prototype/auto_threshold/auto_threshold.py)
introduces the rule). Same default `1pl_irt.yaml`, same sweeps, only
the dataset config flips: `datasets.automatic_threshold=true` and
`datasets.exclude_no_timestamp=true` instead of the fixed
`threshold=0.7` baseline. Each sub-experiment reports the same
quantities as its 01-counterpart so the two snapshots can be read
side-by-side.

Recall the auto-threshold rule. For candidate $\tau \in [\min, \max]$
of the response matrix,

$$H(\tau) = \frac{1}{T} \sum_t \Big[ -p_t(\tau) \log p_t(\tau) - (1 - p_t(\tau)) \log (1 - p_t(\tau)) \Big],$$

where $p_t(\tau)$ is the fraction of subjects with score $\geq \tau$
on task $t$. The dataset picks $\tau^* = \arg\max_\tau H(\tau)$; tasks
where everyone passes or everyone fails contribute zero, so $\tau^*$
is the split that makes as many tasks as possible carry information.

Run the sub-experiments in any order; each is self-contained.

## 7.1. rank_stability

[rank_sweep.sh](rank_stability/rank_sweep.sh) runs 30 seeds at the
default `1pl_irt.yaml` with the auto-thresholded matrix. The notebook
([rank_stability.py](rank_stability/rank_stability.py)) ranks subjects
(1 = best) and routes (1 = hardest) within each seed and reports per
item:

- `min`, `mean`, `max` rank across the 30 seeds, drawn as an errorbar
  chart sorted by mean rank.
- A histogram of the rank spread `max - min`. A spike at 0 = item
  never moved; a long right tail = items can swing many positions.

Compare against [01_1pl_prototype 1.7](../01_1pl_prototype/README.md#17-rank_stability)
to see whether $\tau^*$ tightens or loosens cross-seed rank wobble.

## 7.2. fit_accuracy

[fit_accuracy_sweep.sh](fit_accuracy/fit_accuracy_sweep.sh) runs one
seed at the default config. The notebook
([fit_accuracy.py](fit_accuracy/fit_accuracy.py)) reads the chosen
$\tau^*$ from `dataset.metas_dict["chosen_threshold"]`, recomputes
$p_{s,n} = \sigma(\theta_s - \delta_n)$, and reports headline
classification metrics on the auto-thresholded response, predicted-
probability and reliability diagrams, an ROC curve, and per-subject /
per-route accuracy + F1 tables sorted worst-fit-first.

The cross-experiment comparison is whether $\tau^*$ trades AUROC
(threshold-free ranking) for calibration at the 0.5 cutoff (recall /
F1) relative to the fixed `threshold=0.7` setting in
[01_1pl_prototype 1.13](../01_1pl_prototype/README.md#113-fit_accuracy).

## 7.3. rank_change

[rank_sweep.sh](rank_change/rank_sweep.sh) runs 30 seeds at the
default config on the auto-thresholded matrix. Per seed we compute
`rank_delta = baseline_rank - 1pl_rank`, then average and std across
seeds. Because the dataset is now 0/1 at $\tau^*$, the `avg_epdms`
baseline collapses to mean pass-rate-at-$\tau^*$ per submission, so
this table isolates what 1PL adds over a naive thresholded pass rate.

The notebook ([rank_change.py](rank_change/rank_change.py)) emits a
single `RdYlGn`-coloured table sorted ascending by `rank_delta`:
subjects 1PL demoted most against the auto-thresholded baseline at
the top, subjects 1PL promoted most at the bottom. Compare against
[01_1pl_prototype 1.9](../01_1pl_prototype/README.md#19-rank_change),
which uses the fixed `threshold=0.7` baseline.
