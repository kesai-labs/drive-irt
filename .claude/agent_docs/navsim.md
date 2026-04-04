# NAVSIMv2

## Overview

Evaluation runs in **two stages** (pseudo-simulation). The AV predicts a 4-second trajectory from sensor inputs + driving command (left/straight/right). Each stage scores that trajectory with EPDMS, then the two stage scores are multiplied for the final combined score.

**Stage 1 — real observations.** The predicted trajectory (8 waypoints at 0.5s over 4s) is **re-simulated** through an LQR controller (decoupled lateral/longitudinal) → kinematic bicycle model (wheelbase=1.41m, max steer=±60°, accel delay τ=0.2s, steer delay τ=0.05s) at 10 Hz. The scored trajectory is the physically realized one, not the raw planner output. Only `TrackedObjectType.VEHICLE` agents react via IDM; all other objects (pedestrians, cyclists) replay ground-truth futures. Produces score $s_1$ and an endpoint $\hat{x}$.

**Stage 2 — synthetic observations.** The agent is re-evaluated on pre-rendered synthetic viewpoints generated with 3D Gaussian Splatting (modified MTGS) *before* evaluation begins. Start points are sampled around the expert's observed 4-second endpoint: laterally every 0.5 m up to $\pm 2$ m, longitudinally every 5 m (spanning min stopping to max reachable distance at $\pm 4~\text{m/s}^2$). Each Stage 2 observation also uses IDM-reactive vehicles (same as Stage 1). Each Stage 2 score $s_{i,2}$ is weighted by Gaussian proximity to $\hat{x}$ with $\sigma^2 = 0.1$, giving aggregated score $s_2$. Scenes with fewer than 5 valid synthetic observations are discarded.

**Two-frame structure:** Both stages require two temporally adjacent frames (0.5s apart) for the Extended Comfort (EC) metric, which checks consistency between consecutive planning outputs. Each scene is scored as the average of two groups (NOW + PREV window), each independently computing $s_1 \times s_2$.

**Combined score:** $s_{\text{combined}} = s_1 \times s_2$

The navhard leaderboard uses 450 Stage 1 and 5 462 Stage 2 observations.

---

The metric is **EPDMS** (Extended Predictive Driver Model Score):

$$\text{EPDMS} = M_{\text{pen}} \times M_{\text{avg}}$$

Penalty terms ($M_{\text{pen}}$) — multiplicative, a zero in any kills the score:

| CSV column                     | Short name | Range       | Description                             |
| ------------------------------ | ---------- | ----------- | --------------------------------------- |
| `no_at_fault_collisions`       | NC         | {0, 0.5, 1} | No at-fault collision with other agents |
| `drivable_area_compliance`     | DAC        | {0, 1}      | Ego stays within drivable area          |
| `driving_direction_compliance` | DDC        | {0, 0.5, 1} | Ego drives in the correct direction     |
| `traffic_light_compliance`     | TLC        | {0, 1}      | Ego respects traffic lights             |

Weighted average terms ($M_{\text{avg}}$):

| CSV column                       | Short name | Weight | Range  | Description                             |
| -------------------------------- | ---------- | ------ | ------ | --------------------------------------- |
| `ego_progress`                   | EP         | 5      | [0, 1] | Progress toward goal relative to expert |
| `time_to_collision_within_bound` | TTC        | 5      | {0, 1} | Time-to-collision stays above threshold |
| `lane_keeping`                   | LK         | 2      | {0, 1} | Ego stays within lane boundaries        |
| `history_comfort`                | HC         | 2      | {0, 1} | Smooth acceleration/jerk over history   |
| `two_frame_extended_comfort`     | EC         | 2      | {0, 1} | Comfort over extended two-frame window  |

Each subscore appears twice in the CSV, suffixed `_stage_one` and `_stage_two`. The three summary rows at the bottom of the CSV are `extended_pdm_score_stage_one`, `extended_pdm_score_stage_two`, and `extended_pdm_score_combined` (product of the two stages).

## Strengths

1. Diverse set of driving models with scores range from 23 EPMDS to 50 EPMDS.

## Weaknesses

1. No precise driving information available: For this benchmark, we only have only information of infractions for each model at the end of the route.
We do not know when the infractions happen and where.

This information might be obtained with some more effort.

2. While the scores are diverse, we can not be sure that the driving styles are diverse.
