


## NAVSIMv2 Metrics

Evaluation runs in **two stages** (pseudo-simulation). The AV predicts a 4-second trajectory from sensor inputs + driving command (left/straight/right). Each stage scores that trajectory with EPDMS, then the two stage scores are multiplied for the final combined score.

**Stage 1 — real observations.** The predicted trajectory is executed via a kinematic bicycle model + LQR controller at 10 Hz on the original real-world scene. Background vehicles react to the ego using IDM (reactive traffic). Produces score `s1` and an endpoint `x̂`.

**Stage 2 — synthetic observations.** The agent is re-evaluated on pre-rendered synthetic viewpoints generated with 3D Gaussian Splatting (modified MTGS) *before* evaluation begins. Start points are sampled around the expert's observed 4-second endpoint: laterally every 0.5 m up to ±2 m, longitudinally every 5 m (spanning min stopping to max reachable distance at ±4 m/s²). Each Stage 2 score `sᵢ₂` is weighted by Gaussian proximity to `x̂` with σ²=0.1, giving aggregated score `s2`. Scenes with fewer than 5 valid synthetic observations are discarded.

**Combined score:** `s_combined = s1 × s2`

The navhard leaderboard uses 450 Stage 1 and 5 462 Stage 2 observations.

---

The metric is **EPDMS** (Extended Predictive Driver Model Score): `score = penalty_terms × weighted_average_terms`

Penalty terms (`Mpen`) — multiplicative, a zero in any kills the score:

| CSV column                     | Short name | Range       | Description                             |
| ------------------------------ | ---------- | ----------- | --------------------------------------- |
| `no_at_fault_collisions`       | NC         | {0, 0.5, 1} | No at-fault collision with other agents |
| `drivable_area_compliance`     | DAC        | {0, 1}      | Ego stays within drivable area          |
| `driving_direction_compliance` | DDC        | {0, 0.5, 1} | Ego drives in the correct direction     |
| `traffic_light_compliance`     | TLC        | {0, 1}      | Ego respects traffic lights             |

Weighted average terms (`Mavg`):

| CSV column                       | Short name | Weight | Range  | Description                             |
| -------------------------------- | ---------- | ------ | ------ | --------------------------------------- |
| `ego_progress`                   | EP         | 5      | [0, 1] | Progress toward goal relative to expert |
| `time_to_collision_within_bound` | TTC        | 5      | {0, 1} | Time-to-collision stays above threshold |
| `lane_keeping`                   | LK         | 2      | {0, 1} | Ego stays within lane boundaries        |
| `history_comfort`                | HC         | 2      | {0, 1} | Smooth acceleration/jerk over history   |
| `two_frame_extended_comfort`     | EC         | 2      | {0, 1} | Comfort over extended two-frame window  |

Each subscore appears twice in the CSV, suffixed `_stage_one` and `_stage_two`. The three summary rows at the bottom of the CSV are `extended_pdm_score_stage_one`, `extended_pdm_score_stage_two`, and `extended_pdm_score_combined` (product of the two stages).

## Bench2Drive Metrics

Bench2Drive is a **closed-loop** benchmark in CARLA with 220 short routes (~150 m each), covering 44 interactive scenarios × 5 route variants (different towns/weathers). Routes are short by design to reduce variance from the exponential infraction penalty. Results are reported both overall and broken down by 5 driving skills: **Merging, Overtaking, Emergency Brake, Give Way, Traffic Sign**.

Four metrics are reported:

**Driving Score (DS)** — primary metric, follows CARLA Leaderboard v2:
```
DS = (1/n) Σ RouteCompletion_i × Π penalty_j
```
Infraction penalties (multiplicative, applied every occurrence):

| Infraction                       | Penalty                         |
| -------------------------------- | ------------------------------- |
| Pedestrian collision             | 0.50                            |
| Vehicle collision                | 0.60                            |
| Other collision                  | 0.65                            |
| Running red light                | 0.70                            |
| Scenario timeout (>4 min)        | 0.70                            |
| Too slow vs. surrounding traffic | 0.00                            |
| No give way to emergency vehicle | 0.70                            |
| Off-road                         | not counted in route completion |
| Route deviation >30 m            | immediate shutdown              |
| Agent blocked >180 s             | immediate shutdown              |
| Route timeout                    | immediate shutdown              |

**Success Rate (SR)** — fraction of routes completed without any infraction:
```
SR = n_success / n_total
```

| Variable              | Bound                   |
| --------------------- | ----------------------- |
| Lateral acceleration  | ≤ 0.6 m/s²             |
| Longitudinal accel.   | −4.0 to 2.5 m/s²       |
| Lateral jerk          | ≤ 0.6 m/s³             |
| Longitudinal jerk     | −4.0 to 2.5 m/s³       |