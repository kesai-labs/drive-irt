# NAVSIMv2

## Overview

Evaluation runs in **two stages**. The AV predicts a 4-second trajectory from sensor inputs + driving command (left/straight/right). Each stage scores that trajectory with EPDMS, then the two stage scores are multiplied for the final combined score.

**Stage 1 — real observations.** The predicted trajectory (8 waypoints at 0.5s over 4s) is **re-simulated** through an LQR controller (decoupled lateral/longitudinal) → kinematic bicycle model (wheelbase=1.41m, max steer=±60°, accel delay τ=0.2s, steer delay τ=0.05s) at 10 Hz. The scored trajectory is the physically realized one, not the raw planner output. Only `TrackedObjectType.VEHICLE` agents react via IDM; all other objects (pedestrians, cyclists) replay ground-truth futures. Produces score $s_1$ and an endpoint $\hat{x}$.

Each Stage 1 scene requires **two temporally adjacent real-world frames** (0.5 s apart) to enable the Extended Comfort (EC) metric, which checks whether consecutive planning outputs are temporally consistent — two overlapping 4 s trajectories are needed

```
t=-0.5s         t=0s           t=3.5s         t=4.0s
|                |                |               |
previous_frame   now_frame        |               |
(real, S1)       (real, S1)       |               |
|---- 4s traj ---|===============|               |
                 |---- 4s traj --|===============|
                                  ↑
                          ~3.5s overlap region
                          EC checks RMS diff of:
                            acceleration (thr: 0.7 m/s²)
                            jerk (thr: 0.5 m/s³)
                            yaw_rate (thr: 0.1 rad/s)
                            yaw_accel (thr: 0.1 rad/s²)
```

**Stage 2 — synthetic observations.** The agent is re-evaluated on pre-rendered synthetic viewpoints generated with 3D Gaussian Splatting (modified MTGS) *before* evaluation begins. Start points are sampled around the expert's observed 4-second endpoint: laterally every 0.5 m up to $\pm 2$ m, longitudinally every 5 m (spanning min stopping to max reachable distance at $\pm 4~\text{m/s}^2$). Each Stage 2 observation also uses IDM-reactive vehicles (same as Stage 1). Each Stage 2 score $s_{i,2}$ is weighted by Gaussian proximity to $\hat{x}$ with $\sigma^2 = 0.1$, giving aggregated score $s_2$. Scenes with fewer than 5 valid synthetic observations are discarded.

Stage 2 synthetic observations also come in temporal pairs to score the extended comfort metric. TODO: is this true?

**Combined score:** $s_{\text{combined}} = s_1 \times s_2$

The navhard leaderboard uses 450 Stage 1 and 5,462 Stage 2 observations.

---

## Two-Frame Structure

The mapping between Stage 1 and Stage 2 tokens is keyed by a **(now_frame, previous_frame)** pair of original Stage 1 tokens and maps to a list of Stage 2 synthetic-token pairs:

```python
# mapping key = (now_frame, previous_frame)  ← both Stage 1 ORIGINAL tokens
# mapping value = [(s2_now_1, s2_prev_1),    ← pairs of Stage 2 SYNTHETIC tokens
#                  (s2_now_2, s2_prev_2), ...]
```

Scoring in `calculate_individual_mapping_scores` produces **two groups per scene**:

```
Group 1 (now_frame):   score = s1(now)  × weighted_avg(s2_now_tokens)
Group 2 (prev_frame):  score = s1(prev) × weighted_avg(s2_prev_tokens)
Scene score = (group1 + group2) / 2
```

Each group independently does $s_1 \times s_2$. The Gaussian weights are computed independently per group using that group's Stage 1 endpoint.

**Counts:** 5,462 rows = 2,731 pairs × 2 temporal windows. 450 unique Stage 1 scenes. ~12 synthetic viewpoints per Stage 1 scene (min=5, max=20). 450 × ~6 viewpoints × 2 windows ≈ 5,462.

---

## Token & ID Hierarchy

There are **three levels of identity** in the data:

| Name                  | What it identifies                                       | Example                                  |
| --------------------- | -------------------------------------------------------- | ---------------------------------------- |
| `log_name`            | A continuous driving recording                           | `2021.05.25.14.16.10_veh-35_01100_01664` |
| `scene_token`         | An OpenScene scene (~40 frames / 20s chunk within a log) | `b971052f62165a1d`                       |
| `token` (frame token) | A single 2Hz frame within a scene                        | `7ebe8c0f3186567a`                       |

**NAVSIM scenes ≠ OpenScene scenes.** A NAVSIM evaluation scene is a **sliding window** of consecutive frames extracted from an OpenScene scene:

```
OpenScene scene (40 frames at 2Hz = 20s)
|  f0  f1  f2  f3  f4  f5  ...  f39  |

SceneFilter: num_history_frames=4, num_future_frames=10, total=14
frame_interval = 14 (default = num_frames)

NAVSIM scene 1: [f0  .. f13]   initial_token = f3.token (frame at index 3)
NAVSIM scene 2: [f14 .. f27]   initial_token = f17.token
NAVSIM scene 3: [f28 .. f39]   DROPPED (too short, < 14 frames)
```

The **`initial_token`** (= `frame_list[num_history_frames - 1]["token"]`, i.e. frame index 3) is the **identity of a NAVSIM scene**. This is the token used in submission pickles (`{initial_token: Trajectory}`) and in metric cache paths.

For **navhard_two_stage**, `openscene_meta_datas/` contains 5-frame scene snippets. The dataloader creates **two overlapping 4-frame windows** per 5-frame snippet: `[0:4]` and `[1:5]`. This gives the temporal pair needed for EC.

### `synthetic_scenes_attributes.csv` key columns

| Column                                  | Description                                                                                                                  |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `synthetic_scene_token`                 | Unique ID of this synthetic scene (matches filename in `synthetic_scene_pickles/`)                                           |
| `corresponding_original_scene_token`    | Frame-level token of the original real-world frame at the expert trajectory **endpoint** (t=0)                               |
| `previous_original_scene_initial_token` | Frame-level token of the original frame **4.0s before** the endpoint — i.e., the `initial_token` of the Stage 1 NAVSIM scene |
| `pair_identifier`                       | Groups exactly 2 rows into a temporal pair (NOW + PREV window for EC metric)                                                 |
| `viewpoint`                             | Global [x, y, heading] where the synthetic camera was placed                                                                 |

**Both confusingly-named columns are frame-level tokens from `navsim_logs`** (neither is actually a `scene_token` in the OpenScene sense):

```
Original real-world timeline (one OpenScene scene, 40 frames at 2Hz):

frame_idx:  ...  28    29    30    ...    36    37    ...
                  |     |                  |     |
                  |     |    4.0s (8fr)    |     |
                  |     +---------->-------+     |
                  |  prev_original   corr_original  (PREV window)
                  |                        |     |
                  |         4.0s (8fr)     |     |
                  +----------->------------+     |
               (not stored)          prev_original   corr_original  (NOW window)
                                           |         |
                                           +--0.5s---+
                                           shifted by 1 frame
```

- **`corresponding_original_scene_token`** = frame at the **endpoint** of the expert's 4s trajectory. This is **where** the synthetic views are rendered around.
- **`previous_original_scene_initial_token`** = frame **4.0s before** that = the `initial_token` of the original Stage 1 scene. This is **when** the planner started predicting.

Within each `pair_identifier` (exactly 2 rows): Row A (NOW window) and Row B (PREV window) are shifted by 1 frame (0.5s) at the same spatial viewpoint (~7mm apart).

---

## Submission & Team ID Conventions

Both `data/navhard/submissions/` (`.pkl`) and `outputs/navhard_evaluations/` (directories) use:

```
{team_id}-{submission_id}.pkl   (submissions)
{team_id}-{submission_id}/      (evaluation outputs)
```

where `submission_id = {commit_sha}__{eval_run_uuid}`:

```
1ec8c5e5-7c41-400a-a6e1-76057f2af49e-00c73e8f8872e3164363ce45804118ea3f1a3674__8b4a9797-12e3-4712-8a4a-ffce2c05a9fe
|______________________________________| |________________________________________|  |____________________________________|
             team_id (UUID)                 commit_sha (HF model repo git SHA)          eval_run_uuid (HF platform UUID)
```

| Segment         | Format      | Source                                                                      |
| --------------- | ----------- | --------------------------------------------------------------------------- |
| `team_id`       | UUID v4     | HuggingFace competition platform, assigned at team registration             |
| `commit_sha`    | 40-char hex | Git commit SHA of the HF model repo submitted                               |
| `eval_run_uuid` | UUID v4     | Unique evaluation run ID assigned by HF each time a submission is evaluated |

Separator between `team_id` and `commit_sha` is `-`. Between `commit_sha` and `eval_run_uuid` is `__` (double underscore). Same `commit_sha` can appear with different `eval_run_uuid`s (re-submissions).

### Team lookup chain

1. **Extract `team_id`** — the UUID prefix before the first 40-char hex segment.
2. **`teams.json`** — maps `team_id` → team name, member list, leader.
3. **`user_team.json`** — maps HF `user_id` → `team_id` (reverse lookup).
4. **`submission_info/{team_id}.json`** — all submissions for that team: `submission_id`, `submission_repo`, `datetime`, `status`, `public_score`, `private_score`, `submitted_by`.

---

## Local Data Structure

### `dataset/`

```
dataset/
├── maps/                          # nuPlan HD maps (4 cities)
│   └── {city}/map.gpkg            # vector HD map
├── navsim_logs/test/              # OpenScene log pickles (real-world frames)
│   └── {log_name}.pkl             # flat list of frame dicts (linked list via sample_prev/next)
│                                  # keys: token, timestamp, log_name, map_location,
│                                  #   roadblock_ids, can_bus, ego2global, cams, anns,
│                                  #   traffic_lights, driving_command, lidar_path
├── sensor_blobs/test/             # Raw sensor files
│   └── {log_name}/CAM_{F0,L0,L1,L2,R0,R1,R2,B0}/ + MergedPointCloud/
└── navhard_two_stage/
    ├── synthetic_scenes_attributes.csv   # 5,462 rows — master index (see above)
    ├── openscene_meta_datas/             # 2,731 pkl (one per original scene token)
    ├── synthetic_scene_pickles/          # 5,462 pkl (one per synthetic scene token)
    └── sensor_blobs/                     # 3DGS-rendered views (same structure as above)
```

### `metric_cache_navhard_two_stage/`

Pre-computed scoring data. Each scene token has a `metric_cache.pkl` (LZMA-compressed) containing: expert trajectory, human trajectory, ego state, PDM observation, route centerline, drivable area map, past/current/future tracked objects, map parameters.

```
metric_cache_navhard_two_stage/
├── metadata/metric_cache_navhard_two_stage_metadata_node_0.csv
└── {log_name}/unknown/{scene_token}/metric_cache.pkl
```

### `data/navhard/` (submissions & teams)

```
data/navhard/
├── teams.json                  # team_id → {name, members, leader}
├── user_team.json              # hf_user_id → team_id
├── submission_info/
│   └── {team_id}.json          # all submissions for a team
├── submissions/
│   └── {team_id}-{commit_sha}__{eval_run_uuid}.pkl
└── submission_error/
    └── {team_id}-{commit_sha}__{eval_run_uuid}.json

outputs/navhard_evaluations/
└── {team_id}-{commit_sha}__{eval_run_uuid}/
    ├── {timestamp}.csv             # NAVSIM original per-scene scores (5,915 rows, see below)
    ├── {timestamp}_alpasim.csv     # AlpaSim re-evaluation scores (450 rows, see below)
    ├── code/                       # snapshot of evaluation code
    ├── run_pdm_score_from_submission_per_route.log
    └── log.txt, local_eval.out, local_eval.err
```

The `{timestamp}` is the evaluation run time, e.g. `2026.04.04.14.04.40`.

### `{timestamp}.csv` — NAVSIM original scores

5,915 rows: 5,912 per-token scores + 3 summary rows. Each row is a single **token** (Stage 1 or Stage 2), not a scene.

| Column               | Description                                                              |
| -------------------- | ------------------------------------------------------------------------ |
| (index)              | Row number                                                               |
| `token`              | Frame token (Stage 1 `initial_token` or Stage 2 `synthetic_scene_token`) |
| `valid`              | Whether the scene was scored                                             |
| `{metric}_stage_one` | Stage 1 subscore (only populated for S1 tokens)                          |
| `{metric}_stage_two` | Stage 2 subscore (only populated for S2 tokens)                          |
| `score`              | Combined EPDMS for this token                                            |

Last 3 rows are aggregated summaries with `token` = `extended_pdm_score_stage_one`, `extended_pdm_score_stage_two`, `extended_pdm_score_combined`. The `_combined` row's `score` column is the final leaderboard number.

### `{timestamp}_alpasim.csv` — AlpaSim re-evaluation scores

450 rows (one per Stage 1 scene pair). Each row is one frame from the two-frame structure, with the scene-level grouping visible.

| Column       | Description                                                                  |
| ------------ | ---------------------------------------------------------------------------- |
| `route_id`   | Frame token of this frame (= `initial_token`)                                |
| `score`      | AlpaSim score for this frame ($s_1 \times s_2$)                              |
| `scene_id`   | The two-frame pair this belongs to, formatted as `{now_token}__{prev_token}` |
| `frame_role` | `"current"` (NOW window) or `"previous"` (PREV window)                       |

Every `scene_id` appears exactly twice — once with `frame_role=current` and once with `frame_role=previous`. The final scene score is the average of the two.

---

## EPDMS Metric

$$\text{EPDMS} = M_{\text{pen}} \times M_{\text{avg}}$$

**Penalty terms** ($M_{\text{pen}}$) — multiplicative, zero in any kills the score:

| Column                         | Short | Range       | Description                                      |
| ------------------------------ | ----- | ----------- | ------------------------------------------------ |
| `no_at_fault_collisions`       | NC    | {0, 0.5, 1} | No at-fault collision (0.5 for stopped vehicles) |
| `drivable_area_compliance`     | DAC   | {0, 1}      | Ego stays within drivable area                   |
| `driving_direction_compliance` | DDC   | {0, 0.5, 1} | Correct direction (0.5 for 2-6m oncoming)        |
| `traffic_light_compliance`     | TLC   | {0, 1}      | Ego respects traffic lights                      |

**Weighted average terms** ($M_{\text{avg}}$):

| Column                           | Short | Weight | Description                                                           |
| -------------------------------- | ----- | ------ | --------------------------------------------------------------------- |
| `ego_progress`                   | EP    | 5      | Progress toward goal relative to expert (norm by 5.0m, cap 1.0)       |
| `time_to_collision_within_bound` | TTC   | 5      | TTC above threshold (1.0s lookahead, swept polygon)                   |
| `lane_keeping`                   | LK    | 2      | Within lane (>0.5m deviation must persist >2.0s, excl. intersections) |
| `history_comfort`                | HC    | 2      | Smooth accel/jerk over history                                        |
| `two_frame_extended_comfort`     | EC    | 2      | Comfort over extended two-frame window                                |

Each subscore appears twice, suffixed `_stage_one` and `_stage_two`. Summary rows: `extended_pdm_score_stage_one`, `extended_pdm_score_stage_two`, `extended_pdm_score_combined`.

NEW in v2: Human-flag filter — if expert also violates a rule, penalty is ignored.
