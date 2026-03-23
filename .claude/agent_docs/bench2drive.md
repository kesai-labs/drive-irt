# Bench2Drive

## Overview

Bench2Drive is a **closed-loop** benchmark in CARLA with 220 short routes (~150 m each), covering 44 interactive scenarios × 5 route variants (different towns/weathers). Routes are short by design to reduce variance from the exponential infraction penalty. Results are reported overall.

Two relevant metrics are reported:

**Driving Score (DS)** — primary metric, follows CARLA Leaderboard v2:

$$DS = \frac{1}{n} \sum_i \text{RouteCompletion}_i \times \prod_j \text{penalty}_j$$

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

$$SR = \frac{n_{\text{success}}}{n_{\text{total}}}$$

## Strengths

1. We have a good command over the benchmark and CARLA. I am a leading researcher in CARLA with state-of-the-art results in CARLA.
2. Evaluation data can be generated fairly quicky (3-5h for all 220 routes).
3. Precise driving data can be recorded. We record driving trajectory, groundtruth path and infraction at each step. Scores can be recomputed of every sub-segment of the route.

## Weaknesses

1. **Lateral homogeneity due to target point bias.** In CARLA, the ego agent receives a **target point** — a short-horizon goal point on the planned route. Models more or less over-rely on this signal, learning to steer toward it rather than truly understanding the scene (the *target point bias*). Because all our available models (TFv5 at 83 DS, TFv6 at 95 DS) are strong waypoint followers, their trajectories are *laterally* nearly identical and tightly clustered around the ground-truth path — less than 5% of routes deviate more than 5 m. This means the benchmark barely distinguishes models based on lateral driving style.

2. **Hypothesis: infraction types differ from AlpaSim.** In AlpaSim, conditioning is not done via a target point, so we hypothesize that infractions are predominantly lateral deviations from the ground-truth trajectory rather than longitudinal failures.
