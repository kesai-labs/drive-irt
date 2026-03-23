
# Data Pipeline

**Bench2Drive** agents run directly inside the CARLA simulator and their results are written straight to the common JSON format — no conversion step needed.

**NavHard** goes through two conversion steps: the NavSim evaluator first scores a submission pickle and writes per-route CSVs, which are then converted to the common JSON format by a conversion script.

```
NavHard
───────
  submission.pkl
       │
       │  NavSim EPDMS evaluator
       ▼
  outputs/navhard_evaluations/{team_id}-{hash}__{route_id}/result.csv
       │
       │  scripts/conversion/navhard_to_common.py
       ▼
  data/alpasim_metric_navhard/{agent}.json   ◄─── common format


Bench2Drive
───────────
  agent runs in CARLA
       │
       │  (direct output — no conversion needed)
       ▼
  data/alpasim_metric_b2d/{agent}.json       ◄─── common format


ELO metric (separate leaderboards — scores are not comparable across benchmarks)
──────────
  data/alpasim_metric_navhard/*.json  ──► Alpasim ELO scorer ──► NavHard leaderboard

  data/alpasim_metric_b2d/*.json      ──► Alpasim ELO scorer ──► Bench2Drive leaderboard
```
