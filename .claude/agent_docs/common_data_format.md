# Common Data Format

## Directory structure

The Bench2Drive JSON files will be in `data/alpasim_metric_b2d` and NavHard JSON files will be in `data/alpasim_metric_navhard`.

## JSON structure

The unified per-route JSON format used by both benchmarks. Each file represents one agent's run on all routes of the benchmark.

| Field                                                    | Type                  | Description                                           |
| -------------------------------------------------------- | --------------------- | ----------------------------------------------------- |
| `agent_name`                                             | string                | Model/submission identifier                           |
| `team_name`                                              | string                | Team identifier                                       |
| `model_name`                                             | string                | Model/version identifier within the team              |
| `avg_score`                                              | float                 | Benchmark aggregate score for this submission         |
| `evaluation`                                             | list                  | One or more evaluation runs (one per route)           |
| `evaluation[i].route`                                    | string                | Benchmark-specific route identifier                   |
| `evaluation[i].trajectory`                               | list of waypoints     | Ego vehicle's executed trajectory                     |
| `evaluation[i].trajectory[j].pose`                       | `[float, float, float]` | Pose as `[x, y, heading]` — position in metres, heading in radians |
| `evaluation[i].trajectory[j].infractions`                | list of string          | Infraction descriptions that occurred at this waypoint |
| `evaluation[i].score`                                    | float \| null           | Per-route benchmark score (null if unavailable)       |
| `evaluation[i].gt_path`                                  | list of `[float, float]` | Expert reference path as `[[x, y], ...]`           |

```json
{
  "agent_name": "example_name",
  "team_name": "example_team",
  "model_name": "example_model",
  "avg_score": 0.512,
  "evaluation": [
    {
      "route": "example_route_id",
      "score": 0.874,
      "trajectory": [
        {
          "pose": [0, 0, 0],
          "infractions": ["Collided with another agent."]
        },
        {
          "pose": [1, 1, 0],
          "infractions": []
        }
      ],
      "gt_path": [
        [0, 0],
        [1, 1]
      ]
    }
  ]
}
```

In NavHard (NAVSIM):
- `trajectory` has only one item with `pose=[0, 0, 0]`. Infractions come from the evaluation CSV.
- `gt_path` is empty.