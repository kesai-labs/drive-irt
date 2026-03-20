# Common Data Format

The unified per-route JSON format used by both benchmarks. Each file represents one agent's run on one route.

| Field | Type | Description |
| ----- | ---- | ----------- |
| `route_original_name` | string | Benchmark-specific route identifier |
| `agent_name` | string | Model/submission identifier |
| `agent_trajectory` | list of waypoints | Ego vehicle's executed trajectory |
| `agent_trajectory[i].x/y` | float | Position in metres (map frame) |
| `agent_trajectory[i].heading` | float | Heading in radians |
| `agent_trajectory[i].timestamp` | float | Time in seconds from scene start |
| `agent_trajectory[i].infractions` | list | Infractions that occurred at this waypoint |
| `agent_trajectory[i].infractions[j].description` | string | Human-readable infraction description |
| `ground_truth_path` | list of `{x, y}` | Expert reference path (used for ego progress scoring) |

```json
{
  "route_original_name": "example_name",
  "agent_name": "example_name",
  "agent_trajectory": [
    {
      "x": 0,
      "y": 0,
      "heading": 0,
      "timestamp": 0,
      "infractions": [
        {
          "description": "Collided with another agent."
        }
      ]
    },
    {
      "x": 1,
      "y": 1,
      "heading": 0,
      "timestamp": 1,
      "infractions": []
    }
  ],
  "ground_truth_path": [
    { "x": 0, "y": 0 },
    { "x": 1, "y": 1 }
  ]
}
```

In NavHard (NAVSIM):
- `agent_trajectory` has only one item with `x=y=heading=timestamp=0`. Infractions come from the evaluation CSV.
- `ground_truth_path` is empty.
- The source format is a pickle file — see [navsim_pickle.md](navsim_pickle.md) for the pickle structure.
