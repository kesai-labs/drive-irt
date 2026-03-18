# AlpaSim Metric Development

Development of new metrics for the **AlpaSim leaderboard** using two benchmarks for tuning and validation:
- **Bench2Drive**: Ready database for metric testing
- **NavHard**: Creating route-wise evaluation database for additional metric tuning

## Project Structure

```
├── data/
│   ├── bench2drivev1/        # Existing Bench2Drive database (<model_name>/<seed>/eval/<route_id>.json)
│   └── navhard/              # NavHard dataset (submodule)
│       ├── submissions/      # Model predictions (.pkl files)
│       └── submission_info/  # Aggregated EPDMS scores (.json files)
├── 3rd_party/
│   └── navsim_workspace/
│       └── navsim/           # NavSim evaluation framework (submodule)
└── CLAUDE.md                 # Development log and discoveries
```

## Setup

```bash
git submodule update --init --recursive 
```

See `3rd_party/navsim_workspace/navsim/docs/install.md` for complete NavSim setup including environment variables and data dependencies.

## Common Data Format

The unified format for both Bench2Drive and NavHard databases organizes data by model and route:

```
data/
└── <benchmark>/
    └── <model_name>/
        └── <route_id>.json
```

Each `<route_id>.json` contains:

```json
{
    "route_original_name": "<original route identifier>",
    "number_collisions": <int>,
    "agent_trajectory": [
        { "x": <float>, "y": <float>, "heading": <float>, "timestamp": <int> },
        ...
    ],
    "ground_truth_path": [
        { "x": <float>, "y": <float> },
        ...
    ]
}
```

| Field                 | Type   | Description                                                                                                                                                                                          |
| --------------------- | ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `route_original_name` | string | Original route identifier from the benchmark                                                                                                                                                         |
| `number_collisions`   | int    | Number of collisions on this route                                                                                                                                                                   |
| `agent_trajectory`    | array  | Spatio-temporal waypoints the agent moved along. Reference frame is world position at first step. Each entry: `(x, y, heading, timestamp)`. Only available for Bench2Drive — can be empty otherwise. |
| `ground_truth_path`   | array  | Ground truth spatial path with 1m resolution (`x, y`). Only available for Bench2Drive — can be empty otherwise.                                                                                      |

See `data/common_format_example/` for a concrete example.

