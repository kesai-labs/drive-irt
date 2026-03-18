# AlpaSim Metric Development


## Project Context & Goals

**Background:**
- **AlpaSim Leaderboard**: Developing new metrics for autonomous driving model evaluation
- **Two Target Benchmarks**:
  - **Bench2Drive**: Existing benchmark with ready database (`data/bench2drivev1/`)
  - **NavHard**: Target benchmark requiring database creation from raw submissions
- **NavSim**: Evaluation protocol/simulator for NavHard using EPDMS scoring (see `3rd_party/navsim_workspace/navsim/docs/metrics.md`)

**Core Objective:**
Create NavHard database matching Bench2Drive structure to enable:
1. **Route-wise evaluation**: Extract individual route performance from aggregated navhard scores
2. **Dual-benchmark testing**: Test AlpaSim metrics on both Bench2Drive and NavHard
3. **Consistent evaluation format**: Same model/route structure across benchmarks

## Common Data Format

Both benchmarks share a unified per-route JSON format under `data/<benchmark>/<model_name>/<route_id>.json`:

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

| Field                 | Description |
| --------------------- | ----------- |
| `route_original_name` | Original route identifier from the benchmark |
| `number_collisions`   | Number of collisions on this route |
| `agent_trajectory`    | Spatio-temporal waypoints `(x, y, heading, timestamp)` in world frame. Only available for Bench2Drive — can be empty otherwise. |
| `ground_truth_path`   | Ground truth spatial path at 1m resolution `(x, y)`. Only available for Bench2Drive — can be empty otherwise. |

See `data/common_format_example/` for a concrete example.

## Data & Infrastructure Overview

### Bench2Drive
- **Path**: `data/bench2drivev1/<model_name>/<seed>/eval/<route_id>.json`
- Route-wise evaluation already available in the common format

### NavHard Data Structure
- **Submissions**: `data/navhard/submissions/{team_id}-{hash}__{route_id}.pkl` (individual route predictions)
- **Metadata**: `data/navhard/submission_info/{team_id}.json` with **aggregated** EPDMS scores across all routes
- **Challenge**: Need to evaluate individual routes to produce per-route JSONs in the common format

### Reference Implementation
- **NavSim Scripts**: `3rd_party/navsim_workspace/navsim/scripts/evaluation/` for individual route evaluation
- **Setup Guide**: `3rd_party/navsim_workspace/navsim/docs/install.md` for environment requirements

## Implementation Strategy

**Phase 1: Environment & Data Setup**
- Install NavSim following `3rd_party/navsim_workspace/navsim/docs/install.md`
- Set environment variables (NUPLAN_MAPS_ROOT, NAVSIM_EXP_ROOT, etc.)
- Download required datasets: maps, sensor blobs, navhard_two_stage split
- Cache metrics for navhard_two_stage split using `run_metric_caching.sh`
- Verify NavSim can deserialize existing pickle files

**Phase 2: Route-wise Evaluation**
- Parse individual route pickle files using NavSim evaluation
- Generate EPDMS scores for each model-route combination
- Create route.json files in the common format

**Phase 3: Database Generation**
- Populate `data/navhard_database/<model_name>/<route_id>.json`
- Ensure consistent evaluation format across both benchmarks
