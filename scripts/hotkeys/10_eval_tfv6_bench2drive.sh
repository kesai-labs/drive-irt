#!/bin/bash

python $LEAD_PROJECT_ROOT/lead/leaderboard_wrapper.py \
    --checkpoint outputs/training/005_tfv5_rig/010_postrain32_0/260127_220655 \
    --routes data/benchmark_routes/bench2drive/26396.xml \
    --bench2drive
