#!/bin/bash

# Expert Py123D Data Generation
# This script runs the ExpertPy123D agent which saves data in Py123D Arrow format

# Create log directory if it doesn't exist
rm -rf outputs/expert_evaluation/
mkdir -p outputs/expert_evaluation/logs

export LEAD_EXPERT_CONFIG="target_dataset=6 py123d_data_format=true use_radars=false lidar_stack_size=2 save_only_non_ground_lidar=false save_lidar_only_inside_bev=false"

python -u $LEAD_PROJECT_ROOT/lead/leaderboard_wrapper.py \
    --expert \
    --py123d \
    --routes data/data_routes/50x38_Town12/ParkingCrossingPedestrian/3250_1.xml \
    2>&1 | tee outputs/expert_evaluation/logs/out.log
