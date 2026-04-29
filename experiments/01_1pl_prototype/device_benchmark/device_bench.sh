#!/bin/bash
# Experiment: 01_1pl_prototype/device_benchmark
# Sweep device x epochs on the synthetic dataset, record wall time per run.
set -euo pipefail

OUT_DIR="outputs/experiments/01_1pl_prototype/device_benchmark/device_bench"
mkdir -p "$OUT_DIR"
RESULTS="$OUT_DIR/walltime.csv"
echo "device,epochs,walltime_s" > "$RESULTS"

for device in cpu cuda; do
    for epochs in 200 1000 5000 20000; do
        CUDA_VISIBLE_DEVICES=0 /usr/bin/time -f "${device},${epochs},%e" -a -o "$RESULTS" \
            python -m alpasim_metric \
                experiment_name=01_1pl_prototype/device_benchmark/device_bench/${device}_${epochs} \
                datasets=synthetic \
                ranking_algorithms=1pl_irt \
                ranking_algorithms.device=${device} \
                ranking_algorithms.epochs=${epochs} \
                ranking_algorithms.log_every=${epochs} \
            || echo "${device},${epochs},FAILED" >> "$RESULTS"
		sync "$RESULTS"
		column -t -s, "$RESULTS"
    done
done
