#!/bin/bash
# Experiment: 01_1pl_prototype/device_benchmark
# Same sweep as device_bench.sh, but launch 20 seeds in parallel via Hydra
# multirun + joblib launcher and record total wall time per batch.
# CPU: 20 parallel processes on the host. GPU: 20 jobs round-robin across
# CUDA_VISIBLE_DEVICES (5 jobs per GPU on cuda:5-8).
set -euo pipefail

OUT_DIR="outputs/experiments/01_1pl_prototype/device_benchmark/device_bench_parallel"
mkdir -p "$OUT_DIR"
RESULTS="$OUT_DIR/walltime.csv"
echo "device,epochs,n_seeds,walltime_s" > "$RESULTS"

N_SEEDS=20

run_batch () {
    local device=$1
    local epochs=$2
    /usr/bin/time -f "${device},${epochs},${N_SEEDS},%e" -a -o "$RESULTS" \
        python -m alpasim_metric --multirun \
            experiment_name=01_1pl_prototype/device_benchmark/device_bench_parallel/${device}_${epochs} \
            hydra/launcher=joblib \
            hydra.launcher.n_jobs=${N_SEEDS} \
            datasets=synthetic \
            ranking_algorithms=1pl_irt \
            ranking_algorithms.device=${device} \
            ranking_algorithms.epochs=${epochs} \
            ranking_algorithms.log_every=${epochs} \
            ranking_algorithms.seed="range(0,${N_SEEDS})"
}

for epochs in 200 1000 2000; do
    CUDA_VISIBLE_DEVICES="" run_batch cpu  "$epochs"
    CUDA_VISIBLE_DEVICES=5,6,7,8 run_batch cuda "$epochs"
done

column -t -s, "$RESULTS"
