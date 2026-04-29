#!/bin/bash
set -euo pipefail

: "${ALPASIM_METRIC_PROJECT_ROOT:?Set ALPASIM_METRIC_PROJECT_ROOT first}"

SUBMISSIONS="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navhard/submissions"
OUTPUT_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/outputs/navhard_evaluations"

MAX_JOBS=100

run_eval() {
    local pkl="$1"
    local stem out_dir
    stem="$(basename "$pkl" .pkl)"
    out_dir="$OUTPUT_ROOT/$stem"

    if [[ -d "$out_dir" ]] && compgen -G "$out_dir/*.csv" >/dev/null 2>&1; then
        echo "[SKIP] $stem"
        return 0
    fi

    mkdir -p "$out_dir"
    if python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_from_submission_per_route.py" \
        train_test_split=navhard_two_stage \
        submission_file_path="$pkl" \
        metric_cache_path="$NAVSIM_EXP_ROOT/metric_cache_navhard_two_stage" \
        output_dir="$out_dir" \
        >"$out_dir/local_eval.out" 2>"$out_dir/local_eval.err"; then
        echo "[RUN] $stem"
    else
        echo "[FAIL] $stem"
    fi
}

export -f run_eval
export OUTPUT_ROOT NAVSIM_DEVKIT_ROOT NAVSIM_EXP_ROOT

mapfile -t pkls < <(find "$SUBMISSIONS" -name "*.pkl" | sort)

active=0
for pkl in "${pkls[@]}"; do
    run_eval "$pkl" &
    active=$((active + 1))
    if [[ $active -ge $MAX_JOBS ]]; then
        wait -n
        active=$((active - 1))
    fi
done
wait
