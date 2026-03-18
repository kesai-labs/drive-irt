#!/bin/bash
# ============================================================
# eval_navhard_submission.sbatch
#
# Evaluate a single NavHard submission .pkl file using NavSim
# EPDMS scoring (run_pdm_score_from_submission.py).
#
# Required env var (pass via sbatch --export):
#   SUBMISSION_FILE  — absolute path to the submission .pkl
#
# Optional env var:
#   OUTPUT_BASE_DIR  — base dir for results (default: $ALPASIM_METRIC_PROJECT_ROOT/outputs/navhard_evaluations)
#
# Usage (single job):
#   sbatch --export=ALL,SUBMISSION_FILE=/abs/path/to/submission.pkl \
#          scripts/evaluation/eval_navhard_submission.sbatch
#
# Usage (mass — use the launcher):
#   bash scripts/evaluation/submit_all_navhard_evaluations.sh
# ============================================================

#SBATCH --job-name=navhard_eval
#SBATCH --partition=2080-galvani
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=long.nguyen@student.uni-tuebingen.de
# --output and --error are passed dynamically by the launcher so logs land
# in the same per-submission directory as the CSV result.

set -euo pipefail

# ── Validate input ────────────────────────────────────────────────────────────
if [[ -z "${SUBMISSION_FILE:-}" ]]; then
    echo "ERROR: SUBMISSION_FILE env var is not set."
    echo "Pass it via: sbatch --export=ALL,SUBMISSION_FILE=/path/to/file.pkl ..."
    exit 1
fi

if [[ ! -f "$SUBMISSION_FILE" ]]; then
    echo "ERROR: submission file not found: $SUBMISSION_FILE"
    exit 1
fi

# ── Environment variables ─────────────────────────────────────────────────────
# ALPASIM_METRIC_PROJECT_ROOT must be set in the environment (e.g. in ~/.bashrc)
# If not set, infer from this script's location (scripts/evaluation/ → repo root)
if [[ -z "${ALPASIM_METRIC_PROJECT_ROOT:-}" ]]; then
    ALPASIM_METRIC_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi

export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset/maps"
export NAVSIM_EXP_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/exp"
export NAVSIM_DEVKIT_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/navsim"
export OPENSCENE_DATA_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset"

METRIC_CACHE_PATH="$NAVSIM_EXP_ROOT/metric_cache"
OUTPUT_BASE_DIR="${OUTPUT_BASE_DIR:-$ALPASIM_METRIC_PROJECT_ROOT/outputs/navhard_evaluations}"

# ── Derive output directory from submission filename ──────────────────────────
SUBMISSION_STEM="$(basename "$SUBMISSION_FILE" .pkl)"
OUTPUT_DIR="$OUTPUT_BASE_DIR/$SUBMISSION_STEM"
mkdir -p "$OUTPUT_DIR"

# ── Logging ───────────────────────────────────────────────────────────────────
echo "========================================================"
echo "NavHard submission evaluation"
echo "  SUBMISSION_FILE : $SUBMISSION_FILE"
echo "  OUTPUT_DIR      : $OUTPUT_DIR"
echo "  METRIC_CACHE    : $METRIC_CACHE_PATH"
echo "  Node            : $(hostname)"
echo "  SLURM_JOB_ID    : ${SLURM_JOB_ID:-local}"
echo "========================================================"

# ── Activate conda environment ────────────────────────────────────────────────
# shellcheck disable=SC1090
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate alpasim_metric_navsim

# ── Run evaluation ────────────────────────────────────────────────────────────
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_from_submission.py" \
    train_test_split=navhard_two_stage \
    submission_file_path="$SUBMISSION_FILE" \
    metric_cache_path="$METRIC_CACHE_PATH" \
    output_dir="$OUTPUT_DIR"

echo "Done. Results in: $OUTPUT_DIR"
