#!/bin/bash
# ============================================================
# submit_all_navhard_evaluations.sh
#
# Discover all submission .pkl files in data/navhard/submissions/
# and submit one sbatch job per file.
#
# Skips submissions that already have a result CSV in the output dir.
#
# Usage:
#   bash scripts/evaluation/submit_all_navhard_evaluations.sh [OPTIONS]
#
# Options:
#   --submissions-dir DIR   Override default submissions directory
#   --output-base-dir DIR   Override default output base directory
#   --dry-run               Print sbatch commands without submitting
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ALPASIM_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

SUBMISSIONS_DIR="${ALPASIM_ROOT}/data/navhard/submissions"
OUTPUT_BASE_DIR="${ALPASIM_ROOT}/outputs/navhard_evaluations"
SBATCH_SCRIPT="${SCRIPT_DIR}/eval_navhard_submission.sbatch"
DRY_RUN=false

# ── Parse arguments ───────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --submissions-dir)   SUBMISSIONS_DIR="$2"; shift 2 ;;
        --output-base-dir)   OUTPUT_BASE_DIR="$2"; shift 2 ;;
        --dry-run)           DRY_RUN=true; shift ;;
        --no-dry-run)        DRY_RUN=false; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ── Sanity checks ─────────────────────────────────────────────────────────────
if [[ ! -d "$SUBMISSIONS_DIR" ]]; then
    echo "ERROR: submissions directory not found: $SUBMISSIONS_DIR"
    exit 1
fi

if [[ ! -f "$SBATCH_SCRIPT" ]]; then
    echo "ERROR: sbatch script not found: $SBATCH_SCRIPT"
    exit 1
fi

mkdir -p "$OUTPUT_BASE_DIR"

# ── Discover submission files ─────────────────────────────────────────────────
mapfile -t PKL_FILES < <(find "$SUBMISSIONS_DIR" -name "*.pkl" | sort)
TOTAL=${#PKL_FILES[@]}

if [[ $TOTAL -eq 0 ]]; then
    echo "No .pkl files found in $SUBMISSIONS_DIR"
    exit 0
fi

echo "Found $TOTAL submission(s) in $SUBMISSIONS_DIR"
echo "Output base dir: $OUTPUT_BASE_DIR"
echo ""

SUBMITTED=0
SKIPPED=0

for PKL_FILE in "${PKL_FILES[@]}"; do
    STEM="$(basename "$PKL_FILE" .pkl)"
    OUT_DIR="$OUTPUT_BASE_DIR/$STEM"

    # Skip if already evaluated (has a CSV result file)
    if [[ -d "$OUT_DIR" ]] && compgen -G "$OUT_DIR/*.csv" > /dev/null 2>&1; then
        echo "[SKIP]   $STEM"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    mkdir -p "$OUT_DIR"
    CMD=(
        sbatch
        "--job-name=nh_${STEM:0:16}"
        "--output=$OUT_DIR/slurm_%j.out"
        "--error=$OUT_DIR/slurm_%j.err"
        "--export=ALL,SUBMISSION_FILE=$PKL_FILE,OUTPUT_BASE_DIR=$OUTPUT_BASE_DIR"
        "$SBATCH_SCRIPT"
    )

    if $DRY_RUN; then
        echo "[DRY-RUN] ${CMD[*]}"
    else
        "${CMD[@]}"
        echo "[SUBMIT] $STEM"
    fi
    SUBMITTED=$((SUBMITTED + 1))
    exit
done

echo ""
echo "========================================================"
echo "Submitted : $SUBMITTED"
echo "Skipped   : $SKIPPED (already evaluated)"
echo "Total     : $TOTAL"
if $DRY_RUN; then
    echo "(dry-run — no jobs actually submitted)"
fi
echo "========================================================"
