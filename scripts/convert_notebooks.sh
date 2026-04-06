#!/usr/bin/env bash
# Convert visualize_*.ipynb notebooks to Python scripts

set -e

OUTPUT_DIR="outputs/jupyter_notebook_scripts"
mkdir -p "$OUTPUT_DIR"

for nb in notebooks/visualize_*.ipynb; do
    [ -f "$nb" ] || continue
    jupyter nbconvert --to script --output-dir "$OUTPUT_DIR" "$nb"
    git add "$OUTPUT_DIR/$(basename "${nb%.ipynb}.py")"
done
