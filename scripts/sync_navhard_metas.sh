#!/bin/bash
# Refresh 3rd_party/navhard_metas/ from the navhard submodule.
#
# The submodule at 3rd_party/navhard/ is the upstream source of truth
# (HuggingFace dataset). The library reads metas from
# 3rd_party/navhard_metas/, which is committed to this repo so step 2
# users can run NavHardLeaderboard without cloning the submodule.
#
# Run this whenever the submodule is updated, then commit the resulting
# diff in 3rd_party/navhard_metas/.

set -euo pipefail

: "${ALPASIM_METRIC_PROJECT_ROOT:?Set ALPASIM_METRIC_PROJECT_ROOT first}"

SRC="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navhard"
DST="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navhard_metas"

if [[ ! -f "$SRC/teams.json" ]]; then
    echo "navhard submodule not initialized at $SRC" >&2
    echo "run: git submodule update --init 3rd_party/navhard" >&2
    exit 1
fi

mkdir -p "$DST/submission_info"

cp "$SRC/teams.json" "$DST/teams.json"
rsync -a --delete "$SRC/submission_info/" "$DST/submission_info/"

echo "Synced metas to $DST"
echo "Review with: git -C $ALPASIM_METRIC_PROJECT_ROOT status 3rd_party/navhard_metas"
