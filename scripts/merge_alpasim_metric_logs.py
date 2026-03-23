#!/usr/bin/env python3
"""
Merge all alpasim_metric_log.json files from an evaluation run into a single file
and copy it to the alpasim-metric data directory.

Usage:
    python3 3rd_party/alpasim-metric/scripts/merge_alpasim_metric_logs.py <eval_path>

Example:
    python3 3rd_party/alpasim-metric/scripts/merge_alpasim_metric_logs.py outputs/evaluation/100_b2d_alpasim_733/0_b2d_0/260320_195207
"""

import json
import shutil
import sys
from pathlib import Path


def merge_alpasim_logs(eval_path: str) -> None:
    eval_path = Path(eval_path).resolve()

    # Collect all alpasim_metric_log.json files
    log_files = sorted(eval_path.glob("*/alpasim_metric_log.json"))
    if not log_files:
        print(f"No alpasim_metric_log.json files found under {eval_path}")
        sys.exit(1)

    print(f"Found {len(log_files)} log files")

    merged = None
    all_evaluations = []
    total_score = 0.0

    for log_file in log_files:
        with open(log_file) as f:
            data = json.load(f)

        if merged is None:
            merged = {k: v for k, v in data.items() if k not in ("avg_score", "evaluation")}

        all_evaluations.extend(data["evaluation"])
        total_score += data["avg_score"]

    merged["avg_score"] = total_score / len(log_files)
    merged["evaluation"] = all_evaluations

    # Derive output path: .../outputs/evaluation/<eval_name>/... -> alpasim_metric_b2d/<eval_name>/
    parts = eval_path.parts
    try:
        eval_idx = next(i for i, p in enumerate(parts) if p == "evaluation")
        eval_name = parts[eval_idx + 1]
    except (StopIteration, IndexError):
        print("Could not determine eval_name from path. Expected .../evaluation/<eval_name>/...")
        sys.exit(1)

    repo_root = Path(__file__).resolve().parents[3]
    out_dir = repo_root / "3rd_party" / "alpasim_metric_b2d" / eval_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "alpasim_metric_log.json"

    with open(out_file, "w") as f:
        json.dump(merged, f)

    print(f"Merged {len(all_evaluations)} routes, avg_score={merged['avg_score']:.4f}")
    print(f"Written to {out_file}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <eval_path>")
        sys.exit(1)
    merge_alpasim_logs(sys.argv[1])
