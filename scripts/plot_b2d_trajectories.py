#!/usr/bin/env python3
"""Plot trajectory vs GT path for every route in a B2D common-format JSON.

Usage:
    python scripts/plot_b2d_trajectories.py <agent_dir>

Example:
    python scripts/plot_b2d_trajectories.py data/alpasim_metric_b2d/100_b2d_alpasim_733
"""

import json
import sys
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np

agent_dir = Path(sys.argv[1])
data = json.load(open(agent_dir / "alpasim_metric_log.json"))
routes = data["evaluation"]

out_dir = agent_dir / "trajectory_plots"
out_dir.mkdir(exist_ok=True)

for route in routes:
    route_id = route["route"]
    traj = route["trajectory"]
    gt = route.get("gt_path", [])

    xs = np.array([wp["pose"][0] for wp in traj])
    ys = np.array([wp["pose"][1] for wp in traj])

    fig, ax = plt.subplots(figsize=(7, 7))

    # trajectory coloured by progress
    n = len(xs)
    sc = ax.scatter(xs, ys, c=np.arange(n), cmap="viridis", s=6, zorder=2)
    plt.colorbar(sc, ax=ax, label="waypoint index")

    # gt path
    if gt:
        gx, gy = zip(*gt)
        ax.plot(gx, gy, "--", color="grey", linewidth=1.5, zorder=1, label="gt_path")
        ax.scatter([gx[0]], [gy[0]], marker="*", color="gold", s=120, zorder=4, label="gt start")

    # collision waypoints
    col_xs = [wp["pose"][0] for wp in traj if any("collid" in inf.lower() for inf in wp["infractions"])]
    col_ys = [wp["pose"][1] for wp in traj if any("collid" in inf.lower() for inf in wp["infractions"])]
    if col_xs:
        ax.scatter(col_xs, col_ys, color="tomato", s=60, zorder=3, label="collision")

    ax.set_aspect("equal")
    ax.set_title(f"Route {route_id}  ({n} waypoints)", fontsize=11)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=8, loc="upper left")

    fig.savefig(out_dir / f"{route_id}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

print(f"Saved {len(routes)} plots to {out_dir}")
