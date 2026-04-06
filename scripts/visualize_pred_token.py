#!/usr/bin/env python
# coding: utf-8

# # Visualize Predicted Trajectories
#
# For each scene in `item_params.csv`, render a side-by-side static BEV showing the **current token** (left) and **previous token** (right), each with GT + predicted trajectory overlaid.
#
# **Prerequisites**: Run with the `alpasim_metric_navsim` kernel.

# In[ ]:


import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from tqdm import tqdm

os.environ["NUPLAN_MAPS_ROOT"] = str(
    Path("3rd_party/navsim_workspace/dataset/maps").resolve()
)

from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader
from navsim.visualization.bev import add_configured_bev_on_ax, add_trajectory_to_bev_ax
from navsim.visualization.config import BEV_PLOT_CONFIG, TRAJECTORY_CONFIG
from navsim.visualization.plots import configure_bev_ax


# In[ ]:


DATASET_ROOT = Path("3rd_party/navsim_workspace/dataset")
ITEM_PARAMS_CSV = "outputs/ranking/avg_epdms/2026.04.06.09.05.15/item_params.csv"
MAPPING_YAML = "3rd_party/navsim_workspace/navsim/navsim/planning/script/config/common/train_test_split/navhard_two_stage.yaml"
SUBMISSION_DIR = Path("data/navhard/submissions")
OUTPUT_DIR = Path("outputs/pred_visualizations")

# Load orig_token -> prev_token mapping
with open(MAPPING_YAML) as f:
    mapping_raw = yaml.safe_load(f)["reactive_all_mapping"]
orig_to_prev = {entry[0]: entry[1] for entry in mapping_raw}

# Load scene tokens from ranking output
item_tokens = pd.read_csv(ITEM_PARAMS_CSV)["scene_token"].tolist()
all_tokens = list({t for orig in item_tokens for t in (orig, orig_to_prev[orig])})

# All submission pickles
submission_pkls = sorted(SUBMISSION_DIR.glob("*.pkl"))
print(f"Submissions: {len(submission_pkls)}")
print(f"Tokens per submission: {len(item_tokens)}")
print(f"Unique scene tokens (orig + prev): {len(all_tokens)}")


# In[ ]:


# Load all scenes once (avoids reloading 147 logs per token)
scene_loader = SceneLoader(
    data_path=DATASET_ROOT / "navsim_logs" / "test",
    original_sensor_path=DATASET_ROOT / "sensor_blobs" / "test",
    scene_filter=SceneFilter(
        num_history_frames=4,
        num_future_frames=10,
        has_route=False,
        frame_interval=1,
        tokens=all_tokens,
    ),
    sensor_config=SensorConfig.build_no_sensors(),
)
scenes = {
    t: scene_loader.get_scene_from_token(t)
    for t in tqdm(all_tokens, desc="Loading scenes")
}
print(f"Loaded {len(scenes)} scenes")


# In[ ]:


def render_bev(ax, scene, pred_trajectory, title):
    """Render a single static BEV with GT and predicted trajectories."""
    frame_idx = scene.scene_metadata.num_history_frames - 1
    gt_trajectory = scene.get_future_trajectory()

    add_configured_bev_on_ax(ax, scene.map_api, scene.frames[frame_idx])
    add_trajectory_to_bev_ax(ax, gt_trajectory, TRAJECTORY_CONFIG["human"])
    add_trajectory_to_bev_ax(ax, pred_trajectory, TRAJECTORY_CONFIG["agent"])
    configure_bev_ax(ax)

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=10)


bev_size = BEV_PLOT_CONFIG["figure_size"]

for pkl_path in tqdm(submission_pkls, desc="Submissions"):
    sub_dir = OUTPUT_DIR / pkl_path.stem
    sub_dir.mkdir(parents=True, exist_ok=True)

    # Skip if all images already exist
    if all((sub_dir / f"{t}.jpg").exists() for t in item_tokens):
        continue

    with open(pkl_path, "rb") as f:
        submission = pickle.load(f)
    first_stage_preds = submission["first_stage_predictions"][0]

    for orig_token in item_tokens:
        out_path = sub_dir / f"{orig_token}.jpg"
        if out_path.exists():
            continue

        prev_token = orig_to_prev[orig_token]

        fig, (ax_orig, ax_prev) = plt.subplots(
            1, 2, figsize=(bev_size[0] * 2, bev_size[1])
        )

        render_bev(
            ax_orig,
            scenes[orig_token],
            first_stage_preds[orig_token],
            f"Current: {orig_token}",
        )
        render_bev(
            ax_prev,
            scenes[prev_token],
            first_stage_preds[prev_token],
            f"Previous: {prev_token}",
        )

        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight", format="jpeg")
        plt.close(fig)

print("Done")
