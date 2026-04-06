#!/usr/bin/env python
# coding: utf-8

# # Generate Front Camera Thumbnails
#
# Save a JPG thumbnail of the front camera (CAM_F0) at t=0 for every token in item_params.csv.
#
# **Prerequisites**: Run with the `alpasim_metric_navsim` kernel.

# In[ ]:


import os
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

os.environ["NUPLAN_MAPS_ROOT"] = str(
    Path("3rd_party/navsim_workspace/dataset/maps").resolve()
)

from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader


# In[ ]:


DATASET_ROOT = Path("3rd_party/navsim_workspace/dataset")
ITEM_PARAMS_CSV = "outputs/ranking/avg_epdms/2026.04.06.09.05.15/item_params.csv"
OUTPUT_DIR = Path("outputs/thumbnails_front_camera")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tokens = pd.read_csv(ITEM_PARAMS_CSV)["scene_token"].tolist()
print(f"Loaded {len(tokens)} tokens")

# Load all scenes at once (only front camera) to avoid reloading logs per token
scene_loader = SceneLoader(
    data_path=DATASET_ROOT / "navsim_logs" / "test",
    original_sensor_path=DATASET_ROOT / "sensor_blobs" / "test",
    scene_filter=SceneFilter(
        num_history_frames=4,
        num_future_frames=10,
        has_route=False,
        frame_interval=1,
        tokens=tokens,
    ),
    sensor_config=SensorConfig(
        cam_f0=True,
        cam_l0=False,
        cam_l1=False,
        cam_l2=False,
        cam_r0=False,
        cam_r1=False,
        cam_r2=False,
        cam_b0=False,
        lidar_pc=False,
    ),
)


# In[ ]:


for token in tqdm(tokens, desc="Thumbnails"):
    out_path = OUTPUT_DIR / f"{token}.jpg"
    if out_path.exists():
        continue

    scene = scene_loader.get_scene_from_token(token)
    frame_idx = scene.scene_metadata.num_history_frames - 1
    img_array = scene.frames[frame_idx].cameras.cam_f0.image
    Image.fromarray(img_array).save(out_path, quality=85)

print(f"Done. {len(tokens)} thumbnails saved to {OUTPUT_DIR}")
