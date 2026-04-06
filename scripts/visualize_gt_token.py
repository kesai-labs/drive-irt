#!/usr/bin/env python
# coding: utf-8

# # Visualize Ground Truth Tokens
#
# Loop over every GT token from ranking results, render an animated MP4 with cameras + dual BEV.
#
# **Prerequisites**: `NUPLAN_MAPS_ROOT` must be set (done below). Run with the `alpasim_metric_navsim` kernel.

# In[ ]:


import io
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from PIL import Image
from tqdm import tqdm

# Set maps root before importing navsim (it reads env at import time)
os.environ["NUPLAN_MAPS_ROOT"] = str(
    Path("3rd_party/navsim_workspace/dataset/maps").resolve()
)

from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader
from navsim.visualization.bev import add_configured_bev_on_ax, add_trajectory_to_bev_ax
from navsim.visualization.camera import add_camera_ax
from navsim.visualization.config import BEV_PLOT_CONFIG, TRAJECTORY_CONFIG
from navsim.visualization.plots import configure_bev_ax


# In[ ]:


import subprocess

DATASET_ROOT = Path("3rd_party/navsim_workspace/dataset")
ITEM_PARAMS_CSV = "outputs/ranking/avg_epdms/2026.04.06.09.05.15/item_params.csv"
OUTPUT_DIR = "outputs/gt_visualizations"
FPS = 2
os.makedirs(OUTPUT_DIR, exist_ok=True)

tokens = pd.read_csv(ITEM_PARAMS_CSV)["scene_token"].tolist()
print(f"Loaded {len(tokens)} tokens")

for token in tqdm(tokens, desc="Tokens"):
    mp4_path = f"{OUTPUT_DIR}/{token}.mp4"
    if Path(mp4_path).exists():
        continue

    scene_loader = SceneLoader(
        data_path=DATASET_ROOT / "navsim_logs" / "test",
        original_sensor_path=DATASET_ROOT / "sensor_blobs" / "test",
        scene_filter=SceneFilter(
            num_history_frames=4,
            num_future_frames=10,
            has_route=False,
            frame_interval=1,
            tokens=[token],
        ),
        sensor_config=SensorConfig.build_all_sensors(),
    )
    scene = scene_loader.get_scene_from_token(token)
    frame_idx = scene.scene_metadata.num_history_frames - 1
    gt_trajectory = scene.get_future_trajectory()
    gif_frame_indices = list(range(frame_idx - 1, len(scene.frames)))

    # Pre-render static BEV at t=0 (with GT trajectory) once as an image
    bev_fig, bev_ax = plt.subplots(1, 1, figsize=BEV_PLOT_CONFIG["figure_size"])
    add_configured_bev_on_ax(bev_ax, scene.map_api, scene.frames[frame_idx])
    add_trajectory_to_bev_ax(bev_ax, gt_trajectory, TRAJECTORY_CONFIG["human"])
    configure_bev_ax(bev_ax)
    bev_ax.set_xticks([])
    bev_ax.set_yticks([])
    for spine in bev_ax.spines.values():
        spine.set_visible(False)
    bev_buf = io.BytesIO()
    bev_fig.savefig(bev_buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(bev_fig)
    bev_buf.seek(0)
    bev_static_img = Image.open(bev_buf).copy()
    bev_buf.close()

    # Render frames as raw RGBA and pipe directly to ffmpeg
    # Render first frame to determine dimensions
    first_fr = scene.frames[gif_frame_indices[0]]
    fig = plt.figure(figsize=(16, 9))
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    plt.close(fig)

    ffmpeg_proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "rgba",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "23",
            mp4_path,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    for fi in gif_frame_indices:
        fr = scene.frames[fi]

        fig = plt.figure(figsize=(16, 9))
        gs = GridSpec(
            3,
            4,
            figure=fig,
            width_ratios=[2.5, 1, 1, 2.5],
            height_ratios=[1, 1, 1],
            wspace=0.01,
            hspace=0.01,
        )

        ax_l0 = fig.add_subplot(gs[0, 0])
        ax_f0 = fig.add_subplot(gs[0, 1:3])
        ax_r0 = fig.add_subplot(gs[0, 3])
        ax_l1 = fig.add_subplot(gs[1, 0])
        ax_bev_static = fig.add_subplot(gs[1, 1])
        ax_bev_dynamic = fig.add_subplot(gs[1, 2])
        ax_r1 = fig.add_subplot(gs[1, 3])
        ax_l2 = fig.add_subplot(gs[2, 0])
        ax_b0 = fig.add_subplot(gs[2, 1:3])
        ax_r2 = fig.add_subplot(gs[2, 3])

        add_camera_ax(ax_l0, fr.cameras.cam_l0)
        add_camera_ax(ax_f0, fr.cameras.cam_f0)
        add_camera_ax(ax_r0, fr.cameras.cam_r0)
        add_camera_ax(ax_l1, fr.cameras.cam_l1)
        add_camera_ax(ax_r1, fr.cameras.cam_r1)
        add_camera_ax(ax_l2, fr.cameras.cam_l2)
        add_camera_ax(ax_b0, fr.cameras.cam_b0)
        add_camera_ax(ax_r2, fr.cameras.cam_r2)

        ax_bev_static.imshow(bev_static_img)
        ax_bev_static.set_aspect("equal")

        add_configured_bev_on_ax(ax_bev_dynamic, scene.map_api, fr)
        configure_bev_ax(ax_bev_dynamic)

        for a in [
            ax_l0,
            ax_f0,
            ax_r0,
            ax_l1,
            ax_r1,
            ax_l2,
            ax_b0,
            ax_r2,
            ax_bev_static,
            ax_bev_dynamic,
        ]:
            a.set_xticks([])
            a.set_yticks([])
            for spine in a.spines.values():
                spine.set_visible(False)

        t = (fi - frame_idx) * 0.5
        fig.text(
            0.5,
            0.98,
            f"t = {t:+.1f}s",
            fontsize=14,
            ha="center",
            va="top",
            weight="bold",
            bbox=dict(facecolor="white", alpha=0.7),
        )
        fig.subplots_adjust(
            wspace=0.01,
            hspace=0.01,
            left=0.005,
            right=0.995,
            top=0.96,
            bottom=0.005,
        )

        fig.canvas.draw()
        frame_data = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        ffmpeg_proc.stdin.write(frame_data.tobytes())
        plt.close(fig)

    ffmpeg_proc.stdin.close()
    ffmpeg_proc.wait()
    print(f"[{token}] Saved MP4")
