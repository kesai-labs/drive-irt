import io
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader
from navsim.visualization.plots import plot_cameras_frame


DATASET_ROOT = Path("3rd_party/navsim_workspace/dataset"))
ITEM_PARAMS_CSV = sorted(
    Path("outputs/ranking/navhard_leaderboard").rglob("item_params.csv")
)[-1]
OUT_DIR = Path("outputs/gt_visualizations_bev")
OUT_DIR.mkdir(parents=True, exist_ok=True)

tokens: list[str] = pd.read_csv(ITEM_PARAMS_CSV)["item_id"].tolist()
print(f"{len(tokens)} routes  |  item_params: {ITEM_PARAMS_CSV}")

for token in tqdm(tokens, desc="Rendering"):
    out_path = OUT_DIR / f"{token}.png"
    if out_path.exists():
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

    fig, _ = plot_cameras_frame(scene, frame_idx)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    Image.open(buf).save(out_path)
    buf.close()

print(f"Saved {len(tokens)} PNGs to {OUT_DIR}")
