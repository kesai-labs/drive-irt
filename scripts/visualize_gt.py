import io
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader
from navsim.visualization.bev import add_trajectory_to_bev_ax
from navsim.visualization.config import TRAJECTORY_CONFIG
from navsim.visualization.plots import plot_cameras_frame


REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = REPO_ROOT / "3rd_party/navsim_workspace/dataset"
ITEM_PARAMS_CSV = sorted(
    (REPO_ROOT / "outputs/ranking/navhard_leaderboard").rglob("item_params.csv")
)[-1]
OUT_DIR = REPO_ROOT / "outputs/gt_visualizations_bev"
NUM_WORKERS = 225

# driving_command is one-hot over [LEFT, STRAIGHT, RIGHT, UNKNOWN]
COMMAND_LABELS = ["LEFT", "STRAIGHT", "RIGHT", "UNKNOWN"]


def render_token(token: str) -> str:
    out_path = OUT_DIR / f"{token}.png"
    if out_path.exists():
        return token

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
        sensor_config=SensorConfig(
            cam_f0=[3],
            cam_l0=[3],
            cam_l1=[3],
            cam_l2=[3],
            cam_r0=[3],
            cam_r1=[3],
            cam_r2=[3],
            cam_b0=[3],
            lidar_pc=False,
        ),
    )
    scene = scene_loader.get_scene_from_token(token)
    frame_idx = scene.scene_metadata.num_history_frames - 1  # t = 0

    fig, ax = plot_cameras_frame(scene, frame_idx)

    bev_ax = ax[1, 1]
    add_trajectory_to_bev_ax(bev_ax, scene.get_history_trajectory(), TRAJECTORY_CONFIG["agent"])
    add_trajectory_to_bev_ax(bev_ax, scene.get_future_trajectory(), TRAJECTORY_CONFIG["human"])

    ego_status = scene.frames[frame_idx].ego_status
    # navsim ego frame: x forward, y left → v_right = -vy, a_right = -ay
    v_fwd, v_left = map(float, ego_status.ego_velocity)
    a_fwd, a_left = map(float, ego_status.ego_acceleration)
    speed = float(np.linalg.norm(ego_status.ego_velocity))
    cmd_idx = int(np.argmax(ego_status.driving_command))
    cmd = COMMAND_LABELS[cmd_idx] if ego_status.driving_command.any() else "UNKNOWN"
    header = (
        f"{token}    speed {speed:.2f} m/s ({speed * 3.6:.1f} km/h)    cmd {cmd}\n"
        f"v_forward {v_fwd:+.2f}    v_right {-v_left:+.2f}    "
        f"a_forward {a_fwd:+.2f}    a_right {-a_left:+.2f}    [m/s, m/s²]"
    )
    w, h = fig.get_size_inches()
    header_inches = 1.5
    fig.set_size_inches(w, h + header_inches)
    fig.subplots_adjust(top=h / (h + header_inches) - 0.005)
    fig.suptitle(header, fontsize=20, y=0.985, family="monospace", va="top")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    buf.seek(0)
    Image.open(buf).save(out_path)
    buf.close()
    return token


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokens: list[str] = pd.read_csv(ITEM_PARAMS_CSV)["item_id"].tolist()
    print(f"{len(tokens)} routes  |  {NUM_WORKERS} workers  |  item_params: {ITEM_PARAMS_CSV}")

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as pool:
        futures = [pool.submit(render_token, tok) for tok in tokens]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Rendering"):
            fut.result()

    print(f"Saved {len(tokens)} PNGs to {OUT_DIR}")


if __name__ == "__main__":
    main()
