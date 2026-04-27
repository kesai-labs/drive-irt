import io
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from alpasim_metric.datasets.navhard_leaderboard.dataset import NavHardLeaderboard
from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader
from navsim.visualization.bev import add_trajectory_to_bev_ax
from navsim.visualization.config import TRAJECTORY_CONFIG
from navsim.visualization.plots import plot_cameras_frame
from PIL import Image
from tqdm.auto import tqdm
from omegaconf import OmegaConf
from hydra.utils import instantiate


DATASET_ROOT = Path("3rd_party/navsim_workspace/dataset")
ITEM_PARAMS_CSV = sorted(
    Path("outputs/ranking/navhard_leaderboard").rglob("item_params.csv")
)[-1]
SUBMISSIONS_DIR = Path("3rd_party/navhard/submissions")
OUT_DIR = Path("outputs/submission_visualizations")

COMMAND_LABELS = ["LEFT", "STRAIGHT", "RIGHT", "UNKNOWN"]

# Red prediction trajectory to stand out vs GT green (human) / blue (agent).
PRED_TRAJ_CONFIG = {
    **TRAJECTORY_CONFIG["human"],
    "fill_color": "#d62728",
    "line_color": "#d62728",
}


def render_submission(pkl_path: Path, tokens: list[str], team_name: str) -> str:
    try:
        with open(pkl_path, "rb") as f:
            sub = pickle.load(f)
    except Exception as e:
        return f"SKIP {pkl_path.name}: {type(e).__name__}: {e}"

    pred_dict = sub["first_stage_predictions"][0]

    out_subdir = OUT_DIR / team_name
    out_subdir.mkdir(parents=True, exist_ok=True)

    pending = [
        t for t in tokens if t in pred_dict and not (out_subdir / f"{t}.png").exists()
    ]
    missing = [t for t in tokens if t not in pred_dict]
    if not pending:
        return f"{team_name}: nothing to do (missing preds for {len(missing)} tokens)"

    scene_loader = SceneLoader(
        data_path=DATASET_ROOT / "navsim_logs" / "test",
        original_sensor_path=DATASET_ROOT / "sensor_blobs" / "test",
        scene_filter=SceneFilter(
            num_history_frames=4,
            num_future_frames=10,
            has_route=False,
            frame_interval=1,
            tokens=pending,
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

    for token in pending:
        scene = scene_loader.get_scene_from_token(token)
        frame_idx = scene.scene_metadata.num_history_frames - 1

        fig, ax = plot_cameras_frame(scene, frame_idx)

        bev_ax = ax[1, 1]
        add_trajectory_to_bev_ax(bev_ax, scene.get_history_trajectory(), TRAJECTORY_CONFIG["agent"])
        add_trajectory_to_bev_ax(bev_ax, pred_dict[token], PRED_TRAJ_CONFIG)

        ego_status = scene.frames[frame_idx].ego_status
        v_fwd, v_left = map(float, ego_status.ego_velocity)
        a_fwd, a_left = map(float, ego_status.ego_acceleration)
        speed = float(np.linalg.norm(ego_status.ego_velocity))
        cmd_idx = int(np.argmax(ego_status.driving_command))
        cmd = COMMAND_LABELS[cmd_idx] if ego_status.driving_command.any() else "UNKNOWN"
        header = (
            f"{team_name}    {token}    speed {speed:.2f} m/s ({speed * 3.6:.1f} km/h)    cmd {cmd}\n"
            f"v_forward {v_fwd:+.2f}    v_right {-v_left:+.2f}    "
            f"a_forward {a_fwd:+.2f}    a_right {-a_left:+.2f}    [m/s, m/s²]    "
            f"(red=prediction, blue=history)"
        )
        w, h = fig.get_size_inches()
        header_inches = 1.5
        fig.set_size_inches(w, h + header_inches)
        fig.subplots_adjust(top=h / (h + header_inches) - 0.005)
        fig.suptitle(header, fontsize=18, y=0.985, family="monospace", va="top")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)
        buf.seek(0)
        Image.open(buf).save(out_subdir / f"{token}.png")
        buf.close()

    suffix = f" (skipped {len(missing)} tokens missing from preds)" if missing else ""
    return f"{team_name}: rendered {len(pending)}{suffix}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokens = pd.read_csv(ITEM_PARAMS_CSV)["item_id"].tolist()
    dataset = instantiate(
        OmegaConf.load("alpasim_metric/configs/datasets/navhard_leaderboard.yaml")
    )
    dataset.load()
    name_map = {s.eval_dir: s.team_name for s in dataset.metas_dict["submissions"]}

    pkl_files = [p for p in sorted(SUBMISSIONS_DIR.glob("*.pkl")) if p.stem in name_map]
    print(
        f"{len(pkl_files)} submissions  |  {len(tokens)} tokens each  |  "
        f"item_params: {ITEM_PARAMS_CSV}"
    )

    with ProcessPoolExecutor(max_workers=64) as pool:
        futures = {
            pool.submit(render_submission, p, tokens, name_map[p.stem]): p
            for p in pkl_files
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Submissions"):
            print(fut.result())

    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
