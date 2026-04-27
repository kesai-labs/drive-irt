"""Helpers for reading raw NAVSIM dataset state."""

from __future__ import annotations

import enum
import pickle
from functools import lru_cache
from math import hypot
from pathlib import Path
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]

ATTR_CSV = (
    _REPO_ROOT
    / "3rd_party/navsim_workspace/dataset/navhard_two_stage/synthetic_scenes_attributes.csv"
)
LOGS_DIR = _REPO_ROOT / "3rd_party/navsim_workspace/dataset/navsim_logs/test"


class DrivingCommand(enum.IntEnum):
    """Navigation command at a navsim frame.

    Values match the index in the one-hot driving_command array stored
    on each frame. To decode: DrivingCommand(int(cmd.argmax())).
    """

    LEFT = 0
    STRAIGHT = 1
    RIGHT = 2
    UNKNOWN = 3


def read_ego_state(
    token: str,
    attr_csv: Path = ATTR_CSV,
    logs_dir: Path = LOGS_DIR,
) -> dict[str, Any]:
    """Return ego speed, navigation command, and metadata at t=0.

    token is the scene's previous_original_scene_initial_token from the
    synthetic-scenes attribute table. The returned dict contains:
    token, log_name, frame_idx, timestamp, speed_mps, vx, vy, ax, ay,
    driving_command (one-hot array), driving_command_label
    (DrivingCommand enum).
    """
    # Two-step lookup: scene token -> log name -> frame.
    # Both helpers are LRU-cached so repeated calls stay cheap.
    log_name = _read_scene_to_log(attr_csv)[token]
    frame = _read_log_frames(logs_dir / f"{log_name}.pkl")[token]

    # ego_dynamic_state stores planar velocity and acceleration.
    # Speed is the magnitude of the (vx, vy) vector.
    vx, vy, ax, ay = frame["ego_dynamic_state"]
    cmd = frame["driving_command"]
    return {
        "token": token,
        "log_name": log_name,
        "frame_idx": frame["frame_idx"],
        "timestamp": frame["timestamp"],
        "speed_mps": hypot(vx, vy),
        "vx": vx,
        "vy": vy,
        "ax": ax,
        "ay": ay,
        "driving_command": cmd,
        "driving_command_label": DrivingCommand(int(cmd.argmax())),
    }


@lru_cache(maxsize=1)
def _read_scene_to_log(attr_csv: Path) -> dict[str, str]:
    """Build a {scene_token: log_name} map from the attributes CSV.

    Cached because every call to read_ego_state hits this lookup, but
    the CSV itself is small and never changes within a process.
    """
    # Drop duplicate tokens so the resulting dict has a deterministic
    # one-to-one mapping (the CSV may list a scene under multiple rows).
    df = pd.read_csv(
        attr_csv, usecols=["log_name", "previous_original_scene_initial_token"]
    ).drop_duplicates("previous_original_scene_initial_token")
    return dict(zip(df["previous_original_scene_initial_token"], df["log_name"]))


@lru_cache(maxsize=64)
def _read_log_frames(log_path: Path) -> dict[str, dict]:
    """Load a navsim log pickle and index its frames by token.

    Cached so repeated lookups against the same log don't re-unpickle
    a multi-MB blob each time. maxsize=64 covers a typical working set
    of recently touched logs.
    """
    frames = pickle.loads(log_path.read_bytes())
    return {f["token"]: f for f in frames}
