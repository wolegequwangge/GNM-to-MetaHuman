# SPDX-License-Identifier: GPL-3.0-or-later
"""Read only numeric arrays. Positions are converted from bind cm to Blender metres."""

import csv
from pathlib import Path
import re
import numpy as np

LOCAL = np.array(((1, 0, 0), (0, 0, -1), (0, 1, 0)), dtype="f4")
CAMERA = np.array(((1, 0, 0), (0, 0, 1), (0, -1, 0)), dtype="f4")


def table(path, n, width):
    with path.open(encoding="utf8", newline="") as handle:
        reader = csv.reader(handle)
        headers = next(reader)
        if len(headers) != width + 2 or headers[:2] != ["frame", "time_s"]:
            raise ValueError("Unexpected columns in " + path.name)
        a = np.array([next(reader) for _ in range(n)], dtype="f8")
        if next(reader, None) is not None or not np.isfinite(a).all() or a.shape != (n, width + 2):
            raise ValueError("Frame count or values invalid in " + path.name)
    if not np.array_equal(a[:, 0], np.arange(n)):
        raise ValueError("Frame order mismatch")
    return headers[2:], a[:, 1], a[:, 2:]


def read(path):
    root = Path(path)
    v = np.load(root / "direct.npy", allow_pickle=False, mmap_mode="r")
    if v.ndim != 3 or v.shape[1:] != (29835, 3) or not 2 <= len(v) <= 100 or v.dtype != np.float32:
        raise ValueError("Expected 2–100 LOD0 frames of float32 coordinates")
    if not np.isfinite(v).all():
        raise ValueError("Non-finite vertices")
    with np.load(root / "bind.npz", allow_pickle=False) as bind:
        f, R, t = bind["faces"], bind["R"], bind["t"]
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or not 0 < len(f) < 150000
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= v.shape[1]
    ):
        raise ValueError("Invalid topology")
    if (
        R.shape != (3, 3)
        or t.shape != (3,)
        or not np.isfinite(t).all()
        or not np.allclose(R @ R.T, np.eye(3), atol=1e-4)
    ):
        raise ValueError("Invalid bind transform")
    names, time, raw = table(root / "direct.csv", len(v), 251)
    if len(set(names)) != 251 or not all(
        re.fullmatch(r"CTRL_expressions\.[A-Za-z0-9_]+", k) for k in names
    ):
        raise ValueError("Expected unique raw expression names")
    if raw.min() < 0 or raw.max() > 1:
        raise ValueError("Controls outside 0–1")
    columns, pose_time, head = table(root / "head_pose.csv", len(v), 12)
    if columns != [f"R{i}{j}" for i in range(3) for j in range(3)] + ["tx_m", "ty_m", "tz_m"]:
        raise ValueError("Unknown pose columns")
    if (
        not np.allclose(pose_time, time)
        or not np.allclose(time, np.arange(len(v)) * time[1])
        or not 1 / 240 <= time[1] <= 1
    ):
        raise ValueError("Invalid time base")
    rot = CAMERA @ head[:, :9].reshape(-1, 3, 3) @ LOCAL.T
    if not np.allclose(np.linalg.det(rot), 1, atol=1e-4):
        raise ValueError("Invalid head pose")
    # Row vectors. Apply the rigid head motion separately as an object track.
    coords = np.ascontiguousarray(
        (v - t.astype("f4")) @ (R.T.astype("f4") @ LOCAL.T * 0.01), dtype="f4"
    )
    return coords, f, names, raw, rot, head[:, 9:] @ CAMERA.T, 1 / time[1]
