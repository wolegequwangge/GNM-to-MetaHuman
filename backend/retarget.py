# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Convert the GNM result to head-local geometry for the fixed MetaHuman rig."""

import numpy as np
import torch
import epic_dna as ep
from face_rig import FaceRig
from gnm_bridge import glr_idx, group
from motion_geometry import Geometry
from motion_identity import identity
from motion_rig import Skin, channels, pose
from motion_settings import SHOWCASE

from retarget_motion import csv_curves, enabled_controls, optimize
from solve_motion import gpu, npy


def track(dest, *, local_cache, source):
    """Separate the JAX head joint's rigid transform from the posed world mesh.

    This preserves the subject, pose correctives, eyes and camera of each JAX
    fit. It uses neither the PyTorch fitted neutral nor its camera.
    """
    cache, path = (local_cache, local_cache / "google_video/google.npz")
    with np.load(cache / "landmarks.npz") as f:
        obs = dict(f)
    with np.load(path) as f:
        fit = dict(f)
    src = str(source)
    assert str(obs["source"]) == str(fit["source"]) == src
    assert fit["steps"] == 6000 and fit["fps"] == obs["fps"]
    assert fit["world"].shape == (len(obs["landmarks"]), 17821, 3) and fit["focal"].shape == (2,)
    np.testing.assert_array_equal(fit["size"], obs["size"])
    np.testing.assert_array_equal(fit["landmark_ids"], glr_idx)
    with np.load(".weights/v4_0/gnm_head.npz") as model:
        assert model["joint_names"][1] == "head"
        center = (
            model["template_joint_positions"][1]
            + fit["identity"] @ model["joint_identity_basis"][:, 1]
        )
    head = fit["joints"][:, 1].astype(np.float64)
    R = head[:, :3, :3]
    t = head[:, :3, 3] - R @ center
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-5)
    local = ((fit["world"] - t[:, None]) @ R).astype(np.float32)
    cam = local[:, glr_idx] @ R.transpose(0, 2, 1) + t[:, None]
    uv = cam[:, :, :2] * fit["focal"] / cam[:, :, 2:] + fit["size"] * 0.5
    np.testing.assert_allclose(uv, fit["projection"], atol=0.002, rtol=0)
    data = {
        k: fit[k]
        for k in (
            "identity",
            "neutral",
            "expression",
            "focal",
            "projection",
            "landmark_ids",
            "keys",
            "size",
            "source",
            "fps",
            "rotations",
            "translation",
        )
    }
    data.update(
        vertices=local,
        R=R.astype("f4"),
        t=t.astype("f4"),
        eyes=fit["rotations"][:, 2:],
        visible=group["skin_exterior"][glr_idx][None] & (obs["weights"] > 0),
    )
    np.savez(dest / "gnm.npz", **data)
    return data, obs, fit
