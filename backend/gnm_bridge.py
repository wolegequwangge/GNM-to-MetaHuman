# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Fixed template correspondences and evaluation in centimetres. No photo labels in fitting."""

from pathlib import Path
import json
import sys
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial.transform import Rotation
import torch
from model import HEAD, START, Identity

sys.path.insert(0, str(Path.cwd() / ".geom"))
import igl

out = Path("gnm_fit")
gn = np.load(".weights/v4_0/gnm_head.npz")
gf = gn["triangles"].astype(np.int64)
group = {k: v > 0.5 for k, v in zip(gn["vertex_group_names"], gn["vertex_groups"])}
roi = np.flatnonzero(group["hockey_mask"] & group["skin_exterior"])
glr_metadata = Path(".weights/glr_small/metadata.json")
glr_idx = np.array(
    json.loads(glr_metadata.read_text())["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"]
)
sparse = np.loadtxt(".gnm/gnm/shape/data/landmarks/head_sparse_68.txt")


def landmarks68(x):
    return (x[sparse[:, ::2].astype(int)] * sparse[:, 1::2, None]).sum(1)


# Lateral canthi, medial canthi, bridge/tip, subnasale, lip corners and midline, chin.
gids = [36, 39, 42, 45, 30, 33, 48, 54, 51, 57, 8]
mids = [825, 938, 4009, 3896, 17088, 17148, 12074, 6135, 12104, 12071, 16955]


def rigid(x, y):
    u, s, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    R = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    return R, y.mean(0) - x.mean(0) @ R


def closest(points, vertices, faces):
    sq, ids, y = igl.point_mesh_squared_distance(
        np.ascontiguousarray(points, dtype=float),
        np.ascontiguousarray(vertices, dtype=float),
        np.ascontiguousarray(faces, dtype=np.int64),
    )
    tri = faces[ids]
    a, b, c = vertices[tri].transpose(1, 0, 2).astype(float)
    n = np.cross(b - a, c - a)
    nn = np.clip((n * n).sum(1), 1e-20, None)
    weights = (
        np.stack(
            [
                (np.cross(b - y, c - y) * n).sum(1),
                (np.cross(c - y, a - y) * n).sum(1),
                (np.cross(a - y, b - y) * n).sum(1),
            ],
            1,
        )
        / nn[:, None]
    )
    assert np.isfinite(weights).all()
    return np.sqrt(sq), y, tri, weights, n / np.sqrt(nn[:, None])


def align(gnm, mh, faces, steps=12):
    # Rigid point-to-plane ICP only. No scale, no local warping.
    R, t = rigid(landmarks68(gnm)[gids], mh[mids])
    for _ in range(steps):
        q = gnm[roi] @ R + t
        d, y, _, _, n = closest(q, mh, faces)
        center = q.mean(0)
        A = np.c_[np.cross(q - center, n), n]
        b = ((y - q) * n).sum(1)
        w = (1 + (d / 0.35) ** 2) ** (-0.5)
        move = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]
        r = Rotation.from_rotvec(move[:3]).as_matrix().T
        R, t = R @ r, (t - center) @ r + center + move[3:]
    return R, t


def compact(m, x):
    return torch.cat((x[:HEAD], x[len(m.base) :]))


def bind_glr(m):
    # Only the two neutral *templates* enter this correspondence step.
    # Interpolate a small semantic correction before closest triangle search.
    x = gn["template_vertex_positions"] * 100.0
    y = compact(m, m(extras=True)).numpy()
    tri = m.triangles[:48004].numpy()
    R, t = align(x, y, tri)
    est = x @ R + t
    anchors = landmarks68(est)[gids]
    offset = y[mids] - anchors
    guide = RBFInterpolator(anchors, offset, kernel="thin_plate_spline", smoothing=0.22)
    src = est[glr_idx]
    warp = src + guide(src) * np.exp(-np.maximum(0, 9 - src[:, 2:]) ** 2 / 8)
    alltri = np.zeros((729, 3), np.int64)
    allw = np.zeros((729, 3))
    extra = (m.extra_faces - len(m.base) + HEAD).numpy()
    tooth = extra[:8350]
    # Don't fabricate tongue correspondences across incompatible mouth interiors.
    for key, faces in [("skin", tri), ("eyes", extra[8350:]), ("teeth", tooth)]:
        pick = group[key][glr_idx]
        d, _, f, w, _ = closest(warp[pick], y, faces)
        alltri[pick], allw[pick] = f, w
    return alltri, allw


def basis(m, parts):
    blocks = []
    for k, n in parts.items():
        w = torch.zeros(30705, 3, n)
        w.index_add_(
            0, getattr(m, k + "_ids"), getattr(m, k + "_basis")[:n].view(n, -1, 3).permute(1, 2, 0)
        )
        delta = torch.einsum("ab,ibk->iak", m.fit[:, :3], w[START:])
        delta[:HEAD] *= m.mask[:, :, None]
        blocks.append(delta)
    return torch.cat(blocks, -1).contiguous()
