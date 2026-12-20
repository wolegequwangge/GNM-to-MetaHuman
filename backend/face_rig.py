# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Epic 5.9 facial evaluation in PyTorch. Neutral head/neck pose, LOD0."""

import numpy as np
import torch
from torch import nn
import epic_dna as ep
from model import PRIMARY


def xyz_rotation(degrees):
    x, y, z = torch.deg2rad(degrees).unbind(-1)
    cx, cy, cz = x.cos(), y.cos(), z.cos()
    sx, sy, sz = x.sin(), y.sin(), z.sin()
    return torch.stack(
        [
            cy * cz,
            sx * sy * cz - cx * sz,
            cx * sy * cz + sx * sz,
            cy * sz,
            sx * sy * sz + cx * cz,
            cx * sy * sz - sx * cz,
            -sy,
            sx * cy,
            cx * cy,
        ],
        -1,
    ).reshape(*x.shape, 3, 3)


def mul(a, b):
    return (a @ b.unsqueeze(-1)).squeeze(-1)


class FaceRig(nn.Module):
    """Autograd from 251 expression controls and world bind positions to skinned vertices."""

    def __init__(self, r, meshes=PRIMARY):
        super().__init__()

        def put(name, a):
            self.register_buffer(name, torch.as_tensor(a))

        self.names = [r.getJointName(i) for i in range(r.getJointCount())]
        self.controls = [
            r.getRawControlName(i).split(".")[-1]
            for i in range(r.getRawControlCount())
            if r.getRawControlName(i).startswith("CTRL_expressions.")
        ]
        assert len(self.controls) == 251 and r.getRawControlCount() == 263
        parents, t, angles, R, J = ep.skeleton(r)
        put("parents", parents)
        put("angles", angles)
        put("rest_local", xyz_rotation(self.angles.double()).float())
        put("rest_world", R.astype("f4"))
        put("origins", J.astype("f4"))
        put("vertices", np.concatenate([ep.positions(r, i) for i in meshes]))
        offsets, bones, weights = ep.skin(r, meshes)
        put("offsets", offsets)
        put("bones", bones)
        put("weights", weights)
        put("ids", np.repeat(np.arange(len(offsets) - 1), np.diff(offsets)))
        depth = np.zeros(len(parents), int)
        for i, p in enumerate(parents[1:], 1):
            depth[i] = depth[p] + 1
        self.depth = int(depth.max())
        for i in range(1, self.depth + 1):
            put("level_" + str(i), np.flatnonzero(depth == i))
        put("matrix", ep.joint_matrix(r))
        self.raw = r.getRawControlCount()
        self.npsd = r.getPSDCount()
        put("psd_rows", np.array(r.getPSDRowIndices()) - self.raw)
        put("psd_cols", np.array(r.getPSDColumnIndices()))
        put("psd_weights", np.array(r.getPSDValues(), dtype=np.float32))

    def control_tensor(self, values):
        raw = self.matrix.new_zeros(len(self.controls))
        for key, value in values.items():
            raw[self.controls.index(key)] = value
        return raw

    def channels(self, raw):
        # Last 12 channels and 18 RBF outputs are for head/neck and kept at neutral.
        if raw.shape != (len(self.controls),):
            raise ValueError("expected 251 facial channels")
        inputs = nn.functional.pad(raw, (0, self.matrix.shape[1] - len(raw)))
        products = self.psd_weights * inputs[self.psd_cols]
        psd = raw.new_ones(self.npsd).scatter_reduce(0, self.psd_rows, products, "prod").clamp(max=1)
        full = torch.cat([inputs[: self.raw], psd, inputs[self.raw + self.npsd :]])
        return (self.matrix @ full).reshape(-1, 9)

    def local_translations(self, joints):
        p = self.parents[1:]
        return torch.cat([joints[:1], mul(self.rest_world[p].transpose(1, 2), joints[1:] - joints[p])])

    def pose(self, channels, joints):
        # RigGeometry::EvaluateJointDeltas. Rest orientation precedes the delta.
        R = (self.rest_local @ xyz_rotation(channels[:, 3:6])) * (1 + channels[:, None, 6:9])
        t = self.local_translations(joints) + channels[:, :3]
        for level in range(1, self.depth + 1):
            i = getattr(self, "level_" + str(level))
            p = self.parents[i]
            t = t.index_copy(0, i, t[p] + mul(R[p], t[i]))
            R = R.index_copy(0, i, R[p] @ R[i])
        return R, t

    def deform(self, channels, joints, vertices):
        R, t = self.pose(channels, joints)
        change = R @ self.rest_world.transpose(1, 2) - torch.eye(3, device=R.device, dtype=R.dtype)
        delta = (
            mul(change[self.bones], vertices[self.ids] - joints[self.bones]) + (t - joints)[self.bones]
        )
        return vertices.index_add(0, self.ids, delta * self.weights[:, None])

    def forward(self, raw, joints=None, vertices=None):
        return self.deform(
            self.channels(raw),
            self.origins if joints is None else joints,
            self.vertices if vertices is None else vertices,
        )
