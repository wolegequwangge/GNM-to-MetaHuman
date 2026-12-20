# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Differentiable Epic LOD0 identity model. Distances in cm."""

import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import epic_dna as ep
from epic_dna import ROOT

HEAD, START, END = 24049, 870, 24919
PRIMARY = (0, 1, 3, 4)


class Identity(nn.Module):
    def __init__(self, root=ROOT):
        super().__init__()
        self.root = Path(root)
        b = ep.body_data(self.root)
        r = ep.read(self.root / "SKM_Face.dna")
        mean, patches = ep.regional_pca(self.root)
        native = np.concatenate([ep.positions(r, i) for i in PRIMARY])
        fit, mask = ep.registration(native[:HEAD], b["base"], self.root)
        self.names = b["names"]
        self.body_names = b["joint_names"]
        self.modes = {k: len(v[2]) for k, v in patches.items()}

        def put(name, v):
            self.register_buffer(name, torch.as_tensor(v))

        for k in (
            "base",
            "quads",
            "global_map",
            "rows",
            "cols",
            "values",
            "joint_base",
            "joint_basis",
            "dependent",
            "coupling",
            "surface",
            "surface_vids",
        ):
            put(k, b[k])
        q = torch.where(torch.from_numpy(b["diagonal"])[:, None], self.quads.roll(-1, 1), self.quads)
        put("triangles", q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3))
        put("global_basis", torch.stack([self.local_delta(col) for col in self.global_map.T]))
        put("mean", mean)
        put("fit", fit)
        put("mask", mask[:, None])
        for key, (ids, w, basis) in patches.items():
            put(key + "_ids", ids)
            put(key + "_basis", (basis * w[None, :, None]).reshape(len(basis), -1))
        self.order_error = float(
            np.linalg.norm(mean - np.concatenate([ep.skeleton(r)[-1], native]), axis=1).max()
        )
        if self.order_error > 0.03:
            raise ValueError("PCA order mismatch")
        anchors, extra = [], []
        native = torch.from_numpy(native)
        for idx, start, stop in [(1, 24049, 28295), (3, 28295, 29065), (4, 29065, 29835)]:
            center = native[start:stop].mean(0)
            anchors.append((native[:HEAD] - center).norm(dim=1).topk(128, largest=False).indices)
            extra.append(ep.topology(r, idx) + len(self.base) + start - HEAD)
        put("anchors", torch.stack(anchors))
        put("extra_faces", np.concatenate(extra))
        put("part", torch.repeat_interleave(torch.arange(3), torch.tensor([4246, 770, 770])))
        shared = [
            (i, self.body_names.index(r.getJointName(i)))
            for i in range(START)
            if r.getJointName(i) in self.body_names
        ]
        put("shared_face", torch.tensor([i for i, j in shared]))
        put("shared_body", torch.tensor([j for i, j in shared]))

    def body_joints(self, body=None, local=None, vertices=None):
        """Unposed, unscaled body. Optional custom surface for attachment joints."""
        coeff = (
            self.global_map @ body if body is not None else self.global_map.new_zeros(len(self.names))
        )
        if local is not None:
            coeff = coeff + local
        core = self.joint_base + self.joint_basis @ coeff[-self.joint_basis.shape[-1] :]
        J = core.index_copy(0, self.dependent, self.coupling @ core)
        if vertices is None:
            vertices = self(body, local)
        return J.index_copy(0, self.surface, vertices[self.surface_vids])

    def identity_json(self, path):
        face = {}
        for name, value in json.loads(Path(path).read_text()).items():
            region, idx = name.split(":")
            if region not in face:
                face[region] = self.mean.new_zeros(self.modes[region])
            face[region][int(idx)] = value
        return face

    def aligned_joints(self, points):
        joints = points[:START] @ self.fit[:, :3].T + self.fit[:, 3]
        return joints.index_copy(0, self.shared_face, self.joint_base[self.shared_body])

    def face_bind(self, face, native=False):
        """World-space neutral joints and four primary meshes for the default body."""
        points = self.face_points(face)
        if native:
            return points[:START], points[START:]
        joints = self.aligned_joints(points)
        v = self(face=face, extras=True)
        return joints, torch.cat([v[:HEAD], v[len(self.base) :]])

    def local_delta(self, local):
        return torch.zeros_like(self.base).index_add(
            0, self.rows, self.values * local[self.cols, None]
        )

    def face_points(self, face):
        pts = self.mean
        for key, coeff in face.items():
            delta = (coeff @ getattr(self, key + "_basis")).view(-1, 3)
            pts = pts.index_add(0, getattr(self, key + "_ids"), delta)
        return pts

    def forward(self, body=None, local=None, face=None, extras=False):
        """Single identity. body [15], local [429], face {region: [modes]}."""
        v = self.base
        if body is not None:
            v = v + (body @ self.global_basis.flatten(1)).view(-1, 3)
        if local is not None:
            v = v + self.local_delta(local)
        points = self.face_points(face or {})
        linear = self.fit[:, :3].T
        delta = ((points[START:END] - self.mean[START:END]) @ linear) * self.mask
        result = torch.cat((v[:HEAD] + delta, v[HEAD:]))
        if extras:
            shift = (v - self.base)[self.anchors].mean(1)[self.part]
            result = torch.cat((result, points[END:] @ linear + self.fit[:, 3] + shift))
        return result
