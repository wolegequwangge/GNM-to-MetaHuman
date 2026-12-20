# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Batched PSD, FK and skinning for editable raw controls."""

import torch
from face_rig import mul, xyz_rotation


def channels(rig, raw):
    n = len(raw)
    padded = torch.nn.functional.pad(raw, (0, rig.matrix.shape[1] - len(rig.controls)))
    products = rig.psd_weights * padded[:, rig.psd_cols]
    psd = (
        raw.new_ones((n, rig.npsd))
        .scatter_reduce(1, rig.psd_rows.expand(n, -1), products, "prod")
        .clamp(max=1)
    )
    x = torch.cat((padded[:, : rig.raw], psd, padded[:, rig.raw + rig.npsd :]), 1)
    return (x @ rig.matrix.T).view(n, -1, 9)


def pose(rig, raw):
    c = channels(rig, raw)
    R = (rig.rest_local @ xyz_rotation(c[..., 3:6])) * (1 + c[..., None, 6:])
    t = rig.local_translations(rig.origins) + c[..., :3]
    for level in range(1, rig.depth + 1):
        i = getattr(rig, "level_" + str(level))
        p = rig.parents[i]
        t = t.index_copy(1, i, t[:, p] + mul(R[:, p], t[:, i]))
        R = R.index_copy(1, i, R[:, p] @ R[:, i])
    change = R @ rig.rest_world.transpose(1, 2) - torch.eye(3, device=R.device)
    return torch.cat([change, (t - rig.origins).unsqueeze(-1)], dim=3)


class Skin:
    """Precompute weighted local offsets. Optionally sample only barycentric markers."""

    def __init__(self, rig, tri=None, bary=None):
        if tri is None:
            ids, b, w = rig.ids, rig.bones, rig.weights
            v = rig.vertices[ids]
            self.base = rig.vertices
        else:
            indices = torch.as_tensor(tri, device=rig.ids.device).long()
            weights = torch.as_tensor(bary, device=rig.weights.device, dtype=rig.weights.dtype)
            self.base = (rig.vertices[indices] * weights[..., None]).sum(1)
            verts = indices.flatten()
            count = rig.offsets[verts + 1] - rig.offsets[verts]
            rows = torch.repeat_interleave(torch.arange(len(verts), device=verts.device), count)
            src = (
                rig.offsets[verts[rows]]
                + torch.arange(len(rows), device=verts.device)
                - (count.cumsum(0) - count)[rows]
            )
            ids, b = rows // indices.shape[1], rig.bones[src]
            w = rig.weights[src] * weights.flatten()[rows]
            v = rig.vertices[verts[rows]]
        self.ids = ids
        self.b = b
        self.offsets = torch.cat([v - rig.origins[b], torch.ones_like(w[:, None])], -1) * w[:, None]

    def __call__(self, mats):
        offset = mul(mats[:, self.b], self.offsets.unsqueeze(0))
        return self.base.unsqueeze(0).expand(len(mats), -1, -1).index_add(1, self.ids, offset)
