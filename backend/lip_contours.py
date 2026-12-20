# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Estimate mouth contact from GNM GLR detections, in source pixel coordinates."""

import torch
from torch.nn.functional import normalize
from solve_motion import gpu


class LipContours:
    def __init__(self, obs):
        # GNM Head v4 GLR vertex samples ordered from image left to right.
        upper = [668, 667, 666, 665, 311, 312, 313, 314, 315]
        lower = [669, 670, 671, 672, 320, 319, 318, 317, 316]
        indices = [upper, lower]
        xy = gpu(obs["landmarks"][:, indices])
        w = gpu(obs["weights"][:, indices])
        valid = torch.isfinite(xy).all(-1) & (w > 0)
        self.lines = xy.nan_to_num()
        self.conf = (w.nan_to_num() / w.nan_to_num().mean((1, 2), keepdim=True).clamp_min(1e-8)).clamp(
            0, 1
        ).sqrt() * valid
        # Normal separation resists in-plane roll. Locate the two sides independently.
        axis = normalize(self.lines[:, :, -1].mean(1) - self.lines[:, :, 0].mean(1), dim=-1)
        vertical = torch.stack([-axis[:, 1], axis[:, 0]], 1)
        gap = ((self.lines[:, 1] - self.lines[:, 0]) * vertical[:, None]).sum(2)
        width = (self.lines[:, :, -1] - self.lines[:, :, 0]).norm(dim=2).mean(1).clamp_min(1.0)
        opening = ((gap / width[:, None] - 0.018) / 0.048).clamp(0, 1)
        closed = (1 - opening) * self.conf.amin(1)
        self.closed = torch.nn.functional.interpolate(
            closed[:, None], size=21, mode="linear", align_corners=True
        )[:, 0]
        self.gap = gap[:, 4].clamp_min(0)
        self.tip_confidence = self.conf[:, :, 4].amin(1)

    def normal_cost(self, uv):
        # Closest segment is constant for a single Gauss-Newton-like linearization.
        # Only displacement normal to the detected lip edge contributes.
        with torch.no_grad():
            a = self.lines[:, :, :-1]
            vec = self.lines[:, :, 1:] - a
            length = vec.square().sum(-1)
            offsets = uv[:, :, :, None] - a[:, :, None]
            t = ((offsets * vec[:, :, None]).sum(-1) / length[:, :, None].clamp_min(0.001)).clamp(0, 1)
            closest = a[:, :, None] + t[..., None] * vec[:, :, None]
            valid = (length > 0.01) & (self.conf[:, :, :-1] > 0) & (self.conf[:, :, 1:] > 0)
            d = (uv[:, :, :, None] - closest).square().sum(-1)
            j = d.masked_fill(~valid[:, :, None], torch.inf).argmin(3)
            n = normalize(torch.stack([-vec[..., 1], vec[..., 0]], -1), dim=-1)
            target = closest.gather(3, j[..., None, None].expand(-1, -1, -1, 1, 2)).squeeze(3)
            normal = n.gather(2, j[..., None].expand(-1, -1, -1, 2))
            conf = (self.conf[:, :, :-1].minimum(self.conf[:, :, 1:]) * valid).gather(2, j)
        err = ((uv - target) * normal).sum(-1)
        return (conf * 2 * ((1 + (err / 2.5).square()).sqrt() - 1)).mean((1, 2))
