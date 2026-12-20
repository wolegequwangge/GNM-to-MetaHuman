# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Geometric targets in the neutral MetaHuman head frame. All positions in mm."""

import json
import numpy as np
import torch
from torch.nn.functional import normalize
import epic_dna as ep
from gnm_bridge import group, glr_idx, sparse
from motion_rig import Skin, pose
from lip_contours import LipContours
from motion_settings import DEFAULTS
from solve_motion import gpu, npy


def front_samples(x, ids):
    """Correspond the tip and two cross sections by normalized tongue geometry."""
    xyz = x[ids]
    tip = ids[xyz[:, 2].argsort()[-12:]]
    rows = [tip]
    for z in (0.86, 0.68):
        for lateral in (-0.55, 0, 0.55):
            center = [lateral * abs(xyz[:, 0]).max(), xyz[:, 1].mean(), np.quantile(xyz[:, 2], z)]
            cost = np.linalg.norm((xyz - center) * [1, 0.4, 1], axis=1)
            rows.append(ids[cost.argsort()[:12]])
    return np.stack(rows)


def eye_pairs(x, ids):
    # Use anterior and posterior patches of the actual globes, independent of translation.
    ordered = ids[x[ids, 2].argsort()]
    return np.stack([ordered[-16:], ordered[:16]])


def directions(pairs):
    return normalize(pairs[..., 0, :, :].mean(-2) - pairs[..., 1, :, :].mean(-2), dim=-1)


def angle(a, b):
    return torch.rad2deg(torch.atan2(torch.linalg.cross(a, b).norm(dim=-1), (a * b).sum(-1)))


def smooth(x):
    prev = torch.cat([x[:1], x[:-1]])
    after = torch.cat([x[1:], x[-1:]])
    return 0.16 * prev + 0.68 * x + 0.16 * after


def tongue_weight(rig):
    ids = torch.tensor(
        [i for i, name in enumerate(rig.names) if "Tongue" in name], device=rig.vertices.device
    )
    return rig.vertices.new_zeros(len(rig.vertices)).index_add(
        0, rig.ids, rig.weights * torch.isin(rig.bones, ids)
    )


class Geometry:
    def __init__(self, g, bind, rig, observations, settings=DEFAULTS):
        if not np.array_equal(glr_idx, g["landmark_ids"]) or not np.array_equal(
            bind["identity"], g["identity"]
        ):
            raise ValueError("Neutral identity or GLR index mismatch")
        self.rig = rig
        self.settings = settings
        self.contours = LipContours(observations)
        self.tongue = tongue_weight(rig)
        R = gpu(bind["R"])
        x = gpu(g["neutral"]) @ R * 1000 + gpu(bind["t"]) * 10
        v = gpu(g["vertices"]) @ R * 1000 + gpu(bind["t"]) * 10
        a = npy(x)
        b = npy(rig.vertices) * 10
        selected = group["skin_exterior"][glr_idx] & group["hockey_mask"][glr_idx]
        ids = glr_idx[selected]
        self.skin = Skin(rig, bind["indices"][selected], bind["bary"][selected])
        self.target = v[:, ids] - x[ids]
        self.landmark_ids = np.flatnonzero(selected)
        self.marker_ids = ids
        # Map mm in the MetaHuman bind frame to the *fixed* source cameras.
        self.extrinsic = R.T @ gpu(g["R"]).transpose(1, 2)
        self.translation = gpu(g["t"]) * 1000 - gpu(bind["t"]) * 10 @ self.extrinsic
        self.center = gpu(g["size"]) * 0.5
        self.focal = gpu(g["focal"]) if np.ndim(g["focal"]) else float(g["focal"])
        self.observed = gpu(observations["landmarks"][:, selected])
        conf = gpu(observations["weights"][:, selected])
        valid = (
            torch.isfinite(self.observed).all(-1)
            & (self.observed >= 0).all(-1)
            & (self.observed < 2 * self.center).all(-1)
        )
        conf = torch.where(valid & torch.isfinite(conf), conf, 0.0)
        self.observed = self.observed.nan_to_num()
        self.valid = conf > 0
        self.conf = (conf / conf.mean(1, keepdim=True).clamp_min(1e-8)).clamp(0, 4).sqrt()
        self.neutral_offset = self.project(self.skin.base * 10) - self.project(x[ids])
        self.scale = (
            (x[ids] @ self.extrinsic + self.translation[:, None])[:, :, 2] / float(np.mean(g["focal"]))
        ).clamp(0.2, 2.0)
        torch.testing.assert_close(
            self.project(v[:, ids]), gpu(g["projection"][:, selected]), rtol=0, atol=0.003
        )
        self.eyes = (group["left_orbital_region"] | group["right_orbital_region"])[ids]
        self.lips = (group["upper_lip"] | group["lower_lip"])[ids]
        self.lower = gpu((a[ids, 1] < a[ids, 1].min() + 92) & (a[ids, 2] > 70))
        self.weight = gpu(
            1.0 + settings.eye_marker_boost * self.eyes + settings.lip_marker_boost * self.lips
        )
        self.details = {}
        vertices = []

        def marker(key, ix):
            ix = np.asarray(ix)
            self.details[key] = np.arange(len(vertices), len(vertices) + ix.size).reshape(ix.shape)
            vertices.extend(ix.ravel().tolist())

        ge = np.stack(
            [eye_pairs(g["neutral"], np.flatnonzero(group[k])) for k in ("left_eye", "right_eye")]
        )
        me = np.stack([eye_pairs(b, np.arange(i, i + 770)) for i in (28295, 29065)])
        marker("globes", me)
        self.gaze = normalize(
            directions(v[:, ge]) - directions(x[ge]) + directions(gpu(b[me])), dim=-1
        )
        gt = front_samples(a, np.flatnonzero(group["tongue"]))
        mt = front_samples(b, np.flatnonzero(npy(self.tongue) > 0.5))
        marker("tongue", mt)
        self.tongue_pos = v[:, gt].mean(2)
        self.tongue_motion = self.tongue_pos - x[gt].mean(1)
        self.exposure = (
            (self.tongue_motion[:, 0, 2] - settings.tongue_exposure_start_mm)
            / settings.tongue_exposure_span_mm
        ).clamp(0, 1)
        # Absolute alignment at contact/exposure, displacement in the mouth cavity.
        self.tongue_goal = self.tongue_pos + (gpu(b[mt]).mean(1) - x[gt].mean(1)) * (
            1 - self.exposure[:, None, None]
        )
        self.tongue_weights = gpu([1.0, 0.12, 0.16, 0.12, 0.05, 0.08, 0.05])
        marker("outer", [12074, 6135, 12104, 12071])
        d = json.loads((ep.ROOT / "face_landmarks.json").read_text())["inner_lips"]
        for key in ("upper", "lower"):
            row = np.array(d[key + "lip_zipper"])
            marker(key, row[b[row, 0].argsort()][5:46:2])
        ch = np.flatnonzero(
            (np.arange(len(b)) < 24049)
            & (abs(b[:, 0]) > 35)
            & (abs(b[:, 0]) < 55)
            & (b[:, 2] > 87)
            & (b[:, 1] > 1538)
            & (b[:, 1] < 1555)
        )
        marker("cheeks", ch[::3])
        unique, inv = np.unique(vertices, return_inverse=True)
        self.extra_indices = unique
        self.extra = Skin(rig, unique[:, None], np.ones((len(unique), 1)))
        self.details = {k: torch.tensor(inv[idx], device=x.device) for k, idx in self.details.items()}
        self.cheek_sign = gpu(np.sign(b[ch[::3], 0]))
        self.neutral = self.extra.base * 10.0
        self.base_width = b[6135, 0] - b[12074, 0]
        self.base_depth = np.mean(b[[12104, 12071], 2])
        # Use the GNM v4 anatomical contour and innermost lip rim. Sparse points
        # 62 and 66 sit on the vermilion, several mm apart even in a closed mouth.
        p = sparse[:, ::2].astype(int)
        w = gpu(sparse[:, 1::2, None])
        lm = (v[:, p] * w).sum(2)
        base = (x[p] * w).sum(1)
        gap = torch.stack(
            [
                0.5 * (lm[:, j + 1, 1] + lm[:, j + 2, 1] - lm[:, j + 4, 1] - lm[:, j + 5, 1])
                for j in (42, 36)
            ],
            1,
        )
        self.wink = ((2.8 - gap) / 0.8).clamp(0, 1) * ((gap.flip(1) - gap - 0.8) / 1.1).clamp(0, 1)
        aperture = (v[:, 12275, 1] - v[:, 12281, 1]).clamp_min(0)
        ratio = (lm[:, 54, 0] - lm[:, 48, 0]) / (base[54, 0] - base[48, 0])
        self.aperture = aperture
        self.width = self.base_width * ratio
        self.lip_depth = lm[:, [51, 57], 2].mean(1) - base[[51, 57], 2].mean()
        self.purse = smooth(
            ((1 - ratio - settings.purse_narrowing_start) / settings.purse_narrowing_span).clamp(0, 1)
            * ((settings.purse_max_gap_mm - aperture) / settings.purse_gap_span_mm).clamp(0, 1)
        )

        # Recover the lateral cheek expansion relative to mouth-corner contraction.
        # The absolute depth is ambiguous in a frontal, monocular fit.
        def lateral(lo, hi):
            j = np.flatnonzero(
                group["skin_exterior"]
                & (a[:, 1] > 1526)
                & (a[:, 1] < 1558)
                & (a[:, 2] > 67)
                & (abs(a[:, 0]) > lo)
                & (abs(a[:, 0]) < hi)
            )
            return ((v[:, j, 0] - x[j, 0]) * x[j, 0].sign()).mean(1)

        release = lateral(55, 66) - settings.puff_inner_scale * lateral(30, 40)
        self.puff = smooth(
            self.purse
            * ((release - settings.puff_release_start_mm) / settings.puff_release_span_mm).clamp(0, 1)
            * ((settings.puff_max_gap_mm - aperture) / settings.puff_gap_span_mm).clamp(0, 1)
        )
        self.cols = {k: rig.controls.index(k) for k in rig.controls}
        self.blink = [self.cols["eyeBlink" + s] for s in "LR"]
        self.symmetry = torch.tensor(
            [
                [self.cols[k], self.cols[k[:-1] + "R"]]
                for k in rig.controls
                if k.endswith("L")
                and k[:-1] + "R" in self.cols
                and k.startswith(("mouthLips", "mouthFunnel", "mouthCornerNarrow", "mouthCheekBlow"))
            ],
            device=x.device,
        )
        self.antagonists = torch.tensor(
            [
                [self.cols[k + a], self.cols[k + b]]
                for k, a, b in [
                    ("jaw", "Right", "Left"),
                    ("jaw", "Fwd", "Back"),
                    ("mouth", "Left", "Right"),
                    ("tongue", "Out", "In"),
                    ("tongue", "Left", "Right"),
                    ("tongue", "Up", "Down"),
                ]
                + [
                    ("eyeLook", i + s, j + s)
                    for s in "LR"
                    for i, j in [("Left", "Right"), ("Up", "Down")]
                ]
            ],
            device=x.device,
        )

    def project(self, mm):
        camera = mm @ self.extrinsic + self.translation[:, None]
        return self.focal * camera[:, :, :2] / camera[:, :, 2:].clamp_min(5.0) + self.center

    def validate(self):
        # Sparse attachment, including the one-vertex anatomy targets, must agree
        # with full skinning at a non-neutral pose.
        test = torch.linspace(0, 0.35, len(self.rig.controls), device=self.target.device)[None]
        mat = pose(self.rig, test)
        full = Skin(self.rig)(mat)
        torch.testing.assert_close(self.extra(mat), full[:, self.extra_indices], rtol=0, atol=3.0e-5)
        print("sparse FK/skin and camera reprojection checked", flush=True)

    def measures(self, mat):
        delta = (self.skin(mat) - self.skin.base) * 10
        verts = self.extra(mat) * 10

        def part(key):
            return verts[:, self.details[key]]

        eye = directions(part("globes"))
        tongue = part("tongue").mean(2)
        outer = part("outer")
        lip = part("upper") - part("lower")
        cheek = part("cheeks") - self.neutral[self.details["cheeks"]]
        uv = self.project(self.skin.base * 10 + delta)
        seam = torch.stack([part("upper"), part("lower")], 1)
        return dict(
            error=delta - self.target,
            uv=uv,
            eye=eye,
            tongue=tongue,
            seam=seam,
            outer=outer,
            lip_uv=self.project(seam.flatten(1, 2)).view(len(seam), 2, -1, 2),
            width=outer[:, 1, 0] - outer[:, 0, 0],
            depth=outer[:, 2:, 2].mean(1) - float(self.base_depth),
            gap=lip[:, :, 1],
            cheek=(cheek[:, :, 0] * self.cheek_sign * 0.6 + cheek[:, :, 2] * 0.8).mean(1),
        )

    def loss(self, raw, result, expressive, image_weight):
        cfg = self.settings

        def ctrl(key):
            return raw[:, self.cols[key]]

        def both(key):
            return 0.5 * (ctrl(key + "L") + ctrl(key + "R"))

        # Per-frame optimization uses the actual posed positions after PSD, FK and LBS.
        residual = result["error"].square().sum(2)
        weight = self.weight
        if expressive:
            weight = weight * (1 - cfg.lower_face_relaxation * self.purse[:, None] * self.lower)
        surface = (weight * 2 * ((1 + residual).sqrt() - 1)).mean()
        gaze = cfg.gaze_weight * (result["eye"] - self.gaze).square().sum(2).mean()
        dt = (result["tongue"] - self.tongue_goal).square().sum(-1)
        tongue = (self.tongue_weights * 2 * ((1 + dt).sqrt() - 1)).sum(1).mean() * cfg.tongue_weight
        closure = (
            cfg.wink_weight
            * torch.relu(cfg.wink_target * self.wink - raw[:, self.blink]).square().sum(1).mean()
        )
        anti = raw[:, self.antagonists].prod(2).mean()
        accel = (raw[2:] + raw[:-2] - 2 * raw[1:-1]).square().mean()
        reg = (
            cfg.raw_weight * raw.square().mean()
            + cfg.acceleration_weight * accel
            + cfg.antagonist_weight * anti
        )
        loss = surface + gaze + tongue + closure + reg
        if image_weight:
            # GLR detections, not reprojected GNM vertices. Subtract part of the
            # neutral attachment offset to avoid baking an identity mismatch into expression.
            pix = result["uv"] - self.observed - cfg.neutral_offset_fraction * self.neutral_offset
            e2 = (pix * self.scale[..., None]).square().sum(-1)
            vis = self.conf * self.weight
            loss = loss + image_weight * (
                vis * 4.5 * ((1 + e2 / 2.25).sqrt() - 1)
            ).sum() / vis.sum().clamp_min(1.0)
            normal = self.contours.normal_cost(result["lip_uv"])
            loss = (
                loss
                + image_weight
                * (normal * (cfg.contour_weight + cfg.contour_purse_boost * self.purse)).mean()
            )
        if not expressive:
            return loss
        # Geometric correction for a flat monocular lip reconstruction. A centered
        # opening with lateral lip contact distinguishes a pursed air outlet from
        # a wide-open jaw. No frame numbers, reference curves or video labels.
        p = self.purse
        puff = self.puff
        gap = result["gap"]
        center = gap[:, 9:12].mean(1)
        opening = (self.aperture - 0.6 * puff).clamp_min(0.4)
        axis = torch.linspace(-1, 1, gap.shape[1], device=raw.device)
        rim = opening[:, None] * (1 - (axis[None, :] / 0.60).square()).clamp_min(0)
        rim_loss = (gap - rim).square().mean(1)
        depth = cfg.lip_forward_mm + cfg.puff_lip_extra_mm * puff
        # Estimate lip contact on either side of the opening from the two observed
        # rims. With 2D disabled, fall back to a symmetric opening predicted in 3D.
        if image_weight:
            closed = self.contours.closed
        else:
            closed = 1 - rim.clamp(0, 1)
        lip_seal = (closed * (gap - 0.1).square()).mean(1)
        outer = result["outer"]
        overhang = outer[:, 2, 2] - outer[:, 3, 2]
        seam = result["seam"]
        aperture_plane = (seam[:, 0, 7:14, 2] - seam[:, 1, 7:14, 2]).mean(1)
        rounding = (both("mouthCornerNarrow") - cfg.corner_narrow).square()
        conflicts = both("mouthCheekSuck").square() + ctrl("jawOpenExtreme").square()
        thickness = 0.5 * (both("mouthLipsThickU") + both("mouthLipsThickD"))
        # Encourage forward lower-lip support and a rounded, centered opening.
        anatomy = (
            0.17 * lip_seal
            + 0.14 * (overhang - 2.0).square()
            + 0.07 * aperture_plane.square()
            + 2.0 * rounding
            + 3.0 * conflicts
            + 0.9 * torch.relu(thickness - 0.62).square()
            + 1.2 * (ctrl("jawLeft").square() + ctrl("jawRight").square())
            + 1.2 * both("mouthLowerLipRollIn").square()
            + 1.2 * both("mouthCornerDown").square()
        )
        side = raw[:, self.symmetry]
        correction = (
            0.08 * (result["width"] - self.width).square()
            + 0.16 * (result["depth"] - depth).square()
            + 0.11 * rim_loss
            + 0.10 * (center - opening).square()
            + 0.10 * (result["cheek"] - cfg.cheek_target_mm * puff).square()
            + 5.2 * (both("mouthCheekBlow") - cfg.mouth_cheek_blow * puff).square()
            + 2.1
            * (both("mouthLipsBlow") - (cfg.mouth_lips_blow + cfg.puff_blow_extra * puff)).square()
            + 1.8
            * (
                0.5 * (both("mouthLipsPurseU") + both("mouthLipsPurseD")) - cfg.mouth_lips_purse
            ).square()
            + 2.0 * (side[:, :, 0] - side[:, :, 1]).square().mean(1)
            + 1.2 * torch.relu(ctrl("jawOpen") - 0.42).square()
        )
        return (
            loss
            + (p * (correction + anatomy)).mean()
            + 0.025 * torch.relu(-gap - 0.35).square().mean()
        )

    def metrics(self, res):
        def avg(v):
            return float(v.mean())

        e = res["error"].norm(dim=2)
        t = res["tongue"][:, 0]
        neutral = self.neutral[self.details["tongue"][0]].mean(0)
        exposed = self.exposure > 0.45
        purse = self.purse > 0.6
        puff = self.puff > 0.5
        result = dict(
            all=avg(e),
            eyes=avg(e[:, self.eyes]),
            lips=avg(e[:, self.lips]),
            gaze_deg=avg(angle(res["eye"], self.gaze)),
            tongue_tip_delta_mm=avg((t - neutral - self.tongue_motion[:, 0]).norm(dim=1)),
            center_opening_mae_mm=avg((res["gap"][:, 9:12].mean(1) - self.aperture).abs()),
        )
        px = (res["uv"] - self.observed).norm(dim=2)
        for k, reg in [("all", slice(None)), ("eyes", self.eyes), ("lips", self.lips)]:
            result[k + "_px"] = avg(px[:, reg][self.valid[:, reg]])
        result["inner_curve_cost"] = avg(self.contours.normal_cost(res["lip_uv"]))
        if purse.any():
            result["purse_overhang_mm"] = avg((res["outer"][:, 2, 2] - res["outer"][:, 3, 2])[purse])
        if exposed.any():
            result["exposed_tip_mm"] = avg((t - self.tongue_pos[:, 0]).norm(dim=1)[exposed])
        if purse.any():
            result.update(
                purse_width_mm=avg(res["width"][purse]),
                purse_depth_mm=avg(res["depth"][purse]),
                purse_aperture_mm=avg(res["gap"][purse, 9:12]),
                purse_marker_mm=avg(e[purse]),
            )
        if puff.any():
            result["puff_cheek_mm"] = avg(res["cheek"][puff])
        return result
