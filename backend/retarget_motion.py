# SPDX-License-Identifier: LicenseRef-MITNC-1.0
import csv
import torch
from motion_rig import pose
from solve_motion import gpu


def enabled_controls(rig):
    # Leave head/neck RBF inputs, pupil size, ears, lashes and tooth offsets alone.
    return [
        k.startswith(("jaw", "brow", "mouth", "tongue", "eye", "nose"))
        and not k.startswith(("eyelash", "eyePupil", "eyeParallel", "mouthSticky", "mouthLipsSticky"))
        for k in rig.controls
    ]


def optimize(geo, initial, steps, expressive, image_weight):
    enabled = gpu(enabled_controls(geo.rig))
    z = initial.clone().detach().requires_grad_()
    opt = torch.optim.Adam(
        [z], lr=geo.settings.correction_lr if expressive else geo.settings.direct_lr
    )
    for it in range(steps):
        opt.zero_grad(set_to_none=True)
        raw = z * enabled
        res = geo.measures(pose(geo.rig, raw))
        loss = geo.loss(raw, res, expressive, image_weight)
        loss.backward()
        opt.step()
        with torch.no_grad():
            z.clamp_(0, 1)
        if it in (steps * 6 // 10, steps * 85 // 100):
            opt.param_groups[0]["lr"] *= 0.32
        if it in (0, steps - 1):
            print("step", it, "objective", loss.item(), flush=True)
    if not torch.isfinite(z).all():
        raise ValueError("Non-finite controls")
    return z.detach() * enabled


def csv_curves(path, values, names, fps):
    with path.open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["frame", "time_s", *["CTRL_expressions." + k for k in names]])
        for i, row in enumerate(values):
            w.writerow([i, i / fps, *row])
