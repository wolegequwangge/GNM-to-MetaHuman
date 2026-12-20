# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""One fixed DNA per clip, fitted to its shared neutral GNM identity."""

import json
from pathlib import Path
import numpy as np
import torch
from export_dna import export
from gnm_bridge import (
    Identity,
    HEAD,
    compact,
    basis,
    align,
    closest,
    landmarks68,
    gids,
    mids,
    roi,
    bind_glr,
)
from solve_motion import gpu, npy


def identity(out):
    data = np.load(out / "gnm.npz")
    target = data["neutral"] * 100.0
    m = Identity()
    parts = {k: min(26, n) for k, n in m.modes.items() if not k.startswith("skull") and k != "neck"}
    base = gpu(compact(m, m(extras=True)))[:HEAD]
    mat = gpu(basis(m, parts)[:HEAD])
    f = m.triangles[:48004].numpy()
    n = mat.shape[-1]
    latent = torch.zeros(n, device="cuda", requires_grad=True)

    def co():
        return 3 * latent.tanh()

    def vertices():
        return npy(base + (mat.view(-1, n) @ co()).view(-1, 3))

    opt = torch.optim.Adam([latent], lr=0.045)
    start = None
    for i in range(10):
        prev = vertices()
        rot, t = align(target, prev, f, steps=3)
        ref = target @ rot + t
        d, _, tri, w, norm = closest(ref[roi], prev, f)
        if start is None:
            start = d.mean() * 10
        idx = torch.as_tensor(tri, device="cuda", dtype=torch.long)
        bw = gpu(w)[:, :, None]
        a = (base[idx] * bw).sum(1) - gpu(ref[roi])
        jac = (mat[idx] * bw[..., None]).sum(1).reshape(-1, n)
        normal = gpu(norm)
        anchors = gpu(landmarks68(ref)[gids])
        if i in (4, 7, 9):
            opt.param_groups[0]["lr"] *= 0.42
        for _ in range(13):
            opt.zero_grad(set_to_none=True)
            c = co()
            diff = 10 * (a + (jac @ c).view(-1, 3))
            plane = (diff * normal).sum(1)
            match = 2 * ((1 + plane.square() + 0.15 * diff.square().sum(1)).sqrt() - 1).mean()
            anchor = ((base[mids] + mat[mids] @ c - anchors) * 10).square().mean()
            loss = match + 0.045 * anchor + 0.002 * c.square().sum()
            loss.backward()
            opt.step()
    neutral = vertices()
    rot, t = align(target, neutral, f, steps=3)
    error = closest(target[roi] @ rot + t, neutral, f)[0] * 10
    vec = npy(co())
    values = {
        f"{key}:{j}": float(x)
        for key, block in zip(parts, np.split(vec, np.cumsum(list(parts.values()))[:-1]))
        for j, x in enumerate(block)
    }
    path = out / "identity.json"
    path.write_text(json.dumps(values, indent=2, allow_nan=False))
    print("Neutral GNM to MetaHuman (mm)", start, error.mean(), flush=True)
    face = m.identity_json(path)
    dna = export(m, face, False, out=out)
    assert np.allclose(m.face_bind(face)[1][:HEAD].numpy(), neutral, atol=2e-4)
    idx, w = bind_glr(m)
    faces = np.concatenate([f, (m.extra_faces - len(m.base) + HEAD).numpy()])
    np.savez(
        out / "bind.npz",
        R=rot,
        t=t,
        indices=idx,
        bary=w,
        faces=faces,
        before_mm=start,
        distances_mm=error,
        source=data["source"],
        identity=data["identity"],
    )
    return dna
