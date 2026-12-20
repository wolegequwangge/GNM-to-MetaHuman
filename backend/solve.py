# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Local backend for Face Motion. Run via the guarded launcher on this workstation."""

import argparse, csv, json, hashlib, subprocess, sys
from pathlib import Path


def capture(src, cache, limit):
    python = ".genv/bin/python"
    here = Path(__file__).resolve().parent
    for cmd in [
        [
            python,
            "-u",
            "capture_motion.py",
            "--input",
            str(src),
            "--out",
            str(cache),
            "--limit",
            str(limit),
        ],
        [
            python,
            "-u",
            "fit_google_video.py",
            "--cache",
            str(cache),
            "--out",
            str(cache / "google_video"),
        ],
    ]:
        print("Running", cmd[2], flush=True)
        cmd[2] = str(here / cmd[2])
        subprocess.run(cmd, check=True)


def finish(src, cache, out):
    import numpy as np
    import torch
    import retarget as mh

    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for retargeting")
    print("Retargeting on", torch.cuda.get_device_name(), flush=True)
    data, obs, fit = mh.track(out, local_cache=cache, source=src)
    fps = float(data["fps"])
    n = len(data["R"])
    if not (1 <= fps <= 240 and 5 <= n <= 100):
        raise ValueError("Expected 5–100 frames and 1–240 fps")
    dna = mh.identity(out)
    rig = mh.FaceRig(mh.ep.read(dna)).cuda()
    with np.load(out / "bind.npz") as f:
        bind = dict(f)
    geo = mh.Geometry(data, bind, rig, obs, settings=mh.SHOWCASE)
    geo.validate()
    raw = mh.optimize(
        geo,
        rig.vertices.new_zeros((n, len(rig.controls))),
        mh.SHOWCASE.direct_steps,
        False,
        mh.SHOWCASE.image_weight,
    )
    mh.csv_curves(out / "direct.csv", mh.npy(raw), rig.controls, fps)
    with torch.no_grad():
        skin = mh.Skin(rig)
        v = mh.npy(torch.cat([skin(mh.pose(rig, x)) for x in raw.split(5)]))
        if not np.isfinite(v).all():
            raise ValueError("Non-finite animation")
        np.save(out / "direct.npy", v)
    with (out / "head_pose.csv").open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(
            [
                "frame",
                "time_s",
                *[f"R{i}{j}" for i in range(3) for j in range(3)],
                "tx_m",
                "ty_m",
                "tz_m",
            ]
        )
        for i, (rotation, t) in enumerate(zip(data["R"], data["t"])):
            w.writerow([i, i / fps, *rotation.ravel(), *t])
    report = dict(
        frames=n,
        fps=fps,
        source=src.name,
        raw_columns=len(rig.controls),
        jax_steps=int(fit["steps"]),
        dna_sha256=hashlib.sha256(dna.read_bytes()).hexdigest(),
    )
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print("Ready", out, flush=True)


def rebake(result, edited, out):
    import shutil
    import numpy as np
    import torch
    import epic_dna as ep
    from motion_rig import Skin, pose
    from face_rig import FaceRig

    torch.set_num_threads(1)
    spec = json.loads((result / "summary.json").read_text())
    dna = result / "A_face.dna"
    if hashlib.sha256(dna.read_bytes()).hexdigest() != spec["dna_sha256"]:
        raise ValueError("Unexpected DNA")
    rig = FaceRig(ep.read(dna)).cuda()
    with edited.open() as stream:
        rd = csv.reader(stream)
        if next(rd) != ["frame", "time_s", *["CTRL_expressions." + k for k in rig.controls]]:
            raise ValueError("Raw control names do not match the DNA")
        data = np.asarray(list(rd), dtype="f4")
    n = spec["frames"]
    if data.shape != (n, 253) or not np.isfinite(data).all():
        raise ValueError("Invalid edit")
    np.testing.assert_array_equal(data[:, 0], np.arange(n))
    np.testing.assert_allclose(data[:, 1], np.arange(n) / spec["fps"], atol=1e-5)
    raw = torch.tensor(data[:, 2:], device="cuda")
    if raw.min() < 0 or raw.max() > 1:
        raise ValueError("Out of range")
    with torch.no_grad():
        skin = Skin(rig)
        vertices = torch.cat([skin(pose(rig, x)) for x in raw.split(5)])
        if not torch.isfinite(vertices).all():
            raise ValueError("Invalid bake")
        np.save(out / "direct.npy", vertices.cpu().numpy())
    for key in ["bind.npz", "A_face.dna", "head_pose.csv"]:
        shutil.copyfile(result / key, out / key)
    shutil.copyfile(edited, out / "direct.csv")
    keep = ["frames", "fps", "dna_sha256", "raw_columns"]
    (out / "summary.json").write_text(json.dumps({k: spec[k] for k in keep}, indent=2))
    print("Ready", out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path)
    ap.add_argument("--result", type=Path)
    ap.add_argument("--edited", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=100)
    a = ap.parse_args()
    if a.edited and a.result:
        a.out.mkdir(parents=True, exist_ok=False)
        rebake(a.result, a.edited, a.out)
        sys.exit(0)
    if not a.video or not a.video.is_file() or not 5 <= a.limit <= 100:
        ap.error("Provide a local video and 5–100 frame limit")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cache = out / "capture"
    from weights import install

    install(offline=True)
    capture(a.video, cache, a.limit)
    finish(a.video, cache, out)
