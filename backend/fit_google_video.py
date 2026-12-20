# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Run Google's unmodified video fitter on the same GLR and GMR capture as solve_motion."""

from pathlib import Path
import argparse
import json
import sys
import time

sys.path.insert(0, str(Path(".gnm").resolve()))
import cv2
import jax
import jax.numpy as jnp
import numpy as np
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import (
    collection,
    correspondences,
    first_order_fitter,
    forward,
    sample_data_loader,
)
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import intrinsics, landmark_weights, pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
from gnm.shape import gnm_jax, gnm_numpy


def run(cache, dest):
    cv2.setNumThreads(1)
    start = time.monotonic()

    def log(*args):
        print(round(time.monotonic() - start, 2), *args, flush=True)

    if jax.default_backend() != "gpu":
        raise RuntimeError("JAX CUDA required")
    log(jax.devices()[0].device_kind, first_order_fitter.__file__)
    dest.mkdir(parents=True, exist_ok=True)
    cap = np.load(cache / "landmarks.npz")
    xy = cap["landmarks"]
    n = len(xy)
    meta = json.loads(Path(".weights/glr_small/metadata.json").read_text())
    ids = np.array(meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"], np.int32)
    keys = np.unique(np.linspace(0, n - 1, 5, dtype=int))
    k = [np.load(cache / f"key_{i:04d}.npz") for i in keys]
    ident = np.stack([x["identity"].ravel() for x in k]).mean(0)
    expr = np.stack([x["expression"].ravel() for x in k])
    sample = sample_data_loader.load_sample(str(cap["source"]), max_frames=n)
    assert sample.scenario == scenario.Scenario.SINGLE_PERSON_VIDEO
    assert sample.images.shape[:3] == (n, *cap["size"][::-1])
    model = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM,
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        cache_dir=str(Path(".weights").resolve()),
    )
    builder = collection_builder.CollectionBuilder.from_scenario(
        sample.scenario, gnm_np=model, image_processor=sample.image_processor
    )
    frames, pars = builder.build()
    obs = collection.Collection.from_video(
        points=xy,
        weights=cap["weights"],
        image=frames.image,
        correspondences=correspondences.LandmarkCorrespondences.create(indices=ids),
    )
    del frames, sample, builder
    assert obs.batch_shape == (1, n, 1)
    log("observations", xy.shape, "GMR frames", keys, "image size", obs.image_size)
    for proc in (
        landmark_weights.OutOfFrameWeightsProcessor(),
        intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=1.45),
    ):
        obs, pars = proc.process(obs, pars)
    # Same mean GMR identity and focal initializer as solve_motion. The five
    # observed expressions seed their frames only. No PyTorch fitted values.
    g = pars.gnm
    log("parameter shapes", g.identity.value.shape, g.expression.value.shape)
    pars = pars.replace(
        gnm=g.replace(
            identity=g.identity.replace(value=jnp.asarray(ident).reshape(g.identity.value.shape)),
            expression=g.expression.replace(value=g.expression.value.at[0, keys, 0].set(expr)),
        )
    )
    obs, pars = pnp_initializer.GNMPnPInitializer(gnm_np=model).process(obs, pars)
    gnm = gnm_jax.GNM.from_gnm(model)

    def fwd(parameters, collection):
        return forward.landmark_fitting_forward(parameters, collection, gnm_jnp=gnm)

    stages = presets.video_preset()
    fitter = first_order_fitter.FirstOrderFitter(
        stages=stages, forward_fn=fwd, losses=face_losses.build_face_loss(gnm_np=model), verbose=True
    )
    log("Google video_preset", [(s.name, s.num_steps) for s in stages])
    result = fitter.fit(collection=obs, parameters=pars)
    pars = result.parameters
    log("completed steps", result.num_steps_executed)

    # Save fitted parameters before the full-mesh pass.
    def cpu(a):
        return np.asarray(a).squeeze()

    data = dict(
        identity=cpu(pars.gnm.identity.value),
        expression=cpu(pars.gnm.expression.value),
        rotations=cpu(pars.gnm.rotations.value),
        translation=cpu(pars.gnm.translation.value),
        focal=cpu(pars.camera.focal_length.value),
        keys=keys,
        source=cap["source"],
        size=cap["size"],
        fps=cap["fps"],
        landmark_ids=ids,
        steps=result.num_steps_executed,
    )
    np.savez(dest / "parameters.npz", **data)
    out = fwd(pars, obs)
    neutral = gnm.vertex_positions_bind_pose(
        pars.gnm.identity.value, pars.gnm.expression.value[:, :1] * 0
    )
    data.update(
        neutral=cpu(neutral),
        expressive=cpu(out.just_expression_vertices),
        world=cpu(out.vertices),
        projection=cpu(out.landmarks_2d),
        joints=cpu(out.joint_transforms),
    )
    assert data["expressive"].shape == (n, len(data["neutral"]), 3)
    assert all(np.isfinite(data[x]).all() for x in ("expressive", "world", "projection", "neutral"))
    log("output", {k: np.shape(v) for k, v in data.items()})
    np.savez(dest / "google.npz", **data)
    log("saved", dest / "google.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("motion_fit"))
    p.add_argument("--out", type=Path, default=Path("motion_fit/google_video"))
    args = p.parse_args()
    run(args.cache, args.out)
