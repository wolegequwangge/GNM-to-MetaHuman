# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Low-duty GLR video tracking and sparse GMR warm start. Run with cool_run.py."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(".gnm").resolve()))
import os, argparse, time, gc
import numpy as np, cv2

cv2.setNumThreads(1)
from gnm.prediction.predictors import landmarks, gmr
from gnm.prediction.predictors.backends.tflite import TFLiteOptions
from gnm.prediction.predictors.core.camera import PinholeIntrinsics
from gnm.prediction.predictors.detectors import iterative_detector

p = argparse.ArgumentParser()
p.add_argument("--input", type=Path, required=True)
p.add_argument("--out", type=Path, default=Path("motion_fit"))
p.add_argument("--limit", type=int, default=100)
args = p.parse_args()
out = args.out
out.mkdir(exist_ok=True, parents=True)
src = str(args.input)
cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
if not cap.isOpened():
    raise RuntimeError(src)
fps = cap.get(cv2.CAP_PROP_FPS)
frames = []
for i in range(args.limit):
    ok, im = cap.read()
    if not ok:
        break
    frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
cap.release()
if len(frames) < 5 or not 1 <= fps <= 240:
    raise ValueError("Expected 5 or more video frames at 1–240 fps")
h, w = frames[0].shape[:2]
t = time.time()


def log(*args):
    print(round(time.time() - t, 1), *args, flush=True)


log("loaded", src, len(frames), w, h, fps)


def track():
    net = landmarks.LandmarkModel.from_custom_dir(
        ".weights/glr_small", backend_options=TFLiteOptions(num_threads=1)
    )
    roi = None
    for i, img in enumerate(frames):
        path = out / f"glr_{i:04d}.npz"
        if path.exists():
            old = np.load(path)
            if str(old["src"]) != src:
                raise ValueError("Use a different output directory for new videos")
            xy = old["xy"]
        else:
            if roi is None:
                boxes = iterative_detector.IterativeDetector(model=net).predict_from_image(img)
                if not len(boxes):
                    raise ValueError("No face detected in the first frame")
                roi = net.roi_from_box(max(boxes, key=lambda b: b.confidence))
            pred = net.predict_from_image(img, roi=roi, refinement_steps=0)
            xy = pred.image_coordinates[0].copy()
            sigma = pred.image_sigmas[0].copy()
            assert np.isfinite(xy).all()
            tmp = path.with_suffix(".part.npz")
            np.savez(tmp, xy=xy, sigma=sigma, src=src)
            tmp.replace(path)
        roi = net.roi_from_points(xy, image_size=(w, h), clip_to_image=net.crop_to_image)
        if i % 10 == 0:
            log("GLR", i, xy.mean(0))
    net.backend.close()


track()
gc.collect()
data = [np.load(out / f"glr_{i:04d}.npz") for i in range(len(frames))]
xy = np.stack([x["xy"] for x in data])
sigma = np.stack([x["sigma"] for x in data])
weights = 0.5 / (np.maximum(1e-3, sigma) ** 2).mean(-1)
weights[~((xy >= 0) & (xy < [w, h])).all(2)] = 0
np.savez(out / "landmarks.npz", landmarks=xy, weights=weights, fps=fps, source=src, size=[w, h])
log("GLR complete")
net = gmr.GMRModel.from_custom_dir(
    ".weights/gmr",
    signature="inference_with_camera_to_image",
    backend_options=TFLiteOptions(num_threads=1),
)
for i in np.unique(np.linspace(0, len(frames) - 1, 5, dtype=int)):
    path = out / f"key_{i:04d}.npz"
    if path.exists():
        continue
    roi = net.roi_from_points(xy[i], image_size=(w, h), clip_to_image=True)
    K = np.array([[[max(w, h), 0, w / 2], [0, max(w, h), h / 2], [0, 0, 1]]], dtype="f4")
    pred = net.predict_from_rois(
        [frames[i]],
        [roi],
        batch_size=1,
        camera_to_image=PinholeIntrinsics(camera_to_image=K).crop([roi]),
    )
    tmp = path.with_suffix(".part.npz")
    np.savez(
        tmp,
        identity=pred.identity[0],
        expression=pred.expression[0],
        rotations=pred.rotations[0],
        translation=pred.translation[0],
    )
    tmp.replace(path)
    log("GMR", i)
net.backend.close()
log("finished")
