# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the full Blender operators from a real movie to an independently saved scene."""

import bpy, sys, os, time, csv, json, hashlib
from pathlib import Path
import numpy as np

archive, src, dest = [Path(v).resolve() for v in sys.argv[sys.argv.index("--") + 1 :]]
dest.mkdir(exist_ok=False, parents=True)
prefs = bpy.context.preferences
repo = next(r for r in prefs.extensions.repos if not r.use_remote_url)
assert Path(repo.directory).is_relative_to(Path(os.environ["BLENDER_USER_RESOURCES"]))
assert bpy.ops.extensions.package_install_files(
    filepath=str(archive), repo=repo.module, enable_on_install=True
) == {"FINISHED"}
package = "bl_ext." + repo.module + ".face_motion"
mod = sys.modules[package]
scene = bpy.context.scene
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
bridge = mod.BRIDGE


def wait():
    print("Running", bridge._log, flush=True)
    while bridge.watch() is not None:
        time.sleep(0.5)
    if bpy.app.timers.is_registered(bridge.watch):
        bpy.app.timers.unregister(bridge.watch)
    print(bridge._status, flush=True)
    if not bridge._status.startswith(("Setup verified", "Ready.")):
        raise RuntimeError(bridge._log.read_text(errors="replace")[-1500:])


assert bpy.ops.face_motion.setup() == {"FINISHED"}
wait()
assert (bridge.runtime(bpy.context) / "ready.json").exists()
opt = scene.fm_local
opt.video = str(src)
opt.output = str(dest)
opt.frames = 100
print("Blender", bpy.app.version_string, "Video", opt.video, flush=True)
assert bpy.ops.face_motion.solve() == {"FINISHED"}
wait()
root = Path(scene.face_motion.folder)
assert (root / "summary.json").is_file(), (bridge._status, bridge._log)
s = json.loads((root / "summary.json").read_text())
assert s["jax_steps"] == 6000 and s["frames"] == 100
assert (root / "capture/google_video/google.npz").is_file()
assert hashlib.sha256((root / "A_face.dna").read_bytes()).hexdigest() == s["dna_sha256"]
assert bpy.ops.face_motion.load() == {"FINISHED"}
obj = bpy.context.object
assert len(obj.data.vertices) == 29835 and len(obj.data.shape_keys.key_blocks) == 100
assert len(mod.curves(obj)) == 258
target = dest / "roundtrip.csv"
assert bpy.ops.face_motion.write_curves(filepath=str(target)) == {"FINISHED"}


def table(path):
    with path.open() as f:
        r = csv.reader(f)
        return next(r), np.array(list(r), float)


names, raw = table(root / "direct.csv")
names2, exported = table(target)
assert names == names2
np.testing.assert_allclose(raw, exported, atol=1e-6)
with np.load(root / "bind.npz") as data:
    R, t = data["R"], data["t"]
v = np.load(root / "direct.npy", mmap_mode="r")
_, poses = table(root / "head_pose.csv")
verts = np.empty((29835, 3), "f")
errors = []
for i in range(100):
    scene.frame_set(i + 1)
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    ev.data.vertices.foreach_get("co", verts.ravel())
    mat = np.asarray(ev.matrix_world)
    world = verts @ mat[:3, :3].T + mat[:3, 3]
    expected = ((v[i] - t) @ R.T * 0.01) @ poses[i, 2:11].reshape(3, 3).T + poses[i, 11:]
    expected = expected[:, [0, 2, 1]] * [1, 1, -1]
    errors.append(float(np.linalg.norm(world - expected, axis=1).max() * 1000))
assert max(errors) < 0.001, max(errors)
s.update(
    blender=bpy.app.version_string,
    raw_max=float(abs(raw - exported).max()),
    world_max_mm=max(errors),
    frames_checked=len(errors),
    input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
    result=str(root.relative_to(dest)),
)
scene.frame_set(1)
from mathutils import Quaternion

for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.overlay.show_overlays = False
            space.shading.light = "STUDIO"
            region = space.region_3d
            region.view_perspective = "ORTHO"
            region.view_rotation = Quaternion((0.70710678, 0.70710678, 0, 0))
            region.view_location = obj.matrix_world @ (
                sum(
                    (__import__("mathutils").Vector(c) for c in obj.bound_box),
                    __import__("mathutils").Vector(),
                )
                / 8
            )
            region.view_distance = 0.59
assert bpy.ops.wm.save_as_mainfile(filepath=str(dest / "Face-Motion.blend")) == {"FINISHED"}
(dest / "verification.json").write_text(json.dumps(s, indent=2))
print("PASS", s, flush=True)
