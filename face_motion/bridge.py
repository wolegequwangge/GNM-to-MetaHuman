# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit actions only. Executables are never selected by an input .blend file."""

from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import bpy
from bpy.props import StringProperty, IntProperty, BoolProperty, PointerProperty

_job = None
_status = ""
_log = None
BACKEND = Path(__file__).resolve().parent / "backend"
if not BACKEND.is_dir():
    BACKEND = BACKEND.parent.parent / "backend"
DEFAULT = Path.home() / ".local" / "share" / "face-motion" / "v1"


class FaceMotionPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    runtime: StringProperty(
        name="Runtime",
        subtype="DIR_PATH",
        default=str(DEFAULT),
        description="Trusted private directory for environments, weights and caches",
    )

    def draw(self, context):
        self.layout.prop(self, "runtime")


class LocalOptions(bpy.types.PropertyGroup):
    video: StringProperty(name="Video", subtype="FILE_PATH")
    output: StringProperty(name="Output parent", subtype="DIR_PATH")
    frames: IntProperty(name="Frame limit", default=100, min=5, max=100)
    edited: StringProperty(name="Edited CSV", subtype="FILE_PATH")


def runtime(context):
    pref = context.preferences.addons[__package__].preferences
    path = Path(pref.runtime).expanduser()
    if not path.is_absolute() or pref.runtime.startswith("//"):
        raise ValueError("Choose an absolute runtime directory in Preferences")
    return path.resolve()


def log_tail():
    if not _log or not _log.exists():
        return ""
    with _log.open("rb") as stream:
        stream.seek(max(0, _log.stat().st_size - 4096))
        lines = stream.read().decode("utf8", "replace").strip().splitlines()
    return lines[-1][:90] if lines else ""


def redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def watch():
    global _job, _status
    if _job is None:
        return None
    proc, out, scene = _job
    if proc.poll() is None:
        redraw()
        return 1.5
    _job = None
    if proc.returncode:
        _status = "Failed. See job log."
    elif out is None:
        _status = "Setup verified. Ready to solve."
    elif (out / "summary.json").is_file():
        _status = "Ready. Click Import Performance."
        if scene in bpy.data.scenes:
            bpy.data.scenes[scene].face_motion.folder = str(out)
    else:
        _status = "No result. See job log."
    redraw()
    return None


def start(context, root, args, job, output):
    global _job, _status, _log
    if not shutil.which("uclampset"):
        raise ValueError("Missing uclampset (util-linux)")
    env = os.environ.copy()
    for k in ("PYTHONHOME", "PYTHONPATH", "LD_PRELOAD", "EPIC_MH_ASSETS", "VIRTUAL_ENV"):
        env.pop(k, None)
    env.update(
        PYTHONNOUSERSITE="1",
        JAX_COMPILATION_CACHE_DIR=str(root / "jax-cache"),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        PYTHONUNBUFFERED="1",
    )
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", UV_NO_PROGRESS="1")
    cmd = ["/usr/bin/python3", str(BACKEND / "cool_run.py"), "--resume", "64", *map(str, args)]
    _log = job / "job.log"
    with _log.open("xb") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            shell=False,
        )
    _job = proc, output, context.scene.name
    _status = "Installing or checking runtime" if output is None else "Solving performance"
    bpy.app.timers.register(watch, first_interval=1.0, persistent=True)


class FM_OT_setup(bpy.types.Operator):
    bl_idname = "face_motion.setup"
    bl_label = "Install / Verify"
    bl_description = "Prepare private Python environments and download verified model files. Requires authorized Git access to Unreal Engine"

    @classmethod
    def poll(cls, context):
        return _job is None

    def execute(self, context):
        try:
            root = runtime(context)
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            args = ["/usr/bin/python3", "-u", BACKEND / "install.py"]
            if not bpy.app.online_access or (root / ".solver").is_symlink():
                args.append("--verify")
                if not (root / ".genv/bin/python").exists():
                    raise ValueError("Enable Allow Online Access for the initial installation")
            job = Path(tempfile.mkdtemp(prefix="setup-", dir=root))
            start(context, root, args, job, None)
            return {"FINISHED"}
        except (ValueError, OSError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class FM_OT_solve(bpy.types.Operator):
    bl_idname = "face_motion.solve"
    bl_label = "Run Local Backend"
    rebake: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return _job is None

    def execute(self, context):
        opt = context.scene.fm_local
        try:
            root = runtime(context)
            if not (root / "ready.json").is_file():
                raise ValueError("Run Install / Verify first")
            if not opt.output:
                raise ValueError("Choose an output directory")
            parent = Path(bpy.path.abspath(opt.output))
            args = [root / ".solver/bin/python", "-u", BACKEND / "solve.py"]
            if self.rebake:
                result = Path(bpy.path.abspath(context.scene.face_motion.folder))
                edited = Path(bpy.path.abspath(opt.edited))
                if not edited.is_file() or not (result / "A_face.dna").is_file():
                    raise ValueError("Choose the source result and edited CSV")
                args.extend(["--result", result.resolve(), "--edited", edited.resolve()])
            else:
                src = Path(bpy.path.abspath(opt.video))
                if not src.is_file() or src.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
                    raise ValueError("Choose a local MP4, AVI, MOV or MKV")
                args.extend(["--video", src.resolve(), "--limit", opt.frames])
            job = Path(tempfile.mkdtemp(prefix="face-", dir=parent.resolve()))
            out = job / "result"
            start(context, root, [*args, "--out", out], job, out)
            return {"FINISHED"}
        except (ValueError, OSError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class FM_OT_log(bpy.types.Operator):
    bl_idname = "face_motion.log"
    bl_label = "Open Job Log"

    def execute(self, context):
        if _log and _log.is_file():
            bpy.ops.wm.path_open(filepath=str(_log))
        return {"FINISHED"}


def draw(ui, context):
    opt = context.scene.fm_local
    setup = ui.box()
    setup.label(text="Linux • NVIDIA CUDA")
    setup.operator("face_motion.setup", icon="IMPORT")
    if _status:
        setup.label(text=_status)
    if _log:
        if _job:
            setup.label(text=log_tail())
        setup.operator("face_motion.log", icon="TEXT")
    box = ui.box()
    box.prop(opt, "output")
    box.prop(opt, "video")
    box.prop(opt, "frames")
    box.operator("face_motion.solve", text="Solve Video", icon="TRACKING").rebake = False
    box.prop(opt, "edited")
    box.operator("face_motion.solve", text="Rebake Edited CSV").rebake = True


classes = (FaceMotionPreferences, LocalOptions, FM_OT_setup, FM_OT_solve, FM_OT_log)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.fm_local = PointerProperty(type=LocalOptions)


def unregister():
    if bpy.app.timers.is_registered(watch):
        bpy.app.timers.unregister(watch)
    del bpy.types.Scene.fm_local
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
