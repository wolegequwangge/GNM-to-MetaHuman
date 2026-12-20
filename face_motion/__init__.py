# SPDX-License-Identifier: GPL-3.0-or-later
import csv
import json
from pathlib import Path
import bpy
from bpy.props import BoolProperty, StringProperty, PointerProperty
from bpy_extras.io_utils import ExportHelper
from mathutils import Matrix
from .cache import read

from . import bridge as BRIDGE


def curves(item):
    animation = item.animation_data
    if not animation or not animation.action:
        return []
    action = animation.action
    return [
        fc
        for layer in action.layers
        for strip in layer.strips
        for bag in strip.channelbags
        if bag.slot_handle == animation.action_slot.handle
        for fc in bag.fcurves
    ]


def linear(item):
    for fc in curves(item):
        for point in fc.keyframe_points:
            point.interpolation = "LINEAR"


def import_result(context, folder, pose=True, controls=True, set_time=True):
    xyz, tri, names, values, rot, shift, fps = read(folder)
    scene = context.scene
    n = len(xyz)
    first = 1 if set_time else scene.frame_current
    step = 1 if set_time else scene.render.fps / scene.render.fps_base / fps
    label = "Face · " + Path(folder).name
    mesh = bpy.data.meshes.new(label)
    obj = bpy.data.objects.new(label, mesh)
    try:
        mesh.from_pydata(xyz[0].tolist(), [], tri.tolist())
        mesh.update()
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        obj.rotation_mode = "QUATERNION"
        obj["fm_start"] = first
        obj["fm_step"] = step
        obj["fm_count"] = n
        obj["fm_fps"] = fps
        obj["fm_source"] = str(folder)
        basis = obj.shape_key_add(name="Basis", from_mix=False)
        keys = mesh.shape_keys
        keys.use_relative = False
        previous = None
        for i, verts in enumerate(xyz):
            key = basis if i == 0 else obj.shape_key_add(name=f"Frame {i:03d}", from_mix=False)
            key.data.foreach_set("co", verts.ravel())
            key.interpolation = "KEY_LINEAR"
            frame = first + i * step
            keys.eval_time = key.frame
            keys.keyframe_insert("eval_time", frame=frame)
            if pose:
                q = Matrix(rot[i]).to_quaternion()
                if previous is not None:
                    q.make_compatible(previous)
                previous = q
                obj.rotation_quaternion = q
                obj.location = shift[i]
                for path in ("location", "rotation_quaternion"):
                    obj.keyframe_insert(path, frame=frame, group="Head Pose")
        if controls:
            obj["fm_names"] = json.dumps(names)
            for j, name in enumerate(names):
                obj[name] = float(values[0, j])
                obj.id_properties_ui(name).update(min=0.0, max=1.0)
                obj.keyframe_insert(data_path='["' + name + '"]', frame=first, group="Raw Controls")
            by_path = {f.data_path: f for f in curves(obj)}
            for j, name in enumerate(names):
                fc = by_path['["' + name + '"]']
                fc.keyframe_points.add(n - 1)
                fc.keyframe_points.foreach_set(
                    "co", [a for i in range(n) for a in (first + i * step, float(values[i, j]))]
                )
                fc.update()
        linear(keys)
        linear(obj)
        context.collection.objects.link(obj)
    except Exception:
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        raise
    if set_time:
        scene.frame_start = 1
        scene.frame_end = n
        scene.render.fps = round(fps)
        scene.render.fps_base = round(fps) / fps
    for selected in context.selected_objects:
        selected.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    scene.frame_set(first)
    return obj


class FMSettings(bpy.types.PropertyGroup):
    folder: StringProperty(name="Result", subtype="DIR_PATH")
    pose: BoolProperty(name="Head motion", default=True)
    controls: BoolProperty(name="Import raw curves", default=True)
    timing: BoolProperty(name="Set scene FPS and range", default=True)


class FM_OT_import(bpy.types.Operator):
    bl_idname = "face_motion.load"
    bl_label = "Import Performance"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        opt = context.scene.face_motion
        try:
            obj = import_result(
                context, bpy.path.abspath(opt.folder), opt.pose, opt.controls, opt.timing
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Imported {obj['fm_count']} frames")
        return {"FINISHED"}


class FM_OT_export(bpy.types.Operator, ExportHelper):
    bl_idname = "face_motion.write_curves"
    bl_label = "Export Raw CSV"
    filename_ext = ".csv"

    @classmethod
    def poll(cls, context):
        return bool(context.object and "fm_names" in context.object)

    def execute(self, context):
        obj = context.object
        names = json.loads(obj["fm_names"])
        by_path = {f.data_path: f for f in curves(obj)}
        target = Path(self.filepath)
        if target.resolve() == (Path(obj["fm_source"]) / "direct.csv").resolve():
            self.report({"ERROR"}, "Choose a new file to preserve the original solve")
            return {"CANCELLED"}
        tracks = [by_path.get('["' + k + '"]') for k in names]
        with target.open("w", newline="", encoding="utf8") as stream:
            w = csv.writer(stream)
            w.writerow(["frame", "time_s", *names])
            for i in range(obj["fm_count"]):
                t = obj["fm_start"] + obj["fm_step"] * i
                row = [
                    min(1.0, max(0.0, fc.evaluate(t) if fc else obj[k]))
                    for fc, k in zip(tracks, names)
                ]
                w.writerow([i, i / obj["fm_fps"], *row])
        return {"FINISHED"}


class FM_PT_panel(bpy.types.Panel):
    bl_label = "Face Motion"
    bl_idname = "FM_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Face Motion"

    def draw(self, context):
        ui = self.layout
        opt = context.scene.face_motion
        BRIDGE.draw(ui, context)
        box = ui.box()
        box.prop(opt, "folder")
        box.prop(opt, "pose")
        box.prop(opt, "controls")
        box.prop(opt, "timing")
        box.operator("face_motion.load", icon="IMPORT")
        ui.operator("face_motion.write_curves", icon="EXPORT")
        ui.label(text="Mesh playback uses baked shapes.")


classes = (FMSettings, FM_OT_import, FM_OT_export, FM_PT_panel)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.face_motion = PointerProperty(type=FMSettings)
    BRIDGE.register()


def unregister():
    BRIDGE.unregister()
    del bpy.types.Scene.face_motion
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
