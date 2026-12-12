"""SOMA motion generation, preview and optional PMX retargeting."""

from array import array
import json
from math import floor, isclose
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import addon_utils
import bpy
from bpy_extras.anim_utils import animdata_get_channelbag_for_assigned_slot
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from . import pmx_motion
from .. import services

MODEL_FPS = 30
_pending = None


def scene_fps(scene):
    return scene.render.fps / scene.render.fps_base


def drives_other_data(armature):
    # A generated rig may already drive a mesh, proxy collider or constraint.
    # Blender also counts its own scene pointer and collection as users.
    users = bpy.data.user_map(subset={armature}).get(armature, ())
    return (len(armature.users_collection) > 1 or armature.use_fake_user
            or any(not isinstance(item, (bpy.types.Scene, bpy.types.Collection))
                   for item in users))


def remove_preview(armature):
    if armature and armature.get("kn_motion_preview"):
        if drives_other_data(armature):
            del armature["kn_motion_preview"]
        else:
            remove_generated_armature(armature)


def remove_generated_armature(armature):
    action = armature.animation_data.action if armature.animation_data else None
    data = armature.data
    bpy.data.objects.remove(armature, do_unlink=True)
    if data.users == 0:
        bpy.data.armatures.remove(data)
    if action and action.users == 0:
        bpy.data.actions.remove(action)


def remove_arp_source(scene, armature):
    if not armature or not armature.get("kn_motion_arp_source"):
        return
    if getattr(scene, "source_rig", None) == armature.name:
        scene.source_rig = ""
        scene.source_action = ""
    remove_generated_armature(armature)


def import_bvh_motion(context, content, frame, name="SOMA 预览"):
    if not hasattr(bpy.types, "IMPORT_ANIM_OT_bvh"):
        addon_utils.enable("io_anim_bvh", default_set=False)
    if not hasattr(bpy.types, "IMPORT_ANIM_OT_bvh"):
        raise RuntimeError("Blender 的 BVH 导入器不可用")
    before = {obj.as_pointer() for obj in context.scene.objects}
    selected = list(context.selected_objects)
    active = context.view_layer.objects.active
    try:
        with TemporaryDirectory(prefix="soma-bvh-") as temp:
            path = Path(temp) / "SOMA.bvh"
            path.write_bytes(content)
            result = bpy.ops.import_anim.bvh(
                filepath=str(path), target="ARMATURE", frame_start=frame,
                global_scale=.01, axis_forward="-Z", axis_up="Y",
                use_fps_scale=True, update_scene_fps=False, update_scene_duration=False,
                rotate_mode="QUATERNION",
            )
        armatures = [obj for obj in context.scene.objects
                     if obj.type == "ARMATURE" and obj.as_pointer() not in before]
        if "FINISHED" not in result or len(armatures) != 1 or not pmx_motion.is_soma(armatures[0]):
            raise ValueError("未得到一个 SOMA-77 骨架")
        armature = armatures[0]
        armature.name = name
        armature.show_in_front = True
        armature.data.display_type = "STICK"
        if armature.animation_data and armature.animation_data.action:
            armature.animation_data.action.name = name
        return armature
    except Exception:
        for obj in list(context.scene.objects):
            if obj.type == "ARMATURE" and obj.as_pointer() not in before:
                obj["kn_motion_preview"] = True
                remove_preview(obj)
        raise
    finally:
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in selected:
            obj.select_set(True)
        context.view_layer.objects.active = active


def align_end_frame(armature, end_frame):
    if end_frame is None:
        return
    start, current_end = pmx_motion.action_range(armature)
    if abs(current_end - end_frame) < 1e-6:
        return
    if current_end <= start:
        raise ValueError("服务仅返回一帧，未得到过渡动作")
    scale = (end_frame - start) / (current_end - start)
    bag = animdata_get_channelbag_for_assigned_slot(armature.animation_data)
    for curve in bag.fcurves:
        for key in curve.keyframe_points:
            for coord in (key.co, key.handle_left, key.handle_right):
                coord.x = start + (coord.x - start) * scale
        curve.update()


def output_frames(job):
    start = job["frame"]
    step = job["scene_fps"] / job["output_fps"]
    end = job["end_frame"]
    if end is None:
        # Count playable frames. The final key is one sample before the clip ends.
        count = max(1, round(job["payload"]["duration"] * job["output_fps"]))
        return [start + sample * step for sample in range(count)]

    intervals = floor((end - start) / step)
    frames = [start + sample * step for sample in range(intervals + 1)]
    if abs(frames[-1] - end) <= .00001:
        frames[-1] = end
    else:
        frames.append(end)
    return frames


def resample_action(armature, job):
    align_end_frame(armature, job["end_frame"])
    frames = output_frames(job)
    bag = animdata_get_channelbag_for_assigned_slot(armature.animation_data)
    for curve in bag.fcurves:
        keys = curve.keyframe_points
        if len(keys) == len(frames) and all(abs(key.co.x - frame) <= .00001
                                           for key, frame in zip(keys, frames)):
            continue
        coords = array("f")
        for frame in frames:
            coords.extend((frame, curve.evaluate(frame)))
        keys.clear()
        keys.add(len(frames))
        keys.foreach_set("co", coords)
        for key in keys:
            key.interpolation = "LINEAR"
        curve.update()
    armature["kimodo_output_fps"] = job["output_fps"]
    return len(frames)


def finish_request():
    global _pending
    if _pending is None:
        return None
    scene, job, proc, temp, folder = _pending
    try:
        settings = scene.kn_motion
    except (AttributeError, ReferenceError):
        stop()
        return None
    message = services.last_line(folder / "client.log")
    if proc.poll() is None:
        if message:
            settings.status = message
            services.redraw()
        return .2
    _pending = None
    failure = (message or "动作生成未完成") if proc.returncode else ""
    try:
        if (folder / "cancel").exists():
            failure = "已取消动作任务"
        if not failure and job.get("check"):
            settings.status = message
            services.redraw()
            return None
        if not failure:
            content = (folder / "result.bvh").read_bytes()
    except OSError as exc:
        failure = str(exc)
    finally:
        temp.cleanup()
    if failure:
        settings.status = failure
    elif bpy.context.scene != scene or bpy.context.mode != "OBJECT":
        settings.status = "场景或编辑模式已切换，导入已取消"
    elif not isclose(scene_fps(scene), job["scene_fps"]):
        settings.status = "场景帧率已变化，请重新生成"
    else:
        try:
            rig = import_bvh_motion(bpy.context, content, job["frame"], "Kimodo · SOMA")
            rig["kn_motion_preview"] = True
            try:
                samples = resample_action(rig, job)
            except Exception:
                remove_preview(rig)
                raise
            old = settings.preview
            settings.preview = rig
            if old == settings.source:
                settings.source = None
            remove_arp_source(scene, settings.arp_source)
            remove_preview(old)
            start, end = pmx_motion.action_range(rig)
            settings.status = f"已导入 Kimodo · {samples} 个采样 · 帧 {start:g}–{end:g}"
        except (OSError, RuntimeError, ValueError) as exc:
            settings.status = str(exc)
    if bpy.context.screen:
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
    return None


def armature_only(_settings, obj):
    return obj.type == "ARMATURE"


class KNMOTION_Settings(PropertyGroup):
    mode: EnumProperty(name="生成方式", items=(
        ("TEXT", "文本", "只使用文本，无需现有骨架"),
        ("START_END", "首尾补间", "指定首尾姿态，生成中间动作"),
        ("START", "首帧续写", "指定首帧姿态，按提示词和时长向后生成"),
    ))
    prompt: StringProperty(name="提示词", default="A person takes one step forward.",
                           description="描述生成的动作，优先使用英文")
    duration: FloatProperty(name="时长（秒）", min=1, max=10, default=4)
    output_fps: FloatProperty(name="输出 FPS", min=1, max=120, default=30, precision=3,
                              description="生成 Action 的每秒采样数。场景 FPS 保持原值")
    steps: IntProperty(name="扩散步数", min=10, max=100, default=36)
    seed: IntProperty(name="种子", min=-1, default=42, description="-1 让 Kimodo 每次随机取种子")
    advanced: BoolProperty(name="高级参数")
    start_frame: IntProperty(name="起始帧", default=1)
    end_frame: IntProperty(name="结束帧", default=30)
    source: PointerProperty(type=bpy.types.Object, name="姿态骨架", poll=armature_only,
                            description="SOMA 或 PMX 骨架。留空时读取当前选中的骨架")
    target: PointerProperty(type=bpy.types.Object, name="PMX 目标", poll=armature_only)
    preview: PointerProperty(type=bpy.types.Object, name="SOMA 预览", poll=armature_only)
    arp_source: PointerProperty(type=bpy.types.Object)
    rollback_target: PointerProperty(type=bpy.types.Object)
    previous_action: PointerProperty(type=bpy.types.Action)
    previous_slot: StringProperty()
    applied_action: PointerProperty(type=bpy.types.Action)
    last_job: StringProperty(options={"SKIP_SAVE"})
    status: StringProperty(name="状态", default="就绪", options={"SKIP_SAVE"})


def make_job(context, settings):
    scene = context.scene
    fps = scene_fps(scene)
    start = settings.start_frame
    end = settings.end_frame if settings.mode == "START_END" else None
    prompt = settings.prompt.strip()
    if not prompt:
        raise ValueError("请填写 Kimodo 提示词")
    if len(prompt) > 800:
        raise ValueError("Kimodo 提示词最多 800 个字符")
    duration = settings.duration
    frame_indices = [0]
    if end is not None:
        count = round((end - start) * MODEL_FPS / fps) + 1
        if not MODEL_FPS <= count <= 10 * MODEL_FPS:
            raise ValueError("首尾间隔须为 30–300 个 Kimodo 模型帧")
        duration = count / MODEL_FPS
        frame_indices.append(count - 1)
    payload = {"prompt": prompt, "duration": duration, "steps": settings.steps,
               "seed": settings.seed if settings.seed >= 0 else None}
    if settings.mode != "TEXT":
        source = settings.source or context.active_object
        poses = pmx_motion.capture_span(context, source, start, end)
        payload["constraints"] = [{"type": "fullbody", "frame_indices": frame_indices,
                                   "local_joints_rot": [pose["rotations"] for pose in poses],
                                   "root_positions": [pose["root"] for pose in poses]}]
    return {"payload": payload, "frame": start, "end_frame": end,
            "scene_fps": fps, "output_fps": settings.output_fps}


def launch(context, job):
    global _pending
    if _pending is not None:
        raise ValueError("已有 Kimodo 任务在运行")
    if not job.get("check") and not isclose(scene_fps(context.scene), job["scene_fps"]):
        raise ValueError("场景帧率已变化，请重新生成")
    connection = services.connection(context, "kimodo")
    temp = TemporaryDirectory(prefix="kimodo-motion-")
    folder = Path(temp.name)
    settings = context.scene.kn_motion
    try:
        if job.get("check"):
            args = ("check",)
        else:
            args = ("generate", folder / "request.json", folder / "result.bvh")
            (folder / "request.json").write_text(json.dumps(job["payload"]), encoding="utf-8")
        proc = services.start(connection, folder, folder / "client.log", *args)
    except Exception:
        temp.cleanup()
        raise
    _pending = context.scene, job, proc, temp, folder
    if not job.get("check"):
        settings.last_job = json.dumps(job)
    settings.status = "Kimodo 正在检查连接" if job.get("check") else "Kimodo 正在生成动作"
    if not bpy.app.timers.is_registered(finish_request):
        bpy.app.timers.register(finish_request, first_interval=.2)


@bpy.app.handlers.persistent
def stop(*_args):
    global _pending
    if _pending is not None:
        _, _, proc, temp, folder = _pending
        _pending = None
        (folder / "cancel").touch()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        temp.cleanup()
    if bpy.app.timers.is_registered(finish_request):
        bpy.app.timers.unregister(finish_request)


class KNMOTION_OT_Cancel(Operator):
    bl_idname = "knmotion.cancel"
    bl_label = "取消生成"

    def execute(self, context):
        if _pending is None:
            return {"CANCELLED"}
        (_pending[4] / "cancel").touch()
        context.scene.kn_motion.status = "正在取消"
        return {"FINISHED"}


class MotionOperator(Operator):
    @classmethod
    def poll(cls, context):
        return _pending is None and context.scene is not None and context.mode == "OBJECT"

    def failure(self, context, exc):
        context.scene.kn_motion.status = str(exc)
        self.report({"ERROR"}, str(exc))
        return {"CANCELLED"}


class KNMOTION_OT_Health(MotionOperator):
    bl_idname = "knmotion.health"
    bl_label = "检查服务"

    def execute(self, context):
        settings = context.scene.kn_motion
        try:
            launch(context, {"check": True})
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            return self.failure(context, exc)
        return {"FINISHED"}


class KNMOTION_OT_Generate(MotionOperator):
    bl_idname = "knmotion.generate"
    bl_label = "生成 SOMA 预览"

    def execute(self, context):
        try:
            launch(context, make_job(context, context.scene.kn_motion))
        except (OSError, RuntimeError, ValueError) as exc:
            return self.failure(context, exc)
        return {"FINISHED"}


class KNMOTION_OT_Rerun(MotionOperator):
    bl_idname = "knmotion.rerun"
    bl_label = "重跑"
    bl_description = "按上次捕获的姿态和生成参数重跑。种子为 -1 时重新抽取"

    def execute(self, context):
        try:
            job = json.loads(context.scene.kn_motion.last_job)
            if "output_fps" not in job:
                raise ValueError("请先用新版 Kimodo 面板生成一次")
            launch(context, job)
        except (OSError, RuntimeError, ValueError) as exc:
            return self.failure(context, exc)
        return {"FINISHED"}


class KNMOTION_OT_PickFrame(MotionOperator):
    bl_idname = "knmotion.pick_frame"
    bl_label = "采用当前帧"
    bl_description = "把时间线的当前帧填入对应的起始或结束帧"
    bl_options = {"UNDO"}

    end: BoolProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        settings = context.scene.kn_motion
        name = "end_frame" if self.end else "start_frame"
        setattr(settings, name, context.scene.frame_current)
        return {"FINISHED"}


class KNMOTION_OT_NewSource(MotionOperator):
    bl_idname = "knmotion.new_source"
    bl_label = "新建 SOMA 源"
    bl_options = {"UNDO"}

    def execute(self, context):
        settings = context.scene.kn_motion
        try:
            rig = import_bvh_motion(context, (pmx_motion.DATA / "soma-tpose.bvh").read_bytes(),
                                    context.scene.frame_current, "SOMA 关键帧源")
            rig.animation_data_clear()
            settings.source = rig
        except (OSError, RuntimeError, ValueError) as exc:
            return self.failure(context, exc)
        return {"FINISHED"}


class KNMOTION_OT_Keep(MotionOperator):
    bl_idname = "knmotion.keep"
    bl_label = "保留为动作源"
    bl_description = "保留当前骨架与动作，并将它用作下一次生成的姿态源"
    bl_options = {"UNDO"}

    def execute(self, context):
        settings = context.scene.kn_motion
        rig = settings.preview
        if not rig or not rig.get("kn_motion_preview"):
            return {"CANCELLED"}
        del rig["kn_motion_preview"]
        settings.source, settings.preview = rig, None
        settings.status = "已保留骨架与动作 · " + rig.name
        return {"FINISHED"}


class KNMOTION_OT_Discard(MotionOperator):
    bl_idname = "knmotion.discard"
    bl_label = "撤回预览"
    bl_options = {"UNDO"}

    def execute(self, context):
        settings = context.scene.kn_motion
        preview = settings.preview
        if not preview or not preview.get("kn_motion_preview"):
            return {"CANCELLED"}
        if drives_other_data(preview):
            self.report({"WARNING"}, "骨架仍被其他数据使用，请先解除关联或保留为动作源")
            return {"CANCELLED"}
        if preview == settings.source:
            settings.source = None
        settings.preview = None
        remove_arp_source(context.scene, settings.arp_source)
        remove_preview(preview)
        settings.status = "已撤回 SOMA 预览"
        return {"FINISHED"}


class KNMOTION_OT_Retarget(MotionOperator):
    bl_idname = "knmotion.retarget"
    bl_label = "烘焙到 PMX"
    bl_description = "建立可编辑的独立 Action，沿用原有的其他曲线，可撤回此次应用"
    bl_options = {"UNDO"}

    def execute(self, context):
        settings = context.scene.kn_motion
        source, target = settings.preview, settings.target
        try:
            if not pmx_motion.is_soma(source) or not target or source == target:
                raise ValueError("请先生成 SOMA 预览并选择另一副 PMX 骨架")
            anim = target.animation_data
            if anim and (anim.use_tweak_mode or anim.action_blend_type != "REPLACE" or anim.action_influence != 1):
                raise ValueError("请退出 NLA 编辑模式，使用替换模式且 Action 影响为 1")
            old = anim.action if anim else None
            slot_name = anim.action_slot.identifier if anim and anim.action_slot else ""
            action, slot, scale, feet = pmx_motion.bake_pmx(context, source, target, old, slot_name)
            anim = target.animation_data_create()
            anim.action = action
            anim.action_slot = slot
            settings.previous_action = old
            settings.previous_slot = slot_name
            settings.rollback_target = target
            settings.applied_action = action
            settings.status = f"PMX Action 已应用 · 比例 {scale:.3f} · {feet} 个足部 IK 控制器"
            pmx_motion.set_frame(context.scene, context.scene.frame_current + context.scene.frame_subframe)
        except (OSError, RuntimeError, ValueError) as exc:
            return self.failure(context, exc)
        return {"FINISHED"}


class KNMOTION_OT_Revert(MotionOperator):
    bl_idname = "knmotion.revert"
    bl_label = "撤回 PMX 应用"
    bl_options = {"UNDO"}

    def execute(self, context):
        settings = context.scene.kn_motion
        target, action = settings.rollback_target, settings.applied_action
        anim = target.animation_data if target else None
        if not anim or not action or anim.action != action or anim.use_tweak_mode:
            return self.failure(context, ValueError("PMX 当前 Action 已变更，撤回未覆盖当前编辑"))
        old = settings.previous_action
        anim.action = old
        if old:
            slot = next((s for s in old.slots if s.identifier == settings.previous_slot), None)
            anim.action_slot = slot
        settings.applied_action = None
        settings.rollback_target = None
        settings.previous_action = None
        settings.previous_slot = ""
        if action.users == 0:
            action.use_fake_user = True
        pmx_motion.set_frame(context.scene, context.scene.frame_current + context.scene.frame_subframe)
        settings.status = "已恢复原 PMX Action · 生成动作保留在动作库"
        return {"FINISHED"}


class KNMOTION_OT_Arp(MotionOperator):
    bl_idname = "knmotion.arp_map"
    bl_label = "填写 ARP Remap"
    bl_description = "按目标腿 IK 状态填写 Remap，并为 Auto-Rig Pro 准备独立的等比例源骨架"
    bl_options = {"UNDO"}

    def execute(self, context):
        settings = context.scene.kn_motion
        arp_source = None
        try:
            source, target = settings.preview, settings.target
            if not pmx_motion.is_soma(source) or not target or not source.animation_data:
                raise ValueError("请先生成 SOMA 预览并选择 PMX 骨架")
            original = source.animation_data
            if original.action is None or original.action_slot is None:
                raise ValueError("SOMA 预览没有可供重定向的 Action Slot")
            arp_source = source.copy()
            arp_source.data = source.data.copy()
            arp_source.animation_data.action = original.action.copy()
            arp_source.animation_data.action_slot = next(
                slot for slot in arp_source.animation_data.action.slots
                if slot.identifier == original.action_slot.identifier
            )
            arp_source["kn_motion_preview"] = False
            arp_source["kn_motion_arp_source"] = True
            arp_source.name = f"{source.name} · ARP"
            context.collection.objects.link(arp_source)
            count, feet, scale = pmx_motion.load_arp_map(context, arp_source, target)
            arp_source.scale = source.scale * scale
            context.view_layer.update()
            remove_arp_source(context.scene, settings.arp_source)
            settings.arp_source = arp_source
            settings.status = f"ARP Remap · {count} 对 · {feet} 个足部 IK · 源比例 {scale:.3f}"
        except (OSError, RuntimeError, ValueError) as exc:
            remove_arp_source(context.scene, arp_source)
            return self.failure(context, exc)
        return {"FINISHED"}


class KNMOTION_PT_Motion(Panel):
    bl_label = "Kimodo · 动作生成"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Kimodo + NeDO"
    bl_order = 10

    def draw(self, context):
        layout = self.layout
        settings = context.scene.kn_motion
        layout.prop(settings, "mode", expand=True)
        if settings.mode != "TEXT":
            row = layout.row(align=True)
            row.prop(settings, "source")
            row.operator("knmotion.new_source", text="", icon="ADD")
        row = layout.row(align=True)
        row.prop(settings, "start_frame")
        row.operator("knmotion.pick_frame", text="", icon="TIME").end = False
        if settings.mode == "START_END":
            row = layout.row(align=True)
            row.prop(settings, "end_frame")
            row.operator("knmotion.pick_frame", text="", icon="TIME").end = True
            layout.prop(settings, "output_fps")
        else:
            row = layout.row(align=True)
            row.prop(settings, "duration")
            row.prop(settings, "output_fps")
        layout.prop(settings, "prompt")
        layout.prop(settings, "advanced", emboss=False, icon="TRIA_DOWN" if settings.advanced else "TRIA_RIGHT")
        if settings.advanced:
            row = layout.row(align=True)
            row.prop(settings, "steps")
            row.prop(settings, "seed")
        row = layout.row(align=True)
        row.operator("knmotion.health", icon="URL")
        row.operator("knmotion.generate", icon="ARMATURE_DATA")
        row = layout.row(align=True)
        rerun = row.row(align=True)
        rerun.enabled = bool(settings.last_job)
        rerun.operator("knmotion.rerun", icon="FILE_REFRESH")
        discard = row.row(align=True)
        discard.enabled = bool(settings.preview)
        discard.operator("knmotion.discard", icon="TRASH")
        layout.prop(settings, "target")
        row = layout.row(align=True)
        row.enabled = bool(settings.preview and settings.target)
        row.operator("knmotion.retarget", icon="ACTION")
        row.operator("knmotion.arp_map", icon="BONE_DATA")
        if settings.applied_action:
            layout.operator("knmotion.revert", icon="LOOP_BACK")
        if settings.preview:
            layout.operator("knapi.sync_range", icon="MOD_CLOTH")
            layout.operator("knmotion.keep", icon="FAKE_USER_ON")
        if _pending is not None:
            layout.operator("knmotion.cancel", icon="CANCEL")
        for i in range(0, min(160, len(settings.status)), 28):
            layout.label(text=settings.status[i:i+28])


CLASSES = (KNMOTION_OT_Cancel, KNMOTION_Settings, KNMOTION_OT_Health,
           KNMOTION_OT_Generate, KNMOTION_OT_Rerun, KNMOTION_OT_PickFrame, KNMOTION_OT_NewSource,
           KNMOTION_OT_Keep, KNMOTION_OT_Discard, KNMOTION_OT_Retarget, KNMOTION_OT_Revert,
           KNMOTION_OT_Arp, KNMOTION_PT_Motion)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.kn_motion = PointerProperty(type=KNMOTION_Settings)
    bpy.app.handlers.load_pre.append(stop)


def unregister():
    bpy.app.handlers.load_pre.remove(stop)
    stop()
    del bpy.types.Scene.kn_motion
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
