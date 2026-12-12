"""SOMA keyframe capture, PMX control baking, and Auto-Rig Pro mapping."""

import json
from math import ceil, floor
from pathlib import Path

import bpy
from bpy_extras.anim_utils import action_ensure_channelbag_for_slot, animdata_get_channelbag_for_assigned_slot
from mathutils import Matrix, Quaternion, Vector

DATA = Path(__file__).resolve().parent
SOMA = json.loads((DATA / "soma-skeletons.json").read_text(encoding="utf-8"))["soma77"]
MAP = json.loads((DATA / "soma-pmx.json").read_text(encoding="utf-8"))
NAMES = tuple(SOMA["names"])
PARENTS = tuple(SOMA["parents"])
Y_UP = Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0)))
Y_ROT = Y_UP.to_quaternion()
SOMA_FOOT = {side: (f"{side}Foot", f"{side}ToeBase") for side in ("Left", "Right")}


def set_frame(scene, frame):
    lower = floor(frame)
    scene.frame_set(lower, subframe=frame - lower)


def pmx_bone(rig, name):
    direct = rig.pose.bones.get(name)
    if direct:
        return direct
    left = name.endswith(".L")
    right = name.endswith(".R")
    japanese = (("左" if left else "右") + name[:-2]) if left or right else name
    for bone in rig.pose.bones:
        mmd = getattr(bone, "mmd_bone", None)
        if mmd is not None and mmd.name_j == japanese:
            return bone
    return None


def resolve_pmx(rig):
    if rig is None or rig.type != "ARMATURE":
        raise ValueError("请选择 PMX 骨架")
    mapped = {name: bone for name, key in MAP["rotations"].items()
              if (bone := pmx_bone(rig, key)) is not None}
    trajectory = next((bone for name in MAP["trajectory"] if (bone := pmx_bone(rig, name))), None)
    missing = {"Hips", "Spine1", "Head", "LeftArm", "RightArm", "LeftHand", "RightHand",
               "LeftFoot", "RightFoot"} - mapped.keys()
    if trajectory is None or missing:
        raise ValueError("PMX 骨架缺少控制器 · " + ", ".join(sorted(missing or {"センター / グルーブ"})))
    return mapped, trajectory


def is_soma(rig):
    return rig and rig.type == "ARMATURE" and all(name in rig.pose.bones for name in NAMES)


def delta(bone):
    return bone.matrix.to_quaternion() @ bone.bone.matrix_local.to_quaternion().inverted()


def hip_to_ankles(hip, feet):
    return hip.z - sum(foot.z for foot in feet) / len(feet)


def capture_pose(context, rig):
    if not rig or rig.type != "ARMATURE":
        raise ValueError("请选择已摆姿态的 SOMA 或 PMX 骨架")
    if is_soma(rig):
        mapped = {name: rig.pose.bones[name] for name in NAMES}
        root = Y_UP @ mapped["Hips"].head
        unit_scale = mapped["Hips"].bone.head_local.z
        if not .85 <= unit_scale <= 1.15:
            raise ValueError("SOMA 源需要用插件导入的米制标准 T 姿态")
    else:
        mapped, _ = resolve_pmx(rig)
        hip = mapped["Hips"]
        rest_height = hip_to_ankles(hip.bone.head_local, [
            mapped[f"{side}Foot"].bone.head_local for side in SOMA_FOOT
        ])
        reference = dict(zip(NAMES, SOMA["rest"]))
        soma_height = reference["Hips"][1] - sum(reference[name][1] for name, _ in SOMA_FOOT.values()) / 2
        if rest_height < .05:
            raise ValueError("PMX 骨架的髋踝比例无效")
        reach = soma_height / rest_height
        root = Vector((0, 1, 0)) + Y_UP @ ((hip.head - hip.bone.head_local) * reach)
    worlds = []
    local = []
    for name, parent in zip(NAMES, PARENTS):
        parent_delta = worlds[parent] if parent >= 0 else Quaternion()
        world = Y_ROT @ delta(mapped[name]) @ Y_ROT.inverted() if name in mapped else parent_delta
        worlds.append(world)
        q = parent_delta.inverted() @ world
        q.normalize()
        if q.w < 0:
            q.negate()
        axis, angle = q.to_axis_angle()
        local.append(list(axis * angle))
    return {"root": list(root), "rotations": local}


def capture_span(context, rig, start, end=None):
    scene = context.scene
    original = scene.frame_current + scene.frame_subframe
    try:
        poses = []
        for frame in (start,) if end is None else (start, end):
            set_frame(scene, frame)
            poses.append(capture_pose(context, rig))
        return poses
    finally:
        set_frame(scene, original)


def foot_controls(rig, mapped):
    controls = {}
    for side, (foot, toe) in SOMA_FOOT.items():
        ik, toe_ik = (pmx_bone(rig, name) for name in MAP["feet"][side])
        shin = mapped.get(f"{side}Shin")
        active_ik = ik and shin and any(c.type == "IK" and not c.mute and c.influence > 0
                                        and c.target == rig and c.subtarget == ik.name for c in shin.constraints)
        if active_ik:
            controls[foot] = ik
            if toe_ik is not None and toe in mapped:
                controls[toe] = toe_ik
            for key in (f"{side}Leg", f"{side}Shin", foot, toe):
                mapped.pop(key, None)
    return controls


def project_channels(bone, basis):
    mode = bone.rotation_mode
    location, rotation, _scale = basis.decompose()
    if mode == "QUATERNION":
        prop, value = "rotation_quaternion", rotation
    elif mode == "AXIS_ANGLE":
        axis, angle = rotation.to_axis_angle()
        prop, value = "rotation_axis_angle", (angle, *axis)
    else:
        prop, value = "rotation_euler", rotation.to_euler(mode, bone.rotation_euler)
    return location, prop, tuple(value)


def leg_scale(source, mapped):
    src_hips = source.pose.bones["Hips"]
    src_z = hip_to_ankles(src_hips.bone.head_local, [
        source.data.bones[foot].head_local for foot, _ in SOMA_FOOT.values()
    ])
    dst_z = hip_to_ankles(mapped["Hips"].bone.head_local, [
        mapped[foot].bone.head_local for foot, _ in SOMA_FOOT.values()
    ])
    if min(src_z, dst_z) < .05:
        raise ValueError("源或目标髋踝高度无效")
    return dst_z / src_z


def bake_values(scene, source, target, start, end):
    mapped, trajectory = resolve_pmx(target)
    scale = leg_scale(source, mapped)
    feet = foot_controls(target, mapped)
    controls = {bone.name: key for key, bone in mapped.items()}
    feet_by_bone = {bone.name: name for name, bone in feet.items()}
    locators = {trajectory.name, *feet_by_bone}
    wanted = {**controls, **feet_by_bone, trajectory.name: "Hips"}
    channels = {}
    previous = {}
    saved = scene.frame_current + scene.frame_subframe
    try:
        if "kimodo_output_fps" in source:
            bag = animdata_get_channelbag_for_assigned_slot(source.animation_data)
            curve = bag.fcurves[0]
            frames = sorted({start, end, *(key.co.x for key in curve.keyframe_points)})
        else:
            frames = sorted({start, end, *range(ceil(start), floor(end) + 1)})
        for frame in frames:
            set_frame(scene, frame)
            pose_cache = {}

            def solve(pb):
                if pb.name in pose_cache:
                    return pose_cache[pb.name]
                parent = pb.parent
                original = pb.matrix.copy()
                if parent:
                    parent_now = solve(parent)
                    inherited = parent_now @ parent.matrix.inverted_safe() @ original
                    transforms = {"parent_matrix": parent_now, "parent_matrix_local": parent.bone.matrix_local}
                else:
                    inherited = original.copy()
                    transforms = {}
                if pb.name in wanted:
                    src = source.pose.bones[wanted[pb.name]]
                    if pb.name in locators:
                        origin = pb.bone.head_local
                        inherited.translation = origin + (src.head - src.bone.head_local) * scale
                    if pb.name in controls:
                        rotation = delta(src) @ pb.bone.matrix_local.to_quaternion()
                        inherited = Matrix.LocRotScale(inherited.translation, rotation, inherited.to_scale())
                    basis = pb.bone.convert_local_to_pose(inherited, pb.bone.matrix_local,
                                                          invert=True, **transforms)
                    location, prop, values = project_channels(pb, basis)
                    if pb.name in locators:
                        add(pb, "location", location)
                    if pb.name in controls:
                        add(pb, prop, values)
                pose_cache[pb.name] = inherited
                return inherited

            def add(pb, property_name, values):
                path = pb.path_from_id(property_name)
                if property_name == "rotation_quaternion":
                    q = Quaternion(values)
                    if path in previous:
                        q.make_compatible(previous[path])
                    previous[path] = q
                    values = q
                if property_name == "rotation_euler":
                    euler = pb.rotation_euler.copy()
                    euler[:] = values
                    if path in previous:
                        euler.make_compatible(previous[path])
                    previous[path] = euler
                    values = euler
                for axis, value in enumerate(values):
                    channels.setdefault((path, axis, pb.name), []).append((frame, value))

            for name in wanted:
                solve(target.pose.bones[name])
        return channels, scale, len(feet)
    finally:
        set_frame(scene, saved)


def action_range(rig):
    anim = rig.animation_data
    if anim is None or anim.action is None or anim.action_slot is None:
        raise ValueError("SOMA 源没有可烘焙的 Action Slot")
    return tuple(anim.action.frame_range)


def bake_pmx(context, source, target, base, base_slot):
    start, end = action_range(source)
    if end - start > 2400:
        raise ValueError("一次最多烘焙 2400 个场景帧")
    values, scale, foot_count = bake_values(context.scene, source, target, start, end)
    result = base.copy() if base else bpy.data.actions.new("SOMA · PMX")
    result.name = f"{source.name} · {target.name}"
    result.use_fake_user = False
    try:
        slot = next((s for s in result.slots if s.identifier == base_slot), None)
        if slot is None:
            slot = result.slots.new("OBJECT", target.name)
        bag = action_ensure_channelbag_for_slot(result, slot)
        for (path, axis, group), keys in values.items():
            curve = bag.fcurves.find(path, index=axis)
            if curve is None:
                curve = bag.fcurves.new(path, index=axis, group_name=group)
            else:
                outside = [(start - .001, curve.evaluate(start - .001)),
                           (end + .001, curve.evaluate(end + .001))]
                for point in reversed(list(curve.keyframe_points)):
                    if start <= point.co.x <= end:
                        curve.keyframe_points.remove(point, fast=True)
                for x, value in outside:
                    curve.keyframe_points.insert(x, value, options={"FAST"})
            points = curve.keyframe_points
            start_index = len(points)
            points.add(len(keys))
            for point, (frame, value) in zip(points[start_index:], keys):
                point.co = frame, value
                point.interpolation = "LINEAR"
            curve.update()
    except Exception:
        bpy.data.actions.remove(result)
        raise
    return result, slot, scale, foot_count


def load_arp_map(context, source, target):
    mapped, _ = resolve_pmx(target)
    scene = context.scene
    if not hasattr(scene, "bones_map_v2"):
        raise ValueError("Auto-Rig Pro Remap 尚未启用")
    scale = leg_scale(source, mapped)
    feet = foot_controls(target, mapped)
    mapped.update(feet)
    scene.source_rig = source.name
    scene.target_rig = target.name
    scene.source_action = source.animation_data.action.name
    context.view_layer.objects.active = source
    if "FINISHED" not in bpy.ops.arp.build_bones_list():
        raise RuntimeError("Auto-Rig Pro 未能生成骨骼列表")
    previous = scene.arp_remap_allow_root_update
    scene.arp_remap_allow_root_update = False
    assigned = 0
    try:
        for row in scene.bones_map_v2:
            bone = mapped.get(row.source_bone)
            row.name = bone.name if bone else "None"
            row.set_as_root = row.source_bone == "Hips"
            row.ik = row.source_bone in feet
            row.ik_world = False
            row.ik_create_constraints = False
            row.ik_pole = ""
            row.location = False
            assigned += bool(bone)
    finally:
        scene.arp_remap_allow_root_update = previous
    if not assigned:
        raise RuntimeError("Auto-Rig Pro 没有匹配到 PMX 骨骼")
    return assigned, len(feet), scale
