"""Viewport attachments and body-following fitted layers."""

from pathlib import Path
import struct
import time

import bpy
import numpy as np
from bpy.props import EnumProperty, IntProperty, BoolProperty, StringProperty
from bpy_extras import view3d_utils
from mathutils.bvhtree import BVHTree

from . import colliders, fit_validation, geometry, jobs


class KNCLA_OT_viewport_tack(bpy.types.Operator):
    bl_idname = "kncloth.viewport_tack"
    bl_label = "点击衣片假缝"
    bl_description = "在视图点击衣片，固定最近的顶点到身体。Shift 点击移除"
    bl_options = {"UNDO"}

    panel_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    vertex_index: IntProperty(default=-1, min=-1, options={"HIDDEN", "SKIP_SAVE"})
    remove: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        settings = context.scene.kn_cloth
        return (context.mode == "OBJECT" and jobs.active_job() is None
                and geometry.is_garment(settings.active_garment))

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "请在 3D 视图中使用人体假缝")
            return {"CANCELLED"}
        context.workspace.status_text_set("点击衣片添加假缝，Shift 点击移除，Esc 取消")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        context.workspace.status_text_set(None)

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self.cancel(context)
            return {"CANCELLED"}
        if event.type != "LEFTMOUSE" or event.value != "PRESS":
            return {"PASS_THROUGH"}
        if context.area is None or context.area.type != "VIEW_3D":
            self.cancel(context)
            return {"CANCELLED"}
        region = next((region for region in context.area.regions if region.type == "WINDOW"), None)
        view = context.space_data.region_3d
        if region is None or view is None:
            self.cancel(context)
            return {"CANCELLED"}
        coord = (event.mouse_x - region.x, event.mouse_y - region.y)
        if not (0 <= coord[0] < region.width and 0 <= coord[1] < region.height):
            return {"PASS_THROUGH"}
        origin = view3d_utils.region_2d_to_origin_3d(region, view, coord)
        vector = view3d_utils.region_2d_to_vector_3d(region, view, coord)
        hit, location, _, face, panel, matrix = context.scene.ray_cast(context.evaluated_depsgraph_get(), origin, vector)
        garment = context.scene.kn_cloth.active_garment
        if (not hit or panel is None or not geometry.is_panel(panel, garment)
                or panel.modifiers or panel.data.shape_keys or not 0 <= face < len(panel.data.polygons)):
            self.report({"WARNING"}, "请点击当前衣物中可见的原始衣片")
            return {"RUNNING_MODAL"}
        self.panel_name = panel.name
        self.vertex_index = min(panel.data.polygons[face].vertices,
                                key=lambda i: (matrix @ panel.data.vertices[i].co - location).length_squared)
        self.remove = event.shift
        self.cancel(context)
        return self.execute(context)

    def execute(self, context):
        settings = context.scene.kn_cloth
        panel = bpy.data.objects.get(self.panel_name)
        index = self.vertex_index
        if (panel is None or not geometry.is_panel(panel, settings.active_garment)
                or not 0 <= index < len(panel.data.vertices)):
            self.report({"ERROR"}, "未找到当前衣物中的指定顶点")
            return {"CANCELLED"}
        if panel.data.users > 1:
            self.report({"ERROR"}, "此衣片共享网格，请先使其成为单用户")
            return {"CANCELLED"}
        group = panel.vertex_groups.get(geometry.TACK_GROUP)
        if self.remove:
            if group and any(entry.group == group.index for entry in panel.data.vertices[index].groups):
                group.remove([index])
                return {"FINISHED"}
            self.report({"INFO"}, "此顶点没有假缝")
            return {"CANCELLED"}
        if settings.collider is None or settings.without_collider:
            self.report({"ERROR"}, "请先指定身体碰撞网格")
            return {"CANCELLED"}
        pin = panel.vertex_groups.get(geometry.PIN_GROUP)
        if pin and any(entry.group == pin.index and entry.weight > .5
                       for entry in panel.data.vertices[index].groups):
            self.report({"ERROR"}, "此顶点已有固定点，请选择邻近衣片顶点")
            return {"CANCELLED"}
        try:
            unit = geometry.scene_scale(context.scene)
            points, faces, _ = geometry.collider_sample(settings.collider, context.evaluated_depsgraph_get(), unit)
            tree = BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True)
            point = (panel.matrix_world @ panel.data.vertices[index].co) * unit
            if tree.find_nearest(point, .10)[0] is None:
                raise ValueError("假缝点须距离身体 10 cm 以内，请先摆好衣片")
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if group is None:
            group = panel.vertex_groups.new(name=geometry.TACK_GROUP)
        group.add([index], 1., "REPLACE")
        settings.tack_enabled = True
        return {"FINISHED"}


def fit_preview(context):
    garment = context.scene.kn_cloth.active_garment
    return garment.get(geometry.FIT_RESULT) if geometry.is_garment(garment) else None


def preview_frame(preview, count):
    cache = Path(bpy.path.abspath(preview["nedo_cache"]))
    with cache.open("rb") as stream:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError("局部试穿缓存不完整，请重新运行")
        frames, vertices = struct.unpack(">ii", header)
        if (frames != preview["nedo_frames"] or vertices != count
                or cache.stat().st_size != 8 + frames * (4 + vertices * 12)):
            raise ValueError("局部试穿缓存已变化，请重新运行")
        idx = float(np.clip(preview.modifiers["NeDO MDD"].eval_frame, 0, frames - 1))
        before = int(idx)
        stream.seek(8 + 4 * frames + before * vertices * 12)
        a = np.fromfile(stream, dtype=">f4", count=vertices * 3).reshape(-1, 3)
        if idx != before:
            b = np.fromfile(stream, dtype=">f4", count=vertices * 3).reshape(-1, 3)
            a = a + (idx - before) * (b - a)
        if not np.isfinite(a).all():
            raise ValueError("局部试穿缓存有无效坐标")
        return a


class KNCLA_OT_fit_review(bpy.types.Operator):
    bl_idname = "kncloth.fit_review"
    bl_label = "局部试穿预览"
    bl_options = {"UNDO"}

    action: EnumProperty(items=[("SHOW", "显示预览", ""), ("EDIT", "返回编辑", ""),
                                ("CHECK", "检查穿模", ""), ("APPLY", "采用此帧", "")])

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and jobs.active_job() is None and fit_preview(context) is not None

    def execute(self, context):
        settings = context.scene.kn_cloth
        garment = settings.active_garment
        preview = fit_preview(context)
        ids = set(preview["nedo_fit_panels"])
        panels = sorted((o for o in garment.objects if geometry.is_panel(o, garment)),
                        key=lambda o: o[geometry.PANEL_INDEX])
        movable = [panel for panel in panels if panel[geometry.PANEL_INDEX] in ids]
        if self.action == "EDIT":
            geometry.discard_fit_result(context.view_layer, garment)
            if movable:
                geometry.make_active(context, movable)
            return {"FINISHED"}
        context.scene.frame_set(preview["nedo_fit_anchor"])
        if self.action == "SHOW":
            geometry.show_fit_result(context.view_layer, garment)
            return {"FINISHED"}
        unit = geometry.scene_scale(context.scene)
        try:
            if settings.collider is None or settings.without_collider:
                raise ValueError("请为当前衣物设置身体碰撞网格")
            snapshot = geometry.snapshot_cloth(garment, unit)
            if geometry.fit_signature(snapshot, unit) != preview["nedo_fit_signature"]:
                raise ValueError("衣片摆位或拓扑已改变，请重新运行局部试穿")
            mesh = preview_frame(preview, len(snapshot.arrays["positions"]))
            spans = list(zip(snapshot.panel_offsets, snapshot.panel_offsets[1:]))
            active = np.zeros(len(mesh), dtype=bool)
            for i in ids:
                begin, end = spans[i]
                active[begin:end] = True
            faces = snapshot.arrays["faces"]
            selected_faces = active[faces[:, 0]]
            sampler = colliders.ColliderSampler(settings, context.view_layer, unit)
            skin, _ = sampler.sample(context.evaluated_depsgraph_get())
            skin_hits = fit_validation.count_crossings(mesh, faces[selected_faces], skin, sampler.faces)
            cloth_hits = fit_validation.count_crossings(mesh, faces[selected_faces])
            if np.any(~selected_faces):
                cloth_hits += fit_validation.count_crossings(mesh, faces[selected_faces], mesh, faces[~selected_faces])
            if self.action == "APPLY":
                prepared = []
                for i in sorted(ids):
                    panel = panels[i]
                    if panel.data.users != 1:
                        raise ValueError(f"衣片 {panel.name} 共享网格，请先使其成为单用户")
                    begin, end = spans[i]
                    inverse = np.array(panel.matrix_world.inverted())
                    local = mesh[begin:end] @ inverse[:3, :3].T + inverse[:3, 3]
                    prepared.append((panel.data, local.ravel()))
                for data, coordinates in prepared:
                    data.vertices.foreach_set("co", coordinates)
                    data.update()
                geometry.discard_fit_result(context.view_layer, garment)
                geometry.make_active(context, movable)
        except (IndexError, ValueError, RuntimeError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        status = f"人体相交 {skin_hits} 对，布层相交 {cloth_hits} 对"
        self.report({"WARNING"} if skin_hits or cloth_hits else {"INFO"}, status)
        return {"FINISHED"}


class KNCLA_OT_fit_play(bpy.types.Operator):
    bl_idname = "kncloth.fit_play"
    bl_label = "播放局部试穿"
    bl_description = "从头播放当前局部试穿，保持身体摆衣帧，Esc 停在当前样本"

    @classmethod
    def poll(cls, context):
        return context.window is not None and KNCLA_OT_fit_review.poll(context)

    def invoke(self, context, event):
        self.preview = fit_preview(context)
        self.start = time.monotonic()
        context.scene.frame_set(self.preview["nedo_fit_anchor"])
        geometry.show_fit_result(context.view_layer, context.scene.kn_cloth.active_garment)
        self.preview.modifiers["NeDO MDD"].eval_frame = 0
        self.timer = context.window_manager.event_timer_add(1 / 30, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        context.window_manager.event_timer_remove(self.timer)

    def modal(self, context, event):
        if event.type == "ESC" or fit_preview(context) != self.preview:
            self.cancel(context)
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        last = self.preview["nedo_frames"] - 1
        frame = min(last, (time.monotonic() - self.start) * self.preview["nedo_fit_fps"])
        self.preview.modifiers["NeDO MDD"].eval_frame = frame
        if frame >= last:
            self.cancel(context)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


classes = (KNCLA_OT_viewport_tack, KNCLA_OT_fit_review, KNCLA_OT_fit_play)
