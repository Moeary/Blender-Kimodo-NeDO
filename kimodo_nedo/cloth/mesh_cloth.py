"""Turn an evaluated garment or part of an animated mesh into a NeDO panel."""

from collections import defaultdict
import json

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from mathutils.bvhtree import BVHTree

from . import colliders, geometry, jobs


def is_source(obj):
    return obj is not None and colliders.is_collider(obj) and not obj.get("nedo_remainder_of")


def auto_body(context, source):
    settings = context.scene.kn_cloth
    if settings.collider and settings.collider != source:
        return settings.collider
    others = [obj for obj in context.selected_objects if obj != source and is_source(obj)]
    if len(others) == 1:
        return others[0]
    rig = source.find_armature()
    if rig is None:
        return None
    candidates = [obj for obj in context.visible_objects
                  if obj != source and is_source(obj) and obj.find_armature() == rig
                  and any(word in obj.name.casefold() for word in ("body", "身体", "素体", "ボディ"))]
    return candidates[0] if len(candidates) == 1 else None


def weld_split_edges(points, faces):
    """Join coincident, oppositely oriented boundary edges, preserving per-loop UVs."""
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    boundary = edges[first[counts == 1]]
    pairs = defaultdict(list)
    coordinates = np.round(points.astype(np.float64), 6)
    for a, b in boundary:
        pairs[tuple(coordinates[a]), tuple(coordinates[b])].append((a, b))
    parent = np.arange(len(points), dtype=np.int32)

    def representative(vertex):
        while parent[vertex] != vertex:
            vertex = parent[vertex]
        return vertex

    for (start, end), forward in pairs.items():
        reverse = pairs.get((end, start), ())
        if start >= end or len(forward) != 1 or len(reverse) != 1:
            continue
        for a, b in zip(forward[0], reversed(reverse[0])):
            parent[representative(b)] = representative(a)
    return np.asarray([representative(index) for index in range(len(points))], dtype=np.int32)


def upper_pins(points, faces, fraction):
    """Find the upper band of each separate piece, leaving room for free vertices."""
    adjacent = defaultdict(set)
    for a, b, c in faces.tolist():
        adjacent[a].update((b, c))
        adjacent[b].update((a, c))
        adjacent[c].update((a, b))
    seen = set()
    pins = []
    for first in adjacent:
        if first in seen:
            continue
        component = {first}
        stack = [first]
        while stack:
            new = adjacent[stack.pop()] - component
            stack.extend(new)
            component.update(new)
        seen.update(component)
        indices = np.asarray(sorted(component))
        heights = points[indices, 2]
        if np.ptp(heights) < 1.e-6:
            raise ValueError("衣片包含水平网格，请指定固定顶点组或选择手动固定")
        selected = indices[heights >= heights.max() - np.ptp(heights) * fraction]
        pins.extend(selected.tolist())
    return pins


def face_selection(source, scope):
    if scope == "ALL":
        return None
    if scope == "MATERIAL":
        return {face.index for face in source.data.polygons
                if face.material_index == source.active_material_index}
    return {face.index for face in source.data.polygons if face.select and not face.hide}


def detail_vertices(points, faces, height):
    """Find thin triangles by minimum altitude in metres, irrespective of UV scale."""
    tri = points[faces]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    longest = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2).max(axis=1)
    return np.unique(faces[area2 < height * longest]).tolist()


def close_fit(panel, body, depsgraph, unit):
    """Area sampling prevents a dense lace edge from dominating garment classification."""
    points, faces, _ = geometry.collider_sample(body, depsgraph, unit)
    tree = BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True)
    tri = panel["vertices"][panel["faces"]]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    cumulative = np.cumsum(area, dtype=np.float64)
    sample = np.searchsorted(cumulative, np.linspace(.001, .999, 512) * cumulative[-1])
    centers = tri[sample].mean(axis=1)
    return sum(tree.find_nearest(point, .005)[0] is not None for point in centers) >= .9 * len(centers)


def panel_data(source, depsgraph, unit, selected, operator):
    evaluated = source.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
    if mesh is None:
        raise ValueError("衣物当前无法生成网格")
    try:
        if selected is not None:
            original = source.data
            if (len(original.polygons) != len(mesh.polygons)
                    or any(tuple(a.vertices) != tuple(b.vertices)
                           for a, b in zip(original.polygons, mesh.polygons))):
                raise ValueError("局部转换需要面序一致，请暂时关闭细分、实体化等改变拓扑的修改器")
        positions = geometry.world_vertices(evaluated, mesh, unit)
        if not np.isfinite(positions).all():
            raise ValueError("衣服包含无效坐标")
        mesh.calc_loop_triangles()
        triangles = [tri for tri in mesh.loop_triangles if selected is None or tri.polygon_index in selected]
        if not triangles:
            raise ValueError("没有可转为布料的面，请检查材质槽或所选面")
        indices = np.asarray([tri.vertices[:] for tri in triangles], dtype=np.int32)
        loops = np.asarray([tri.loops[:] for tri in triangles], dtype=np.int32)
        det = evaluated.matrix_world.to_3x3().determinant()
        if det == 0:
            raise ValueError("网格含零缩放，请调整物体缩放")
        if det < 0:
            indices = indices[:, ::-1]
            loops = loops[:, ::-1]
        remap = weld_split_edges(positions, indices) if operator.weld_seams else np.arange(len(positions))
        used, inverse = np.unique(remap[indices], return_inverse=True)
        faces = inverse.reshape(-1, 3).astype(np.int32)
        points = positions[used]
        if not geometry.have_area(points, faces):
            raise ValueError("存在零面积三角形，请清理网格或关闭接合 UV 缝")
        if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
            raise ValueError("发现重叠的正反面，请只选择单层衣料或关闭接合 UV 缝")
        edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        if np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)[1].max() > 2:
            raise ValueError("一条边连接了三张以上的面，请单独选择一层衣料")
        slots = [slot.material for slot in evaluated.material_slots]
        materials = [mat.original if mat else None for mat in slots]
        panel = {
            "name": source.name + " · 布料",
            "vertices": points,
            "source_indices": used,
            "source_topology": geometry.mesh_signature(mesh, det),
            "faces": faces,
            "face_materials": [tri.material_index for tri in triangles],
            "smooth_faces": np.asarray([tri.use_smooth for tri in triangles], dtype=np.bool_),
        }
        uv = mesh.uv_layers.active
        if uv:
            coords = np.empty((len(mesh.loops), 2), dtype=np.float32)
            uv.uv.foreach_get("vector", coords.ravel())
            panel.update(uvs=coords[loops], uv_name=uv.name)
        pins = []
        if operator.pin_mode == "TOP":
            pins = upper_pins(points, faces, operator.pin_percent * .01)
            if operator.protect_details:
                detail = detail_vertices(points, faces, operator.detail_mm * .001)
                pins = sorted(set(pins).union(detail))
        elif operator.pin_mode == "GROUP":
            group = source.vertex_groups.get(operator.pin_group)
            if group is None:
                raise ValueError("请选择衣服上的固定顶点组")
            pinned = {remap[v.index] for v in mesh.vertices
                      if any(g.group == group.index and g.weight > .5 for g in v.groups)}
            pins = [i for i, vertex in enumerate(used) if vertex in pinned]
            if not pins:
                raise ValueError("所选衣料上没有该组权重大于 0.5 的顶点")
        if len(pins) == len(points):
            raise ValueError("所有点都已固定，请降低细节保护阈值、缩小上沿或改用顶点组")
        return panel, materials, pins
    finally:
        evaluated.to_mesh_clear()


def make_remainder(source, selected, garment):
    """Remove only converted faces on an independent copy, retaining armature and morphs."""
    remainder = source.copy()
    garment["nedo_remainder"] = remainder
    remainder.data = source.data.copy()
    remainder.name = source.name + " · 保留部分"
    remainder["nedo_remainder_of"] = source
    bm = bmesh.new()
    try:
        bm.from_mesh(remainder.data)
        discarded = [f for f in bm.faces if f.index in selected]
        bmesh.ops.delete(bm, geom=discarded, context="FACES")
        bm.to_mesh(remainder.data)
        remainder.data.update()
    finally:
        bm.free()
    garment.objects.link(remainder)
    return remainder


def discard_conversion(garment, source):
    objects = list(garment.objects)
    remainder = garment.get("nedo_remainder")
    if remainder and remainder not in objects:
        objects.append(remainder)
    for obj in objects:
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh != source.data and not mesh.users:
            bpy.data.meshes.remove(mesh)
    bpy.data.collections.remove(garment)


class KNCLA_OT_from_mesh(bpy.types.Operator):
    bl_idname = "kncloth.from_mesh"
    bl_label = "网格转布料"
    bl_description = "将 MMD 或普通衣服在烘焙起始帧的形状复制为 NeDO 衣片，保留原网格"
    bl_options = {"REGISTER", "UNDO"}

    scope: EnumProperty(name="转换范围", items=[
        ("ALL", "整个衣服物体", "将激活的网格作为一件衣服"),
        ("MATERIAL", "当前材质槽", "只提取当前材质槽的面"),
        ("SELECTED", "选中的面", "只提取编辑模式下选中的可见面"),
    ])
    fit_mode: EnumProperty(name="衣物类型", items=[
        ("AUTO", "自动判断", "绑定同一骨架、九成以上采样点距身体不超过 5 mm 时采用贴身模式"),
        ("FREE", "自由布料 · 裙摆 / 披风", "自由点只用 NeDO 求解，固定点可跟随身体表面"),
        ("TIGHT", "贴身 · 袜子 / 紧身衣", "固定点跟随原衣动画，每个子步限制自由点偏离原蒙皮的距离"),
    ])
    limit_mm: FloatProperty(name="蒙皮限位 (mm)", default=.5, min=.05, max=50., precision=2)
    protect_details: BoolProperty(name="保护细小三角面", default=True,
                                  description="将最小高度低于阈值的三角面加入固定点，避免高密度细节拉飞")
    detail_mm: FloatProperty(name="细节阈值 (mm)", default=1.2, min=.01, max=10., precision=2)
    pin_mode: EnumProperty(name="固定方式", items=[
        ("TOP", "自动固定上沿", "按每片连通区域的世界高度固定上部，适合裙摆和披风"),
        ("GROUP", "使用顶点组", "使用原网格顶点组中权重大于 0.5 的点"),
        ("NONE", "手动固定", "稍后在编辑模式中指定固定点"),
    ])
    pin_percent: FloatProperty(name="上沿高度 (%)", default=5, min=.1, max=50, precision=1)
    pin_group: StringProperty(name="顶点组", default=geometry.PIN_GROUP)
    weld_seams: BoolProperty(name="接合重合的 UV 缝", default=True,
                             description="让位置重合且方向相反的单对边界共用模拟点，保留分开的 UV")

    @classmethod
    def poll(cls, context):
        return (jobs.active_job() is None and context.mode in {"OBJECT", "EDIT_MESH"}
                and is_source(context.active_object))

    def invoke(self, context, event):
        if context.mode == "EDIT_MESH":
            self.scope = "SELECTED"
        if context.active_object.vertex_groups.get(geometry.PIN_GROUP):
            self.pin_mode = "GROUP"
        return context.window_manager.invoke_props_dialog(self, width=350)

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        scene = context.scene
        settings = scene.kn_cloth
        start = scene.frame_start if settings.use_scene_range else settings.frame_start
        layout.label(text=f"{obj.name} · 第 {start} 帧")
        layout.prop(self, "scope")
        if self.scope == "MATERIAL":
            layout.label(text=obj.active_material.name if obj.active_material else "空材质槽")
        layout.prop(self, "fit_mode")
        if self.fit_mode == "TIGHT":
            layout.prop(self, "limit_mm")
        layout.prop(self, "pin_mode")
        if self.pin_mode == "GROUP":
            layout.prop_search(self, "pin_group", obj, "vertex_groups")
        if self.pin_mode == "TOP":
            layout.prop(self, "pin_percent")
            layout.prop(self, "protect_details")
            if self.protect_details:
                layout.prop(self, "detail_mm")
        layout.prop(self, "weld_seams")
        body = auto_body(context, obj)
        if body:
            layout.label(text=f"身体网格 · {body.name}")
        elif self.scope != "ALL":
            layout.label(text="用保留部分碰撞，可在面板改选身体")
        else:
            layout.label(text="转换后请选择身体网格", icon="INFO")

    def execute(self, context):
        scene = context.scene
        source = context.active_object
        settings = scene.kn_cloth
        was_editing = context.mode == "EDIT_MESH"
        if was_editing and len(context.objects_in_mode) != 1:
            self.report({"ERROR"}, "请只编辑一个衣服网格")
            return {"CANCELLED"}
        if self.scope == "ALL" and source == settings.collider:
            self.report({"ERROR"}, "当前选中的是身体网格，请选衣服或提取其中的衣料面")
            return {"CANCELLED"}
        if any(c.get("nedo_mesh_source") == source for c in scene.collection.children_recursive):
            self.report({"ERROR"}, "该网格已经转换，请切回已有衣片，或先复制原物体再转换")
            return {"CANCELLED"}
        body = auto_body(context, source)
        previous = context.selected_objects[:]
        frame, subframe = scene.frame_current, scene.frame_subframe
        start = scene.frame_start if settings.use_scene_range else settings.frame_start
        garment = None
        hidden = source.hide_get()
        render_hidden = source.hide_render
        try:
            if was_editing:
                bpy.ops.object.mode_set(mode="OBJECT")
            selected = face_selection(source, self.scope)
            if selected is not None and not selected:
                raise ValueError("请先在编辑模式选面或选择有衣料的材质槽")
            if selected and len(selected) == len(source.data.polygons):
                selected = None
            if selected is None and source == settings.collider:
                raise ValueError("提取范围包含整个身体，请缩小选区")
            scene.frame_set(start)
            unit = geometry.scene_scale(scene)
            depsgraph = context.evaluated_depsgraph_get()
            panel, materials, pins = panel_data(source, depsgraph, unit, selected, self)
            garment, _ = geometry.import_panels(
                context, {"name": source.name + " · NeDO", "source": "blender-mesh", "panels": [panel]},
                existing_materials=materials,
            )
            cloth = garment.objects[0]
            garment["nedo_mesh_source"] = source
            garment["nedo_source_hidden"] = hidden
            garment["nedo_source_render_hidden"] = render_hidden
            garment["nedo_capture_frame"] = start
            garment["nedo_uv_name"] = panel.get("uv_name", "")
            if pins:
                cloth.vertex_groups.new(name=geometry.PIN_GROUP).add(pins, 1., "REPLACE")
            if selected is not None:
                remainder = make_remainder(source, selected, garment)
                if body is None:
                    body = remainder
            context.view_layer.update()
            tight = self.fit_mode == "TIGHT"
            rig = source.find_armature()
            if self.fit_mode == "AUTO" and body and rig and rig == body.find_armature():
                tight = close_fit(panel, body, context.evaluated_depsgraph_get(), unit)
            garment["nedo_source_indices"] = panel["source_indices"].astype(np.int32).tolist()
            garment["nedo_source_topology"] = json.dumps(panel["source_topology"])
            garment["nedo_limit_mm"] = float(self.limit_mm if tight else 0.)
            garment["nedo_tight_contacts"] = True
            garment["nedo_guard_skin"] = True
            garment.id_properties_ui("nedo_guard_skin").update(
                description="对比原衣与求解结果，只在相交减少时将局部布点退回蒙皮位置。增加烘焙时间",
            )
            garment.id_properties_ui("nedo_tight_contacts").update(
                description="仅本件贴身衣物使用限距网格、绕数人体接触和较小接触半径，手动半径仍优先",
            )
            garment.id_properties_ui("nedo_limit_mm").update(
                min=0., max=50., soft_max=5., precision=2,
                description="0 为自由布料。正值让固定点跟随原衣动画，每个子步限制自由点偏移，单位毫米",
            )
            geometry.snapshot_cloth(garment, unit)
            geometry.show_result(context.view_layer, garment, False)
            geometry.make_active(context, [cloth])
        except Exception as error:
            if garment is not None:
                discard_conversion(garment, source)
            source.hide_set(hidden)
            source.hide_render = render_hidden
            scene.frame_set(frame, subframe=subframe)
            geometry.make_active(context, previous)
            context.view_layer.objects.active = source
            if was_editing:
                bpy.ops.object.mode_set(mode="EDIT")
            self.report({"ERROR"}, f"转换失败 · {error}")
            return {"CANCELLED"}
        settings.active_garment = garment
        settings.collider = body
        if body:
            settings.without_collider = False
        if pins:
            settings.pin_surface = True
            settings.pin_anchor_bone = ""
        label = "贴身" if tight else "自由布料"
        settings.status = f"{label} · 第 {start} 帧 · {len(panel['vertices'])} 个布点 · 固定 {len(pins)} 点"
        self.report({"INFO"}, settings.status)
        return {"FINISHED"}


class KNCLA_OT_show_source(bpy.types.Operator):
    bl_idname = "kncloth.show_source"
    bl_label = "显示原网格"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        garment = context.scene.kn_cloth.active_garment
        return (context.mode == "OBJECT" and jobs.active_job() is None and geometry.is_garment(garment)
                and garment.get("nedo_mesh_source") is not None)

    def execute(self, context):
        garment = context.scene.kn_cloth.active_garment
        geometry.show_mesh_source(context.view_layer, garment, True)
        return {"FINISHED"}


classes = (KNCLA_OT_from_mesh, KNCLA_OT_show_source)
