"""NeDO side panel and the corresponding scriptable Blender operators."""

from pathlib import Path
import json
import time

import bmesh
import bpy
from bpy.props import (
    BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
    PointerProperty, StringProperty,
)
from bpy_extras.io_utils import ImportHelper
from mathutils import Euler, Matrix, Vector

from . import colliders, dressing, fit_validation, geometry, jobs, mesh_cloth


def garment_poll(_settings, collection):
    return geometry.is_garment(collection)


def collider_poll(_settings, obj):
    return colliders.is_collider(obj)


class KNCLA_Fabric(bpy.types.PropertyGroup):
    override_density: BoolProperty(name="自定面密度")
    density: FloatProperty(name="面密度（kg/m²）", default=0.2, min=0.000001, precision=3)
    override_bend: BoolProperty(name="自定弯曲刚度")
    edge_ke: FloatProperty(name="弯曲刚度", default=0.001, min=0, precision=6)
    directional_bend: BoolProperty(
        name="按纸样方向混合弯曲",
        description="按纸样 X/Y 轴使用 MD 的经纬和斜向弯曲比例，沿用面料的现有弯曲刚度",
    )


class KNCLA_Settings(bpy.types.PropertyGroup):
    active_garment: PointerProperty(name="当前衣物", type=bpy.types.Collection, poll=garment_poll)
    collider: PointerProperty(name="身体网格", type=bpy.types.Object, poll=collider_poll)
    extra_colliders: PointerProperty(
        name="附加碰撞集合", type=bpy.types.Collection,
        description="采样集合中的其他网格，例如与身体分开的头、颈或鞋。固定点和假缝仍随主身体网格运动",
    )
    seal_extra_colliders: BoolProperty(
        name="闭合附加皮肤",
        description="为分离的头颈焊接重合点，保留每个附加网格的最大连通表面，并封住边界",
    )
    without_collider: BoolProperty(name="无碰撞体预览", default=False)
    validate_initial_fit: BoolProperty(
        name="起始相交检查", default=True,
        description="烘焙前检查初始布层自相交及人体穿插。有相交时先返回摆衣阶段",
    )
    pin_anchor_bone: StringProperty(
        name="固定点跟随骨骼",
        description="NeDO Pin 顶点组随身体的此骨骼运动。留空时固定在世界坐标",
    )
    pin_surface: BoolProperty(
        name="固定点随身体表面",
        description="把 NeDO Pin 顶点绑定到初始姿态中最近的人体三角面",
    )
    tack_enabled: BoolProperty(name="人体假缝", description="让 NeDO Tack 顶点随人体表面移动")
    tack_stiffness: FloatProperty(name="假缝刚度", default=4.5, min=0.01, soft_max=30.0)
    tack_release: BoolProperty(name="按帧松开", default=True)
    tack_release_frame: IntProperty(
        name="完全松开帧", default=25, min=-1048574, max=1048574,
        description="假缝在这一帧强度归零，布料从当前姿态和速度继续求解",
    )
    tack_fade_frames: IntProperty(
        name="松开过渡帧数", default=6, min=0, soft_max=30,
        description="在完全松开帧之前平滑减弱假缝，0 表示在释放前最后一帧保持全强度",
    )
    facing: EnumProperty(
        name="身体朝向", default="NEG_Y",
        items=[("NEG_Y", "−Y", ""), ("POS_Y", "+Y", ""), ("POS_X", "+X", ""), ("NEG_X", "−X", "")],
    )
    use_scene_range: BoolProperty(name="使用场景起止帧", default=False)
    frame_start: IntProperty(name="起始帧", default=1, min=-1048574, max=1048574)
    frame_end: IntProperty(name="结束帧", default=48, min=-1048574, max=1048574)
    substeps: IntProperty(name="每帧子步", default=10, min=1, soft_max=60, max=120)
    iterations: IntProperty(name="每子步迭代", default=12, min=1, soft_max=50, max=200)
    keyframed_iterations: BoolProperty(
        name="使用迭代数关键帧",
        description="按整数帧读取每子步迭代数，允许在动作的局部时段加密求解",
        default=False,
    )
    limit_extra_updates: BoolProperty(
        name="限制局部额外迭代更新",
        description="基础迭代之后，按 NeDO Extra Update Mask 的权重减弱衣片位置更新，接触约束继续参与求解",
    )
    extra_update_base: IntProperty(
        name="基础迭代数", default=8, min=1, max=200,
        description="在此次数之后才减弱顶点的位置更新",
    )
    fit_contacts: BoolProperty(
        name="试穿碰撞参数",
        description="使用较强阻尼、4.5 mm 身体接触距离及较短的碰撞搜索半径",
    )
    mesh_contacts: BoolProperty(
        name="限距网格接触",
        description="适用于已摆好衣片的变形人体 Mesh，使用 35 mm 局部接触搜索与较强阻尼",
    )
    body_sample_segments: IntProperty(
        name="每帧人体采样分段", default=1, min=1, max=120, soft_max=16,
        description="增加骨骼和碰撞网格的实际子帧采样。1 只采整数帧，等于每帧子步数时采样每个子步",
    )
    local_substeps: BoolProperty(
        name="指定帧段加密子步",
        description="到达指定帧段的每一帧时，子步数加倍，每一子步使用真实蒙皮网格",
    )
    local_substeps_start: IntProperty(name="起始帧", default=1, min=-1048574, max=1048574)
    local_substeps_end: IntProperty(name="结束帧", default=2, min=-1048574, max=1048574)
    local_substeps_extra_ranges: StringProperty(
        name="其他加密帧段",
        description="用逗号隔开含首尾的 Blender 帧段，如 557-566, 668-675。留空时只使用上方帧段",
    )
    sewing_bend: BoolProperty(
        name="外边缝线弯折",
        description="为所选 MD 缝线组的两侧外边添加弯折约束，以起始摆衣角度为目标",
    )
    sewing_bend_groups: StringProperty(
        name="MD 缝线组号",
        description="输入从 1 开始的源 MD 缝线组号，以逗号分隔。留空时使用可配对的外边缝线组",
    )
    sewing_bend_coefficient: FloatProperty(
        name="弯折系数", default=0.0012, min=0.00001, soft_max=0.01, max=0.1, precision=5,
    )
    sewing_bend_start: IntProperty(name="起始帧", default=1, min=-1048574, max=1048574)
    sewing_bend_end: IntProperty(name="结束帧", default=1048574, min=-1048574, max=1048574)
    winding_body_contacts: BoolProperty(
        name="绕数人体接触",
        description="通过人体网格的绕数判定内外，适用于交臂等蒙皮网格重叠的动作",
    )
    body_exposed_contacts: BoolProperty(
        name="避开被遮挡的人体接触面",
        description="对 NeDO Exposed Contact 组内权重大于 0.5 的布点搜索暴露的人体三角面，适合腿部网格互相穿入的动作",
    )
    body_guided_contacts: BoolProperty(
        name="同侧接触方向",
        description="读取衣片点属性 NeDO Contact Direction 中的世界空间方向，帮助穿入交叠人体的布点逐步回到同侧",
    )
    body_guide_start: IntProperty(name="起始帧", default=1, min=-1048574, max=1048574)
    body_guide_end: IntProperty(name="结束帧", default=2, min=-1048574, max=1048574)
    body_guide_extra_mm: FloatProperty(
        name="额外搜索距离（mm）", default=12., min=.1, max=35., precision=1,
    )
    edge_skin_contacts: BoolProperty(
        name="布边人体接触",
        description="读取 NeDO Edge Contact 顶点组，在组内衣片的布边中点补查真实人体接触。可插入关键帧",
    )
    body_motion_margin_mm: FloatProperty(
        name="人体运动接触补偿上限（mm）", min=0.0, max=10.0, precision=1,
        description="人体表面向衣物推进时，按这一子步的法向位移增加接触间距。0 关闭",
    )
    body_motion_group_only: BoolProperty(
        name="限 NeDO Motion Contact 顶点组",
        description="仅对标记组内权重大于 0.5 的衣片顶点使用人体运动补偿",
    )
    custom_damping: BoolProperty(name="自定速度阻尼")
    damping_rate: FloatProperty(
        name="速度阻尼（1/s）", default=24.0, min=0.0, soft_max=80.0, precision=1,
        description="数值越高，布料动作衰减越快",
    )
    local_clearance_mm: FloatProperty(
        name="局部接触间距（mm）", default=4.5, min=0.0, max=18.0, precision=1,
        description="为 NeDO Clearance 顶点组设置人体接触间距下限，在每个子步中求解。0 关闭",
    )
    weighted_local_clearance: BoolProperty(
        name="按顶点组权重混合接触间距",
        description="NeDO Clearance 权重从 0 到 1 对应人体接触距离到局部接触间距",
    )
    custom_contact_radii: BoolProperty(
        name="自定碰撞距离",
        description="分别设置 NeDO 的接触生效距离，初始值参考 MD 的默认皮肤偏移和布料单面厚度",
    )
    body_contact_mm: FloatProperty(name="人体接触距离（mm）", default=4.5, min=0.1, max=18.0, precision=1)
    cloth_contact_mm: FloatProperty(name="布层接触距离（mm）", default=3.0, min=0.1, max=18.0, precision=1)
    half_frame_cache: BoolProperty(
        name="保留半帧布形",
        description="在原帧之间保存已有的 NeDO 子步布形。保留场景帧率和整数帧结果，缓存约增至两倍",
        default=False,
    )
    cache_directory: StringProperty(name="缓存目录", subtype="DIR_PATH", default="//nedo_cache",
                                    options={"PATH_SUPPORTS_BLEND_RELATIVE"})
    show_runtime: BoolProperty(name="运行环境", default=False)
    show_placement: BoolProperty(name="摆位与局部试穿", default=False)
    show_attachment: BoolProperty(name="固定与假缝", default=False)
    show_advanced: BoolProperty(name="高级求解参数", default=False)
    fit_preview_frames: IntProperty(name="试穿帧数", default=24, min=2, soft_max=48, max=120)
    custom_fabric: BoolProperty(name="自定物理参数", default=False)
    use_panel_fabrics: BoolProperty(
        name="按衣片面料使用面密度和弯曲刚度",
        description="采用导入的 MD 面密度与材质上设置的弯曲刚度，缺省值取整件衣物的求解设置",
    )
    use_weighted_fabric: BoolProperty(
        name="按权重混合局部面料",
        description="按 NeDO Fabric Blend 顶点组，将面密度和弯曲刚度从当前衣片值混合到指定面料",
    )
    weighted_fabric: PointerProperty(name="局部目标面料", type=bpy.types.Material)
    density: FloatProperty(name="面密度（kg/m²）", default=0.2, min=0.000001)
    tri_ke: FloatProperty(name="面内拉伸", default=10.0, min=0)
    tri_ka: FloatProperty(name="面积刚度", default=20.0, min=0)
    edge_ke: FloatProperty(name="弯曲刚度", default=0.001, min=0, precision=5)
    friction: FloatProperty(name="布料与人体摩擦", default=0.6, min=0)
    separate_cloth_friction: BoolProperty(name="单独设置布层摩擦")
    cloth_friction: FloatProperty(name="布层间摩擦", default=0.16, min=0)
    stitch_stiffness: FloatProperty(name="缝线刚度", default=10.0, min=0)
    status: StringProperty(options={"SKIP_SAVE"})
    log_path: StringProperty(options={"SKIP_SAVE"}, subtype="FILE_PATH")
    last_input: StringProperty(name="上次导出", options={"SKIP_SAVE"}, subtype="FILE_PATH")


def selected_panels(context, all_panels=False):
    garment = context.scene.kn_cloth.active_garment
    if not geometry.is_garment(garment):
        raise ValueError("请先选择 NeDO 衣物")
    objects = garment.objects if all_panels else context.selected_objects
    panels = [obj for obj in objects if geometry.is_panel(obj, garment)]
    if not panels:
        raise ValueError("请选择当前衣物中的一片或多片衣片")
    return panels


class KNCLA_OT_panel_fabric(bpy.types.Operator):
    bl_idname = "kncloth.panel_fabric"
    bl_label = "分配衣片物性预设"
    bl_description = "只影响选中的衣片，保留材质外观"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(
        name="物性预设", default="SOFT_SKIRT",
        items=[("INHERIT", "恢复原物性", "沿用全衣或面料已有参数")] + [
            (key, label, f"面密度 {density:g} kg/m²，弯曲刚度 {bend:g}" if density >= 0
             else f"沿用面密度，弯曲刚度 {bend:g}")
            for key, (label, density, bend) in geometry.FABRIC_PRESETS.items()
        ],
    )

    @classmethod
    def poll(cls, context):
        garment = context.scene.kn_cloth.active_garment
        return (context.mode == "OBJECT" and jobs.active_job() is None
                and any(geometry.is_panel(obj, garment) for obj in context.selected_objects))

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        try:
            panels = selected_panels(context)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        for panel in panels:
            if self.preset == "INHERIT":
                if geometry.PANEL_FABRIC in panel:
                    del panel[geometry.PANEL_FABRIC]
            else:
                panel[geometry.PANEL_FABRIC] = self.preset
        self.report({"INFO"}, f"已更新 {len(panels)} 片的物性")
        return {"FINISHED"}


def select_crossing_faces(context, garment, indices):
    """Pick exactly the editable triangles used to build the solver snapshot."""
    geometry.show_result(context.view_layer, garment, False)
    panels = sorted((o for o in garment.objects if geometry.is_panel(o, garment)),
                    key=lambda o: o[geometry.PANEL_INDEX])
    offset = 0
    selections = {}
    for obj in panels:
        count = len(obj.data.polygons)
        local = [i for i in range(count) if offset + i in indices]
        if local:
            selections[obj] = local
        offset += count
    if not selections:
        raise ValueError("未找到相交的三角面")
    geometry.make_active(context, list(selections))
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="FACE")
    bpy.ops.mesh.select_all(action="DESELECT")
    for obj, local in selections.items():
        bm = bmesh.from_edit_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        for index in local:
            face = bm.faces[index]
            face.hide_set(False)
            face.select_set(True)
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)


class KNCLA_OT_check_initial_fit(bpy.types.Operator):
    bl_idname = "kncloth.check_initial_fit"
    bl_label = "检查起始穿衣"
    bl_description = "检测起始帧布层和人体的三角面相交，可直接进入编辑模式选中问题衣片面"
    bl_options = {"REGISTER", "UNDO"}

    locate: BoolProperty(name="定位相交面", default=False, options={"SKIP_SAVE"})
    cached: BoolProperty(name="检查当前缓存帧", default=False, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return (context.mode == "OBJECT" and jobs.active_job() is None
                and geometry.is_garment(context.scene.kn_cloth.active_garment))

    def execute(self, context):
        scene = context.scene
        settings = scene.kn_cloth
        old_frame, old_subframe = scene.frame_current, scene.frame_subframe
        start = scene.frame_start if settings.use_scene_range else settings.frame_start
        located = False
        selected = set()

        def check(points, faces, body=None, body_faces=None):
            count = 0
            for pairs in fit_validation.crossing_pairs(points, faces, body, body_faces):
                count += len(pairs)
                if self.locate and not self.cached:
                    selected.update((pairs.ravel() if body is None else pairs[:, 0]).tolist())
            return count

        try:
            unit = geometry.scene_scale(scene)
            if self.cached:
                result = settings.active_garment.get("nedo_result")
                mod = result.modifiers.get("NeDO MDD") if result else None
                if not mod or not mod.show_viewport or not result.visible_get():
                    raise ValueError("请先点击「看缓存」，确保模拟网格可见")
                if not Path(bpy.path.abspath(mod.filepath)).is_file():
                    raise ValueError("找不到当前 MDD 缓存，请核对缓存路径")
                start = old_frame + old_subframe
                sample = start * mod.frame_scale - mod.frame_start
                final = (result["nedo_frames"] - 1) * result.get("nedo_cache_samples_per_frame", 1)
                if mod.play_mode != "SCENE" or mod.time_mode != "FRAME" or not 0 <= sample <= final:
                    raise ValueError("请把时间轴移到烘焙帧段内并使用场景帧播放")
                points, faces, _ = geometry.collider_sample(result, context.evaluated_depsgraph_get(), unit)
            else:
                scene.frame_set(start)
                arrays = geometry.snapshot_cloth(settings.active_garment, unit).arrays
                points, faces = arrays["positions"], arrays["faces"]
            self_count = check(points, faces)
            collider = settings.collider if not settings.without_collider else None
            label = "缓存" if self.cached else "起始"
            message = f"{label}第 {start:g} 帧 · 布层相交 {self_count} 对"
            body_count = 0
            if collider is not None:
                sampler = colliders.ColliderSampler(settings, context.view_layer, unit)
                body, _primary = sampler.sample(context.evaluated_depsgraph_get())
                body_count = check(points, faces, body, sampler.faces)
                message += f" · {len(sampler.objects)} 个碰撞网格相交 {body_count} 对"
            if selected:
                select_crossing_faces(context, settings.active_garment, selected)
                located = True
                message += f" · 已选中 {len(selected)} 个衣料面"
            settings.status = message
            self.report({"WARNING"} if self_count or body_count else {"INFO"}, message)
            return {"FINISHED"}
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        finally:
            if not located and not self.cached:
                scene.frame_set(old_frame, subframe=old_subframe)


class KNCLA_OT_tack_points(bpy.types.Operator):
    bl_idname = "kncloth.tack_points"
    bl_label = "设置人体假缝点"
    bl_description = "把选中的衣片顶点加入或移出人体假缝组"
    bl_options = {"REGISTER", "UNDO"}

    remove: BoolProperty(default=False, options={"HIDDEN"})
    permanent: BoolProperty(default=False, options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        settings = context.scene.kn_cloth
        return (context.mode == "EDIT_MESH" and jobs.active_job() is None and geometry.is_garment(settings.active_garment)
                and geometry.is_panel(context.edit_object, settings.active_garment))

    def execute(self, context):
        import bmesh

        settings = context.scene.kn_cloth
        group_name = geometry.PIN_GROUP if self.permanent else geometry.TACK_GROUP
        other_name = geometry.TACK_GROUP if self.permanent else geometry.PIN_GROUP
        count = 0
        for panel in context.objects_in_mode_unique_data:
            if not geometry.is_panel(panel, settings.active_garment):
                continue
            mesh = bmesh.from_edit_mesh(panel.data)
            mesh.verts.index_update()
            selected = [vertex.index for vertex in mesh.verts if vertex.select and not vertex.hide]
            if not selected:
                continue
            group = panel.vertex_groups.get(group_name)
            other = panel.vertex_groups.get(other_name)
            if self.remove and group is None:
                continue
            if group is None:
                group = panel.vertex_groups.new(name=group_name)
            mesh = bmesh.from_edit_mesh(panel.data)
            weights = mesh.verts.layers.deform.verify()
            mesh.verts.ensure_lookup_table()
            for index in selected:
                vertex = mesh.verts[index]
                if self.remove:
                    if group.index not in vertex[weights]:
                        continue
                    del vertex[weights][group.index]
                else:
                    if other and other.index in vertex[weights]:
                        del vertex[weights][other.index]
                    vertex[weights][group.index] = 1.0
                count += 1
            bmesh.update_edit_mesh(panel.data, loop_triangles=False, destructive=False)
        if not count:
            self.report({"WARNING"}, "请先选中要修改的衣片顶点")
            return {"CANCELLED"}
        if self.permanent and not self.remove and not settings.pin_anchor_bone:
            settings.pin_surface = True
        elif not self.permanent and not self.remove:
            settings.tack_enabled = True
        self.report({"INFO"}, f"已更新 {count} 个{'固定点' if self.permanent else '人体假缝点'}")
        return {"FINISHED"}


class KNCLA_OT_cloth_tack(bpy.types.Operator):
    bl_idname = "kncloth.cloth_tack"
    bl_label = "布对布假缝"
    bl_description = "使用缝线刚度缀合选中的两个衣片顶点"
    bl_options = {"REGISTER", "UNDO"}

    remove: BoolProperty(default=False, options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        garment = context.scene.kn_cloth.active_garment
        return (context.mode == "EDIT_MESH" and geometry.is_garment(garment)
                and geometry.is_panel(context.edit_object, garment))

    def execute(self, context):
        import bmesh

        garment = context.scene.kn_cloth.active_garment
        endpoints = []
        for panel in context.objects_in_mode_unique_data:
            if geometry.is_panel(panel, garment):
                mesh = bmesh.from_edit_mesh(panel.data)
                mesh.verts.index_update()
                endpoints.extend((panel[geometry.PANEL_INDEX], vertex.index)
                                 for vertex in mesh.verts if vertex.select and not vertex.hide)
        if len(endpoints) != 2:
            self.report({"WARNING"}, "请选择正好两个衣片顶点")
            return {"CANCELLED"}
        pair = tuple(sorted(endpoints))
        tacks = [tuple(sorted(map(tuple, endpoints))) for endpoints in
                 json.loads(garment.get(geometry.CLOTH_TACKS, "[]"))]
        if self.remove:
            if pair not in tacks:
                self.report({"INFO"}, "所选两点没有布对布假缝")
                return {"CANCELLED"}
            tacks.remove(pair)
        else:
            seams = {tuple(sorted(map(tuple, endpoints))) for endpoints in json.loads(garment["nedo_stitches"])}
            if pair in tacks or pair in seams:
                self.report({"INFO"}, "所选两点已缀合")
                return {"CANCELLED"}
            tacks.append(pair)
        garment[geometry.CLOTH_TACKS] = json.dumps(tacks)
        return {"FINISHED"}


class KNCLA_OT_import_garment(bpy.types.Operator, ImportHelper):
    bl_idname = "kncloth.import_garment"
    bl_label = "导入 MD 衣物"
    bl_description = "导入 Marvelous Designer 服装项目或 OBJ 衣片"
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(default="*.zprj;*.zpac;*.pac;*.obj", options={"HIDDEN"})
    obj_scale: FloatProperty(
        name="OBJ 单位换算", description="每个 OBJ 单位对应的米数。0.01 为厘米，0.001 为毫米，1 为米",
        default=0.01, min=0.000001, precision=5,
    )

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        from .md_import import load_garment

        try:
            garment = load_garment(bpy.path.abspath(self.filepath), obj_scale=self.obj_scale)
            collection, warnings = geometry.import_panels(context, garment)
        except (OSError, ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        settings = context.scene.kn_cloth
        settings.active_garment = collection
        status = f"{collection.name} · {len(garment['panels'])} 片 · {len(garment.get('stitches', []))} 对缝线端点"
        settings.status = f"{status} · {warnings[0]}" if warnings else status
        for warning in warnings:
            print(f"NeDO import · {warning}")
        self.report({"WARNING"} if warnings else {"INFO"}, settings.status)
        return {"FINISHED"}


class KNCLA_OT_select_panels(bpy.types.Operator):
    bl_idname = "kncloth.select_panels"
    bl_label = "选择全部衣片"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            panels = selected_panels(context, all_panels=True)
            garment = context.scene.kn_cloth.active_garment
            geometry.show_result(context.view_layer, garment, False)
            geometry.make_active(context, panels)
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class KNCLA_OT_transform_panels(bpy.types.Operator):
    bl_idname = "kncloth.transform_panels"
    bl_label = "平移或旋转衣片"
    bl_description = "按世界轴摆放选中衣片，旋转中心取所选衣片的中心"
    bl_options = {"REGISTER", "UNDO"}

    offset: FloatVectorProperty(name="世界平移", size=3, subtype="TRANSLATION", unit="LENGTH")
    rotation: FloatVectorProperty(name="世界旋转", size=3, subtype="EULER", unit="ROTATION")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        try:
            panels = selected_panels(context)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        center = sum((obj.matrix_world.translation for obj in panels), Vector((0, 0, 0))) / len(panels)
        rotation = Euler(self.rotation).to_matrix().to_4x4()
        transform = Matrix.Translation(center + Vector(self.offset)) @ rotation @ Matrix.Translation(-center)
        for obj in panels:
            obj.matrix_world = transform @ obj.matrix_world
        return {"FINISHED"}


class KNCLA_OT_place_panels(bpy.types.Operator):
    bl_idname = "kncloth.place_panels"
    bl_label = "按身体摆位"
    bl_description = "以当前帧的身体包围盒定位选中衣片，保留相对位置和姿态"
    bl_options = {"REGISTER", "UNDO"}

    anchor: EnumProperty(
        name="身体区域", default="FRONT_CHEST",
        items=[("FRONT_CHEST", "前胸", ""), ("BACK_CHEST", "后背", ""),
               ("FRONT_WAIST", "前腰", ""), ("BACK_WAIST", "后腰", ""),
               ("FRONT_LEGS", "腿前", ""), ("BACK_LEGS", "腿后", ""),
               ("LEFT_ARM", "左臂", ""), ("RIGHT_ARM", "右臂", ""),
               ("LEFT_SHOULDER", "左肩", ""), ("RIGHT_SHOULDER", "右肩", "")],
    )
    clearance: FloatProperty(name="离体距离（米）", default=0.03, min=0, soft_max=0.2, precision=3)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        settings = context.scene.kn_cloth
        try:
            panels = selected_panels(context)
            if settings.collider is None:
                raise ValueError("请先选择身体网格")
            depsgraph = context.evaluated_depsgraph_get()
            unit = geometry.scene_scale(context.scene)
            vertices, _, _ = geometry.collider_sample(settings.collider, depsgraph, unit)
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        forward = Vector({
            "NEG_Y": (0, -1, 0), "POS_Y": (0, 1, 0), "NEG_X": (-1, 0, 0), "POS_X": (1, 0, 0),
        }[settings.facing])
        left = Vector((0, 0, 1)).cross(forward)
        region, part = self.anchor.split("_")
        height_fraction = {"CHEST": 0.73, "WAIST": 0.53, "LEGS": 0.30, "ARM": 0.73, "SHOULDER": 0.82}[part]
        lower, upper = map(Vector, (vertices.min(axis=0), vertices.max(axis=0)))
        height = lower.z + height_fraction * (upper.z - lower.z)
        band = vertices[abs(vertices[:, 2] - height) < 0.055 * (upper.z - lower.z)]
        if len(band):
            lower, upper = map(Vector, (band.min(axis=0), band.max(axis=0)))
        target = (lower + upper) * 0.5
        target.z = height
        outward = {"FRONT": forward, "BACK": -forward, "LEFT": left, "RIGHT": -left}[region]
        if part == "SHOULDER":
            target += outward * (0.27 * abs((upper - lower).dot(left)))
            target += Vector((0, 0, self.clearance))
        else:
            target += outward * (0.5 * abs((upper - lower).dot(outward)) + self.clearance)
        center = sum((obj.matrix_world.translation for obj in panels), Vector((0, 0, 0))) / len(panels)
        delta = target / unit - center
        for obj in panels:
            matrix = obj.matrix_world.copy()
            matrix.translation += delta
            obj.matrix_world = matrix
        return {"FINISHED"}


class KNCLA_OT_arrangement(bpy.types.Operator):
    bl_idname = "kncloth.arrangement"
    bl_label = "保存或恢复摆位"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(items=[("SAVE", "记录摆位", ""), ("RESET", "恢复摆位", "")])
    all_panels: BoolProperty(name="操作全部衣片", default=False)

    def execute(self, context):
        try:
            panels = selected_panels(context, all_panels=self.all_panels)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        for obj in panels:
            if self.action == "SAVE":
                geometry.remember_arrangement(obj, obj.matrix_world)
            else:
                geometry.recall_arrangement(obj)
        return {"FINISHED"}


class KNCLA_OT_show(bpy.types.Operator):
    bl_idname = "kncloth.show"
    bl_label = "切换衣片与缓存"
    bl_options = {"REGISTER", "UNDO"}

    result: BoolProperty(name="显示模拟网格", default=False)

    def execute(self, context):
        garment = context.scene.kn_cloth.active_garment
        if not geometry.is_garment(garment):
            return {"CANCELLED"}
        try:
            geometry.show_result(context.view_layer, garment, self.result)
        except (RuntimeError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


def get_vmd_target(context):
    collider = context.scene.kn_cloth.collider
    if collider is not None:
        candidate = collider
        armature = collider.find_armature()
        while candidate:
            if getattr(candidate, "mmd_type", None) == "ROOT":
                return candidate
            candidate = candidate.parent
        if armature is not None:
            candidate = armature.parent
            while candidate:
                if getattr(candidate, "mmd_type", None) == "ROOT":
                    return candidate
                candidate = candidate.parent
            return armature
    target = context.active_object
    if target is not None and (target.type == "ARMATURE" or getattr(target, "mmd_type", None) == "ROOT"):
        return target
    raise ValueError("VMD 导入需要角色的 MMD 根对象或骨架，请先指定身体网格或选择骨架")



class KNCLA_OT_restore_md_paper(bpy.types.Operator, ImportHelper):
    bl_idname = "kncloth.restore_md_paper"
    bl_label = "读取同源 MD 纸样"
    bl_description = "为已摆好的衣片补录原始纸样坐标，用于按纸样轴混合弯曲刚度"
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(default="*.zprj;*.zpac;*.pac", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and geometry.is_garment(context.scene.kn_cloth.active_garment)

    def execute(self, context):
        from .md_import import load_garment

        try:
            source = load_garment(bpy.path.abspath(self.filepath))
            count = geometry.restore_md_paper(context.scene.kn_cloth.active_garment, source)
        except (OSError, ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"已读取 {count} 片原始 MD 纸样")
        return {"FINISHED"}


class KNCLA_OT_import_motion(bpy.types.Operator, ImportHelper):
    bl_idname = "kncloth.import_motion"
    bl_label = "导入动作"
    bl_description = "导入 FBX/BVH 自带骨架，或通过 MMD Tools 将 VMD 应用到角色"
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(default="*.fbx;*.bvh;*.vmd", options={"HIDDEN"})
    bvh_scale: FloatProperty(name="BVH 导入缩放", default=1.0, min=0.000001, precision=4)
    vmd_scale: FloatProperty(name="VMD 导入缩放", default=0.08, min=0.000001, precision=4)
    vmd_update_scene: BoolProperty(name="按 VMD 设置场景帧范围与 30 fps", default=True)
    vmd_fit_frames: IntProperty(
        name="VMD 穿衣过渡帧数", default=0, min=0, soft_max=120,
        description="从第 1 帧当前穿衣姿态过渡到 VMD 首姿，30 帧时动作从第 31 帧开始",
    )


    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        path = bpy.path.abspath(self.filepath)
        suffix = Path(path).suffix.lower()
        try:
            if suffix == ".fbx":
                result = bpy.ops.wm.fbx_import(filepath=path)
                message = "已导入 FBX 本身的对象和动画，请选取由该动画驱动的身体网格"
            elif suffix == ".bvh":
                result = bpy.ops.import_anim.bvh(filepath=path, target="ARMATURE", global_scale=self.bvh_scale)
                message = "已导入 BVH 骨架和动作，请选取随骨架变形的身体网格"
            elif suffix == ".vmd":
                target = get_vmd_target(context)
                operator = bpy.ops.mmd_tools.import_vmd
                try:
                    operator.get_rna_type()
                except (RuntimeError, KeyError) as error:
                    raise ValueError("导入 VMD 需要启用 MMD Tools") from error
                options = {}
                scene = context.scene
                frame_before = scene.frame_current, scene.frame_subframe
                if self.vmd_fit_frames:
                    armature = target if target.type == "ARMATURE" else next(
                        (obj for obj in target.children if obj.type == "ARMATURE"), None,
                    )
                    if armature is None:
                        raise ValueError("穿衣过渡需要可用的角色骨架")
                    animation = armature.animation_data
                    if animation and (animation.action or any(
                        not track.mute and any(not strip.mute for strip in track.strips)
                        for track in animation.nla_tracks
                    )):
                        raise ValueError("穿衣过渡从角色的静置姿态开始，请先停用骨架动作，或把过渡帧数设为 0")
                    options["margin"] = self.vmd_fit_frames
                    scene.frame_set(1)
                try:
                    with context.temp_override(active_object=target, object=target, selected_objects=[target]):
                        result = operator(filepath=path, scale=self.vmd_scale, use_nla=True, rename_bones=False,
                                          create_new_action=False, update_scene_settings=self.vmd_update_scene,
                                          **options)
                except (ValueError, RuntimeError, AttributeError, TypeError):
                    if self.vmd_fit_frames:
                        scene.frame_set(frame_before[0], subframe=frame_before[1])
                    raise
                if "FINISHED" not in result and self.vmd_fit_frames:
                    scene.frame_set(frame_before[0], subframe=frame_before[1])
                message = f"已将 VMD 导入 {target.name} 的 NLA"
                if self.vmd_fit_frames:
                    message += f" · 穿衣姿态到动作首姿：第 1–{self.vmd_fit_frames + 1} 帧"
            else:
                raise ValueError("动画格式须为 FBX、BVH 或 VMD")
            if "FINISHED" not in result:
                raise ValueError("动画导入器未完成导入")
        except (ValueError, RuntimeError, AttributeError, TypeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        context.scene.kn_cloth.status = message
        self.report({"INFO"}, message)
        return {"FINISHED"}


class RunWorker:
    kind = ""

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and jobs.active_job() is None

    def start(self, context):
        self._job = jobs.start_job(context, self.kind)
        self._job.settings.status = self._job.message
        self._job.settings.log_path = ""

    def advance(self, context):
        job = self._job
        if job.finished:
            return {"CANCELLED"}
        try:
            status = job.advance(context)
        except Exception as error:
            log = str(job.log_path) if job.kind != "check" and job.log_path and job.log_path.is_file() else ""
            job.settings.log_path = log
            job.settings.status = str(error)
            job.close()
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        job.settings.status = job.message
        if status != "RUNNING_MODAL":
            if job.kind != "check" and job.log_path and job.log_path.is_file():
                job.settings.log_path = str(job.log_path)
            job.close()
            if status == "FINISHED":
                self.report({"INFO"}, job.message)
        return {status}

    def invoke(self, context, event):
        if context.window is None:
            return self.execute(context)
        try:
            self.start(context)
            interval = jobs.POSE_TIMER_INTERVAL if self.kind != "check" else jobs.WORKER_TIMER_INTERVAL
            self._job.set_poll_interval(interval)
            context.window_manager.modal_handler_add(self)
        except (OSError, ValueError, RuntimeError) as error:
            jobs.stop_active_job()
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            self.start(context)
        except (OSError, ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        while True:
            result = self.advance(context)
            if result != {"RUNNING_MODAL"}:
                return result
            if self._job.phase == "worker":
                time.sleep(0.1)

    def modal(self, context, event):
        if event.type == "ESC":
            self._job.cancel_requested = True
        elif event.type != "TIMER":
            return {"PASS_THROUGH"}
        result = self.advance(context)
        if context.area is not None:
            context.area.tag_redraw()
        return result

    def cancel(self, context):
        if hasattr(self, "_job"):
            self._job.close()


class KNCLA_OT_solve(RunWorker, bpy.types.Operator):
    bl_idname = "kncloth.solve"
    bl_label = "运行 NeDO 并烘焙"
    bl_description = "采样动画碰撞网格，使用所选后端模拟，并生成 MDD 缓存"
    kind = "solve"


class KNCLA_OT_export_input(RunWorker, bpy.types.Operator):
    bl_idname = "kncloth.export_input"
    bl_label = "导出求解输入 · NPZ"
    bl_description = "按当前烘焙设置采样衣片、碰撞动画和固定点，写入缓存目录，供 NeDO 网页调参。仅在本地运行"
    kind = "export"


class KNCLA_OT_fit(RunWorker, bpy.types.Operator):
    bl_idname = "kncloth.fit"
    bl_label = "冻结其他衣片并试穿"
    bl_description = "固定人体在当前帧，仅让选中衣片参与局部松弛，未选衣片保持布层碰撞"
    kind = "fit"

    @classmethod
    def poll(cls, context):
        settings = context.scene.kn_cloth
        return (super().poll(context) and settings.collider is not None and not settings.without_collider
                and any(geometry.is_panel(obj, settings.active_garment) for obj in context.selected_objects))


class KNCLA_OT_check_runtime(RunWorker, bpy.types.Operator):
    bl_idname = "kncloth.check_runtime"
    bl_label = "检查求解环境"
    kind = "check"


class KNCLA_OT_cancel(bpy.types.Operator):
    bl_idname = "kncloth.cancel"
    bl_label = "取消当前任务"

    @classmethod
    def poll(cls, context):
        return jobs.active_job() is not None

    def execute(self, context):
        jobs.active_job().cancel_requested = True
        return {"FINISHED"}


class KNCLA_OT_use_body(bpy.types.Operator):
    bl_idname = "kncloth.use_body"
    bl_label = "用选中网格作身体"
    bl_description = "使用激活的网格进行身体碰撞和表面固定"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        garment = context.scene.kn_cloth.active_garment
        return (jobs.active_job() is None and context.mode == "OBJECT" and obj is not None
                and obj.select_get() and colliders.is_collider(obj)
                and (not garment or obj != garment.get("nedo_mesh_source")))

    def execute(self, context):
        settings = context.scene.kn_cloth
        settings.collider = context.active_object
        settings.without_collider = False
        settings.status = f"身体网格 · {settings.collider.name}"
        return {"FINISHED"}


class KNCLA_OT_short_range(bpy.types.Operator):
    bl_idname = "kncloth.short_range"
    bl_label = "先试 2 秒"
    bl_description = "从已设起始帧开始，按场景帧率设置约两秒的烘焙范围，保留场景时间轴"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        settings = scene.kn_cloth
        start = scene.frame_start if settings.use_scene_range else settings.frame_start
        count = max(2, round(2 * scene.render.fps / scene.render.fps_base))
        end = min(1048574, start + count - 1)
        if end <= start:
            self.report({"ERROR"}, "请将起始帧提前至少一帧")
            return {"CANCELLED"}
        settings.use_scene_range = False
        settings.frame_start, settings.frame_end = start, end
        settings.status = f"短测范围 · {start}–{end} 帧"
        return {"FINISHED"}


def section(layout, settings, name):
    box = layout.box()
    expanded = getattr(settings, name)
    box.prop(settings, name, emboss=False, icon="TRIA_DOWN" if expanded else "TRIA_RIGHT")
    return box if expanded else None


class KNCLA_PT_cloth(bpy.types.Panel):
    bl_label = "NeDO · 布料烘焙"
    bl_idname = "KNCLA_PT_cloth"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Kimodo + NeDO"
    bl_order = 30

    def draw(self, context):
        settings = context.scene.kn_cloth
        layout = self.layout
        layout.operator_context = "INVOKE_DEFAULT"
        setup = layout.column()
        job = jobs.active_job()
        setup.enabled = job is None

        garment = settings.active_garment
        clothes = setup.box()
        row = clothes.row(align=True)
        row.operator("kncloth.import_garment", text="导入 MD", icon="IMPORT")
        row.operator("kncloth.from_mesh", icon="MESH_DATA")
        if not geometry.is_garment(garment):
            clothes.label(text="选衣服物体或进入编辑模式选面", icon="INFO")
        clothes.prop(settings, "active_garment")
        if geometry.is_garment(garment):
            row = clothes.row(align=True)
            row.enabled = context.mode == "OBJECT"
            if garment.get("nedo_mesh_source") is not None:
                row.operator("kncloth.show_source", text="原网格")
            row.operator("kncloth.select_panels", text="选回衣片", icon="RESTRICT_SELECT_OFF")
            if garment.get("nedo_result") is not None:
                row.operator("kncloth.show", text="看缓存").result = True
            if "nedo_capture_frame" in garment:
                clothes.label(text=f"取形帧 {garment['nedo_capture_frame']} · 固定点可在编辑模式调整")
            if "nedo_limit_mm" in garment:
                tight = garment["nedo_limit_mm"] > 0
                clothes.prop(garment, '["nedo_limit_mm"]', text="蒙皮限位 (mm)")
                clothes.label(text="贴身 · 固定点跟随原衣动画" if tight else "自由布料 · 限位为 0")
                if tight and "nedo_tight_contacts" in garment and not settings.without_collider:
                    clothes.prop(garment, '["nedo_tight_contacts"]', text="使用贴身碰撞参数")
                    if "nedo_guard_skin" in garment:
                        clothes.prop(garment, '["nedo_guard_skin"]', text="局部修正新增穿模")

        motion = setup.box()
        row = motion.row(align=True)
        row.prop(settings, "collider")
        row.operator("kncloth.use_body", text="", icon="EYEDROPPER")
        if settings.without_collider:
            motion.prop(settings, "without_collider")
        elif not settings.collider:
            motion.label(text="选择身体后点右侧吸管", icon="INFO")
        motion.operator("kncloth.import_motion", text="导入动作 · VMD / FBX / BVH", icon="IMPORT").vmd_fit_frames = 30

        if geometry.is_garment(garment):
            self.draw_garment(context, setup, garment)
            self.draw_bake(context, setup, garment)
        advanced = section(setup, settings, "show_advanced")
        if advanced:
            self.draw_advanced(context, advanced)
        runtime = section(setup, settings, "show_runtime")
        if runtime:
            runtime.label(text="在顶部服务面板配置 NeDO API")
            runtime.operator("kncloth.check_runtime")

        if job is not None:
            layout.progress(factor=job.progress, text=job.message, type="BAR")
            layout.operator("kncloth.cancel", icon="CANCEL")
        elif settings.status and settings.status.splitlines():
            status = settings.status.splitlines()[-1]
            for index in range(0, min(len(status), 150), 30):
                layout.label(text=status[index:index + 30])
        if settings.log_path:
            layout.operator("wm.path_open", text="打开运行日志", icon="TEXT").filepath = settings.log_path

    @staticmethod
    def draw_garment(context, layout, garment):
        settings = context.scene.kn_cloth
        panel = context.object
        preset = None
        if geometry.is_panel(panel, garment):
            preset = geometry.FABRIC_PRESETS.get(panel.get(geometry.PANEL_FABRIC))
        label = f"衣片物性 · {preset[0]}" if preset else "给选中衣片分配物性"
        layout.operator("kncloth.panel_fabric", text=label, icon="MATERIAL")
        if context.mode == "EDIT_MESH" and geometry.is_panel(panel, garment):
            row = layout.row(align=True)
            row.operator("kncloth.tack_points", text="固定选中点").permanent = True
            remove = row.operator("kncloth.tack_points", text="解除固定")
            remove.permanent = True
            remove.remove = True
        tacks = section(layout, settings, "show_attachment")
        if tacks:
            if not garment.get("nedo_limit_mm"):
                tacks.prop(settings, "pin_surface")
            if context.mode == "EDIT_MESH":
                row = tacks.row(align=True)
                row.operator("kncloth.cloth_tack", text="布对布假缝")
                row.operator("kncloth.cloth_tack", text="移除这对").remove = True
            if settings.collider and not settings.without_collider:
                tacks.prop(settings, "tack_enabled")
                if context.mode == "EDIT_MESH":
                    row = tacks.row(align=True)
                    row.operator("kncloth.tack_points", text="添加假缝")
                    row.operator("kncloth.tack_points", text="移除假缝").remove = True
                else:
                    tacks.operator("kncloth.viewport_tack", icon="PINNED")
                if settings.tack_enabled:
                    tacks.prop(settings, "tack_stiffness")
                    tacks.prop(settings, "tack_release")
                    if settings.tack_release:
                        row = tacks.row(align=True)
                        row.prop(settings, "tack_release_frame")
                        row.prop(settings, "tack_fade_frames")
        fitted = section(layout, settings, "show_placement")
        if fitted:
            row = fitted.row(align=True)
            row.operator("kncloth.transform_panels", text="精确变换")
            row.operator("kncloth.place_panels", text="按身体摆位")
            fitted.prop(settings, "facing")
            row = fitted.row(align=True)
            row.operator("kncloth.arrangement", text="记录摆位").action = "SAVE"
            row.operator("kncloth.arrangement", text="恢复摆位").action = "RESET"
            fitted.prop(settings, "fit_preview_frames")
            fitted.operator("kncloth.fit", icon="PLAY")
        preview = dressing.fit_preview(context)
        if preview is not None and preview.modifiers.get("NeDO MDD"):
            review = layout.box()
            review.label(text=f"试穿 · 活动衣片 {len(preview['nedo_fit_panels'])} / {garment['nedo_panel_count']}")
            row = review.row(align=True)
            row.operator("kncloth.fit_play", icon="PLAY")
            row.operator("kncloth.fit_review", text="返回编辑").action = "EDIT"
            review.prop(preview.modifiers["NeDO MDD"], "eval_frame", text="预览样本（从 0 起）")
            row = review.row(align=True)
            row.operator("kncloth.fit_review", text="检查穿模").action = "CHECK"
            row.operator("kncloth.fit_review", text="采用此帧").action = "APPLY"

    @staticmethod
    def draw_bake(context, layout, garment):
        scene = context.scene
        settings = scene.kn_cloth
        box = layout.box()
        row = box.row(align=True)
        row.prop(settings, "use_scene_range", text="场景帧段")
        row.operator("kncloth.short_range", icon="TIME")
        if settings.use_scene_range:
            start, end = scene.frame_start, scene.frame_end
        else:
            start, end = settings.frame_start, settings.frame_end
            row = box.row(align=True)
            row.prop(settings, "frame_start", text="从")
            row.prop(settings, "frame_end", text="到")
        if start != garment.get("nedo_capture_frame", start):
            box.label(text="起始帧有变，请复查衣服与身体", icon="ERROR")
        row = box.row(align=True)
        row.prop(settings, "validate_initial_fit", text="烘焙前检查")
        row.operator("kncloth.check_initial_fit", text="定位起始穿模", icon="VIEWZOOM").locate = True
        if garment.get("nedo_result") is not None:
            box.operator("kncloth.check_initial_fit", text="检查当前缓存帧穿模", icon="VIEWZOOM").cached = True
        saved = bpy.data.filepath or not settings.cache_directory.strip().startswith("//")
        if not saved:
            box.operator("wm.save_as_mainfile", text="先保存工程以写入缓存", icon="FILE_TICK")
        if context.mode != "OBJECT":
            box.label(text="回到物体模式后烘焙", icon="INFO")
        if end <= start:
            box.label(text="至少需要两帧", icon="ERROR")
        row = box.row()
        row.scale_y = 1.35
        row.enabled = bool(saved and end > start and (settings.collider or settings.without_collider))
        row.operator("kncloth.solve", text=f"烘焙 {max(0, end - start + 1)} 帧", icon="PHYSICS")

    @staticmethod
    def draw_advanced(context, simulation):
        settings = context.scene.kn_cloth
        simulation.prop(settings, "cache_directory")
        simulation.operator("kncloth.export_input", icon="EXPORT")
        if settings.last_input:
            path = simulation.row()
            path.enabled = False
            path.prop(settings, "last_input", text="上次导出")
        simulation.prop(settings, "half_frame_cache")
        row = simulation.row(align=True)
        row.prop(settings, "substeps")
        row.prop(settings, "iterations")
        if settings.collider and not settings.without_collider:
            simulation.prop(settings, "extra_colliders")
            if settings.extra_colliders is not None:
                simulation.prop(settings, "seal_extra_colliders")
        simulation.prop(settings, "keyframed_iterations")
        simulation.prop(settings, "limit_extra_updates")
        if settings.limit_extra_updates:
            simulation.prop(settings, "extra_update_base")
        simulation.prop(settings, "without_collider")
        simulation.prop(settings, "fit_contacts")
        if settings.fit_contacts and not settings.without_collider:
            simulation.prop(settings, "mesh_contacts")
        if settings.collider and not settings.without_collider:
            simulation.prop(settings, "body_sample_segments")
            simulation.prop(settings, "local_substeps")
            if settings.local_substeps:
                row = simulation.row(align=True)
                row.prop(settings, "local_substeps_start")
                row.prop(settings, "local_substeps_end")
                simulation.prop(settings, "local_substeps_extra_ranges")
            simulation.prop(settings, "winding_body_contacts")
            if settings.winding_body_contacts:
                simulation.prop(settings, "body_exposed_contacts")
                simulation.prop(settings, "body_guided_contacts")
                if settings.body_guided_contacts:
                    row = simulation.row(align=True)
                    row.prop(settings, "body_guide_start")
                    row.prop(settings, "body_guide_end")
                    simulation.prop(settings, "body_guide_extra_mm")
                simulation.prop(settings, "edge_skin_contacts")
                simulation.prop(settings, "body_motion_margin_mm")
                if settings.body_motion_margin_mm > 0:
                    simulation.prop(settings, "body_motion_group_only")
        simulation.prop(settings, "sewing_bend")
        if settings.sewing_bend:
            simulation.prop(settings, "sewing_bend_groups")
            simulation.prop(settings, "sewing_bend_coefficient")
            row = simulation.row(align=True)
            row.prop(settings, "sewing_bend_start")
            row.prop(settings, "sewing_bend_end")
        simulation.prop(settings, "custom_damping")
        if settings.custom_damping:
            simulation.prop(settings, "damping_rate")
        if not settings.without_collider:
            simulation.prop(settings, "local_clearance_mm")
            if settings.local_clearance_mm > 0:
                simulation.prop(settings, "weighted_local_clearance")
        simulation.prop(settings, "custom_contact_radii")
        if settings.custom_contact_radii:
            row = simulation.row(align=True)
            row.prop(settings, "body_contact_mm")
            row.prop(settings, "cloth_contact_mm")
        armature = settings.collider.find_armature() if settings.collider else None
        if armature and not settings.without_collider and not settings.pin_surface:
            simulation.prop_search(settings, "pin_anchor_bone", armature.data, "bones")
        simulation.prop(settings, "custom_fabric")
        if settings.custom_fabric:
            for prop in ("density", "tri_ke", "tri_ka", "edge_ke", "friction", "stitch_stiffness"):
                simulation.prop(settings, prop)
        simulation.prop(settings, "use_panel_fabrics")
        if settings.use_panel_fabrics:
            panel = context.object
            if (panel and geometry.is_garment(settings.active_garment)
                    and geometry.is_panel(panel, settings.active_garment) and panel.active_material):
                material = panel.active_material
                fabric = simulation.box()
                fabric.label(text=material.name)
                fabric_settings = material.kn_fabric
                fabric.prop(fabric_settings, "override_density")
                if fabric_settings.override_density:
                    fabric.prop(fabric_settings, "density")
                fabric.prop(fabric_settings, "override_bend")
                if fabric_settings.override_bend:
                    fabric.prop(fabric_settings, "edge_ke")
                if "md_properties" in material:
                    fabric.prop(fabric_settings, "directional_bend")
                    if fabric_settings.directional_bend and not panel.data.attributes.get(geometry.PAPER_ATTRIBUTE):
                        fabric.operator("kncloth.restore_md_paper", icon="IMPORT")
            else:
                simulation.label(text="选择衣片以编辑激活的面料材质")
        simulation.prop(settings, "use_weighted_fabric")
        if settings.use_weighted_fabric:
            fabric = simulation.box()
            fabric.prop(settings, "weighted_fabric")
            if settings.weighted_fabric:
                target = settings.weighted_fabric.kn_fabric
                fabric.prop(target, "override_density")
                if target.override_density:
                    fabric.prop(target, "density")
                fabric.prop(target, "override_bend")
                if target.override_bend:
                    fabric.prop(target, "edge_ke")
        simulation.prop(settings, "separate_cloth_friction")
        if settings.separate_cloth_friction:
            simulation.prop(settings, "cloth_friction")


classes = (
    KNCLA_Fabric, KNCLA_Settings, *dressing.classes, *mesh_cloth.classes,
    KNCLA_OT_use_body, KNCLA_OT_short_range, KNCLA_OT_panel_fabric, KNCLA_OT_check_initial_fit,
    KNCLA_OT_tack_points, KNCLA_OT_cloth_tack,
    KNCLA_OT_import_garment, KNCLA_OT_restore_md_paper,
    KNCLA_OT_select_panels, KNCLA_OT_transform_panels,
    KNCLA_OT_place_panels, KNCLA_OT_arrangement, KNCLA_OT_show, KNCLA_OT_import_motion, KNCLA_OT_fit,
    KNCLA_OT_solve, KNCLA_OT_export_input, KNCLA_OT_check_runtime, KNCLA_OT_cancel, KNCLA_PT_cloth,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.kn_cloth = PointerProperty(type=KNCLA_Settings)
    bpy.types.Material.kn_fabric = PointerProperty(type=KNCLA_Fabric)


def unregister():
    del bpy.types.Scene.kn_cloth
    del bpy.types.Material.kn_fabric
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
