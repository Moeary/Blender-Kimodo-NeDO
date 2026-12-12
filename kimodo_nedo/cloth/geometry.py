"""Translate panel objects and evaluated collision meshes to the worker contract."""

import hashlib
import json
import struct
from collections import defaultdict
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform


GARMENT_TAG = "nedo_garment"
PANEL_INDEX = "nedo_panel_index"
PIN_GROUP = "NeDO Pin"
ANCHOR_CLEARANCE_GROUP = "NeDO Anchor Clearance"
TACK_GROUP = "NeDO Tack"
CLOTH_TACKS = "nedo_cloth_tacks"
FIT_RESULT = "nedo_fit_result"
MD_SEAM_GROUPS = "nedo_md_seam_groups"
CLEARANCE_GROUP = "NeDO Clearance"
MOTION_CONTACT_GROUP = "NeDO Motion Contact"
EXPOSED_CONTACT_GROUP = "NeDO Exposed Contact"
BOUNDED_CONTACT_REGIONS = "nedo_bounded_contacts"
CONTACT_DIRECTION_ATTRIBUTE = "NeDO Contact Direction"
EDGE_CONTACT_GROUP = "NeDO Edge Contact"
EXTRA_UPDATE_GROUP = "NeDO Extra Update Mask"
FABRIC_BLEND_GROUP = "NeDO Fabric Blend"
PANEL_FABRIC = "nedo_panel_fabric"
# Density, then bending. A negative value leaves the existing value in effect.
FABRIC_PRESETS = {
    "SOFT_SKIRT": ("柔软裙片", -1., .0004),
    "LIGHT_TRIM": ("轻薄饰带", .15, .00015),
    "FIRM_WOVEN": ("偏挺梭织", .30, .001),
}
REST_ATTRIBUTE = ".nedo_rest_m"
PAPER_ATTRIBUTE = ".nedo_paper_m"
INDEX_ATTRIBUTE = ".nedo_vertex_id"
START_MATRIX = "nedo_arrangement"
TOPOLOGY_ID = "nedo_topology_id"


def scene_scale(scene):
    return float(scene.unit_settings.scale_length)


def is_garment(collection):
    return collection is not None and bool(collection.get(GARMENT_TAG))


def is_panel(obj, collection):
    return (obj is not None and collection is not None and obj.type == "MESH"
            and PANEL_INDEX in obj and obj.name in collection.objects)


def make_active(context, objects):
    for obj in context.selected_objects:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    context.view_layer.objects.active = objects[0] if objects else None


def topology_id(faces):
    return hashlib.sha256(np.asarray(faces, dtype="<i4").tobytes()).hexdigest()


def set_uvs(mesh, data):
    if data is not None:
        layer = mesh.uv_layers.new(name="UVMap")
        layer.uv.foreach_set("vector", np.asarray(data, dtype=np.float32).ravel())


def make_material(data):
    material = bpy.data.materials.new(data["name"])
    if data.get("md_properties"):
        material["md_properties"] = data["md_properties"]
    if data.get("md_fabric_preset"):
        material["md_fabric_preset"] = data["md_fabric_preset"]
    color = list(data.get("color") or (0.65, 0.65, 0.65))
    if len(color) == 3:
        color.append(1.0)
    linear = [value / 12.92 if value < 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in color[:3]]
    material.diffuse_color = (*linear, color[3])
    material.use_nodes = True
    shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = material.diffuse_color
    shader.inputs["Alpha"].default_value = color[3]
    texture = data.get("base_color_texture")
    warning = None
    tiled = data.get("base_color_udim")
    if texture or tiled:
        try:
            if tiled:
                image = next((item for item in bpy.data.images if item.source == "TILED"
                              and item.filepath == tiled["template"]), None)
                if image is None:
                    image = bpy.data.images.load(tiled["first"], check_existing=False)
                    image.source = "TILED"
                    image.filepath = tiled["template"]
                    present = {tile.number for tile in image.tiles}
                    for number in tiled["numbers"]:
                        if number not in present:
                            image.tiles.new(number)
            else:
                image = bpy.data.images.load(texture, check_existing=True)
            node = material.node_tree.nodes.new("ShaderNodeTexImage")
            node.image = image
            node.location = (-350, 240)
            material.node_tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
            if tiled:
                numbers = tiled["numbers"]
                if numbers == list(range(1001, 1001 + len(numbers))) and len(numbers) <= 10:
                    # Near an atlas edge the saved UVs may extend into a missing tile.
                    # Clamp lookup only. Keep the paper's original UVs on the mesh.
                    nodes = material.node_tree.nodes
                    links = material.node_tree.links
                    uv = nodes.new("ShaderNodeTexCoord")
                    lower = nodes.new("ShaderNodeVectorMath")
                    lower.operation = "MAXIMUM"
                    lower.inputs[1].default_value = (0.00001, 0.00001, 0.0)
                    upper = nodes.new("ShaderNodeVectorMath")
                    upper.operation = "MINIMUM"
                    upper.inputs[1].default_value = (len(numbers) - 0.00001, 0.99999, 0.0)
                    links.new(uv.outputs["UV"], lower.inputs[0])
                    links.new(lower.outputs["Vector"], upper.inputs[0])
                    links.new(upper.outputs["Vector"], node.inputs["Vector"])
                opacity = material.node_tree.nodes.new("ShaderNodeMath")
                opacity.operation = "MULTIPLY"
                opacity.inputs[1].default_value = color[3]
                material.node_tree.links.new(node.outputs["Alpha"], opacity.inputs[0])
                material.node_tree.links.new(opacity.outputs[0], shader.inputs["Alpha"])
            elif image.channels == 4:
                material.node_tree.links.new(node.outputs["Alpha"], shader.inputs["Alpha"])
        except (RuntimeError, OSError) as error:
            warning = f"材质 {material.name} 的纹理无法读取 · {error}"
    return material, warning


def import_panels(context, garment_data, *, existing_materials=()):
    """Create independent panel meshes, with a center pivot and physical rest coordinates."""
    panels_data = garment_data["panels"]
    if not panels_data:
        raise ValueError("文件中没有可导入的三角衣片")
    collection = bpy.data.collections.new(garment_data["name"])
    collection[GARMENT_TAG] = True
    collection["nedo_panel_count"] = len(panels_data)
    collection["nedo_stitches"] = json.dumps(garment_data.get("stitches", []))
    collection["nedo_source"] = garment_data.get("source", "")
    if garment_data.get("seam_groups"):
        collection[MD_SEAM_GROUPS] = json.dumps(garment_data["seam_groups"], separators=(",", ":"))
    context.scene.collection.children.link(collection)
    materials = list(existing_materials)
    panels = []
    meshes = []
    warnings = list(garment_data.get("warnings", []))
    unit = scene_scale(context.scene)
    try:
        for material_data in garment_data.get("materials", []):
            material, warning = make_material(material_data)
            materials.append(material)
            if warning:
                warnings.append(warning)
        for index, source in enumerate(panels_data):
            vertices = np.asarray(source["vertices"], dtype=np.float32)
            faces = np.asarray(source["faces"], dtype=np.int32)
            rest = np.asarray(source.get("rest_vertices", vertices), dtype=np.float32)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
                raise ValueError(f"衣片 {source['name']} 的顶点数据无效")
            if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
                raise ValueError(f"衣片 {source['name']} 的三角面数据无效")
            if faces.min() < 0 or faces.max() >= len(vertices) or rest.shape != vertices.shape:
                raise ValueError(f"衣片 {source['name']} 的顶点索引或静止网格无效")
            if not np.isfinite(vertices).all() or not np.isfinite(rest).all():
                raise ValueError(f"衣片 {source['name']} 含非有限坐标")

            center = vertices.mean(axis=0)
            mesh = bpy.data.meshes.new(source["name"])
            meshes.append(mesh)
            mesh.from_pydata((vertices - center) / unit, [], faces, shade_flat=False)
            mesh.update()
            local_materials = {}
            for global_index in source.get("face_materials") or []:
                if 0 <= global_index < len(materials) and global_index not in local_materials:
                    local_materials[global_index] = len(mesh.materials)
                    mesh.materials.append(materials[global_index])
            if materials and not local_materials:
                mesh.materials.append(materials[0])
            if source.get("face_materials"):
                face_materials = [local_materials.get(i, 0) for i in source["face_materials"]]
                mesh.polygons.foreach_set("material_index", face_materials)
            set_uvs(mesh, source.get("uvs"))
            if source.get("uv_name") and mesh.uv_layers.active:
                mesh.uv_layers.active.name = source["uv_name"]
            if "smooth_faces" in source:
                mesh.polygons.foreach_set("use_smooth", source["smooth_faces"])
            rest_attribute = mesh.attributes.new(REST_ATTRIBUTE, "FLOAT_VECTOR", "POINT")
            rest_attribute.data.foreach_set("vector", rest.ravel())
            if "md_pattern_id" in source:
                paper_attribute = mesh.attributes.new(PAPER_ATTRIBUTE, "FLOAT_VECTOR", "POINT")
                paper_attribute.data.foreach_set("vector", rest.ravel())
            index_attribute = mesh.attributes.new(INDEX_ATTRIBUTE, "INT", "POINT")
            index_attribute.data.foreach_set("value", np.arange(len(vertices), dtype=np.int32))

            obj = bpy.data.objects.new(source["name"], mesh)
            collection.objects.link(obj)
            panels.append(obj)
            obj.location = center / unit
            obj[PANEL_INDEX] = index
            obj[TOPOLOGY_ID] = topology_id(faces)
            for key in ("md_pattern_id", "md_layer", "md_particle_distance_mm", "md_collision_extra_mm"):
                if key in source:
                    obj[key] = source[key]
            remember_arrangement(obj, Matrix.Translation(Vector(obj.location)))
        make_active(context, panels)
        return collection, warnings
    except Exception:
        for obj in panels:
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(collection)
        for mesh in meshes:
            bpy.data.meshes.remove(mesh)
        for material in materials[len(existing_materials):]:
            if not material.users:
                bpy.data.materials.remove(material)
        raise


def remember_arrangement(obj, matrix):
    obj[START_MATRIX] = [value for row in matrix for value in row]


def recall_arrangement(obj):
    values = list(obj[START_MATRIX])
    obj.matrix_world = Matrix([values[i:i + 4] for i in range(0, 16, 4)])


def world_vertices(obj, mesh, unit):
    coordinates = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", coordinates.ravel())
    transform = np.asarray(obj.matrix_world, dtype=np.float32)
    return ((coordinates @ transform[:3, :3].T) + transform[:3, 3]) * unit


def triangles(mesh):
    mesh.calc_loop_triangles()
    faces = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", faces.ravel())
    return faces


def have_area(vertices, faces):
    points = vertices[faces]
    cross = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    return bool((np.linalg.norm(cross, axis=1) > 1e-12).all())


def selected_group(obj, name):
    group = obj.vertex_groups.get(name)
    if group is None:
        return []
    return [vertex.index for vertex in obj.data.vertices
            if any(member.group == group.index and member.weight > 0.5 for member in vertex.groups)]


def group_weights(obj, name):
    vertices = obj.data.vertices
    group = obj.vertex_groups.get(name)
    if group is None:
        return np.zeros(len(vertices), dtype=np.float32)
    return np.fromiter((next((member.weight for member in vertex.groups if member.group == group.index), 0.0)
                        for vertex in vertices), dtype=np.float32, count=len(vertices))


def read_panel(obj, unit):
    mesh = obj.data
    rest_layer = mesh.attributes.get(REST_ATTRIBUTE)
    index_layer = mesh.attributes.get(INDEX_ATTRIBUTE)
    if rest_layer is None or index_layer is None:
        raise ValueError(f"衣片 {obj.name} 缺少原始拓扑数据，请从源文件重新导入")
    if obj.modifiers or mesh.shape_keys:
        raise ValueError(f"衣片 {obj.name} 含修改器或形态键，请将布局变动应用到衣片对象变换或基础网格")
    faces = triangles(mesh)
    vertex_ids = np.empty(len(mesh.vertices), dtype=np.int32)
    index_layer.data.foreach_get("value", vertex_ids)
    if topology_id(faces) != obj[TOPOLOGY_ID] or not np.array_equal(vertex_ids, np.arange(len(vertex_ids))):
        raise ValueError(f"衣片 {obj.name} 的拓扑已变动，请从源文件重新导入")
    if len(np.unique(faces)) != len(vertex_ids):
        raise ValueError(f"衣片 {obj.name} 有未连接到三角面的孤立顶点")
    rest = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    rest_layer.data.foreach_get("vector", rest.ravel())
    positions = world_vertices(obj, mesh, unit)
    if not np.isfinite(positions).all() or not have_area(rest, faces) or not have_area(positions, faces):
        raise ValueError(f"衣片 {obj.name} 具有退化三角形或无效坐标")
    pinned = selected_group(obj, PIN_GROUP)
    uv_layer = mesh.uv_layers.active
    uv = np.empty((len(mesh.loops), 2), dtype=np.float32)
    if uv_layer is None:
        uv.fill(0)
    else:
        uv_layer.uv.foreach_get("vector", uv.ravel())
    return rest, positions, faces, pinned, uv, uv_layer is not None


@dataclass
class ClothSnapshot:
    arrays: dict
    uv: np.ndarray | None
    materials: list
    material_indices: list
    smooth_faces: list
    tack_indices: np.ndarray
    motion_contact_indices: np.ndarray
    clearance_weights: np.ndarray
    exposed_contact_indices: np.ndarray
    edge_contact_indices: np.ndarray
    extra_update_weights: np.ndarray
    panel_offsets: tuple
    fabric_blend_weights: np.ndarray
    panel_fabrics: np.ndarray | None = None


def fabric_coefficients(material):
    density = bending = -1.0
    if material is not None:
        settings = material.kn_fabric
        if settings.override_density:
            density = settings.density
        else:
            raw = material.get("md_properties", {}).get("fDensity")
            if isinstance(raw, (int, float)) and np.isfinite(raw) and raw > 0:
                # Legacy MD stores surface density in grams per square millimetre.
                density = raw * 1000
        if settings.override_bend:
            bending = settings.edge_ke
    return density, bending


def fabric_overrides(snapshot, *, include_materials=True):
    field = (np.asarray([fabric_coefficients(material) for material in snapshot.materials],
                        dtype=np.float32)[snapshot.material_indices]
             if include_materials else np.full((len(snapshot.material_indices), 2), -1., dtype=np.float32))
    if snapshot.panel_fabrics is not None:
        use_preset = snapshot.panel_fabrics >= 0
        field[use_preset] = snapshot.panel_fabrics[use_preset]
    overrides = {}
    for column, key in enumerate(("face_density", "face_edge_ke")):
        if np.any(field[:, column] >= 0):
            overrides[key] = field[:, column]
    return overrides



def restore_md_paper(garment, source):
    panels = sorted((obj for obj in garment.objects if is_panel(obj, garment)), key=lambda obj: obj[PANEL_INDEX])
    if source.get("source") not in {"md10-pac", "md1001-pac"} or len(panels) != len(source["panels"]):
        raise ValueError("请选择此衣物的 MD 源纸样")
    prepared = []
    for panel, source_panel in zip(panels, source["panels"]):
        paper = np.asarray(source_panel["rest_vertices"], dtype=np.float32)
        faces = source_panel["faces"]
        if (source_panel["md_pattern_id"] != panel.get("md_pattern_id")
                or paper.shape != (len(panel.data.vertices), 3)
                or topology_id(faces) != panel[TOPOLOGY_ID]
                or not np.array_equal(triangles(panel.data),faces)
                or not np.isfinite(paper).all()):
            raise ValueError(f"MD 源纸样与当前衣片 {panel.name} 的编号或拓扑不匹配")
        attribute = panel.data.attributes.get(PAPER_ATTRIBUTE)
        if attribute and (attribute.domain != "POINT" or attribute.data_type != "FLOAT_VECTOR"):
            raise ValueError(f"衣片 {panel.name} 的纸样坐标属性类型不匹配")
        prepared.append((panel.data,attribute,paper))
    for mesh,attribute,paper in prepared:
        if attribute is None:
            attribute = mesh.attributes.new(PAPER_ATTRIBUTE,"FLOAT_VECTOR","POINT")
        attribute.data.foreach_set("vector",paper.ravel())
    if source.get("seam_groups"):
        garment[MD_SEAM_GROUPS] = json.dumps(source["seam_groups"], separators=(",", ":"))
    return len(prepared)


def directional_bend_inputs(garment, snapshot):
    coefficients = []
    uses_direction = False
    for material in snapshot.materials:
        values = (0.,0.,0.)
        if material is not None and material.kn_fabric.directional_bend:
            physical = material.get("md_properties", {})
            raw = (physical.get("fBvK"),physical.get("fBuK"),physical.get("fBhK"))
            if not all(isinstance(value,(int,float)) and np.isfinite(value) and value>0 for value in raw):
                raise ValueError(f"面料 {material.name} 缺少可用的经纬与斜向弯曲值")
            if len(set(raw)) > 1:
                values = raw
                uses_direction = True
        coefficients.append(values)
    if not uses_direction:
        return {}
    coordinates = []
    panels = sorted((obj for obj in garment.objects if is_panel(obj, garment)), key=lambda obj: obj[PANEL_INDEX])
    for panel in panels:
        attribute = panel.data.attributes.get(PAPER_ATTRIBUTE)
        if attribute is None:
            raise ValueError(f"衣片 {panel.name} 缺少原始纸样坐标，请先读取同源 MD 纸样")
        if attribute.domain != "POINT" or attribute.data_type != "FLOAT_VECTOR":
            raise ValueError(f"衣片 {panel.name} 的纸样坐标属性类型不匹配")
        paper = np.empty((len(panel.data.vertices),3),dtype=np.float32)
        attribute.data.foreach_get("vector",paper.ravel())
        coordinates.append(paper[:,:2])
    return {"paper_xy":np.concatenate(coordinates),
            "face_directional_bend":np.asarray(coefficients,dtype=np.float32)[snapshot.material_indices]}


def triangle_frame(triangles):
    edges = triangles[:, 1:] - triangles[:, :1]
    tangent = edges[:, 0]
    normal = np.cross(tangent, edges[:, 1])
    tangent_length = np.linalg.norm(tangent, axis=1)[:, None]
    normal_length = np.linalg.norm(normal, axis=1)[:, None]
    if np.any(tangent_length < 1e-7) or np.any(normal_length < 1e-12):
        raise ValueError("固定点所附的人体三角面退化")
    tangent = tangent / tangent_length
    normal = normal / normal_length
    return np.stack((tangent, np.cross(normal, tangent), normal), axis=2)


@dataclass
class SurfaceTacks:
    faces: np.ndarray
    barycentric: np.ndarray
    offset: np.ndarray

    @classmethod
    def bind(cls, pins, body, faces):
        tree = BVHTree.FromPolygons(body.tolist(), faces.tolist(), all_triangles=True)
        triangles = []
        weights = []
        barycentric_axes = (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
        for pin in pins:
            point, _, face, _ = tree.find_nearest(Vector(pin), 0.1)
            if point is None:
                raise ValueError("人体表面固定点必须位于碰撞网格 10 cm 内")
            indices = faces[face]
            triangle = tuple(Vector(v) for v in body[indices])
            triangles.append(indices)
            weights.append(tuple(barycentric_transform(point, *triangle, *barycentric_axes)))
        triangles = np.asarray(triangles)
        weights = np.maximum(np.asarray(weights), 0)
        weights /= weights.sum(axis=1, keepdims=True)
        vertices = body[triangles]
        point = np.sum(vertices * weights[:, :, None], axis=1)
        offset = np.einsum("nij,ni->nj", triangle_frame(vertices), pins - point)
        return cls(triangles, weights, offset)

    def evaluate(self, body):
        triangles = body[self.faces]
        point = np.sum(triangles * self.barycentric[:, :, None], axis=1)
        return point + np.einsum("nij,nj->ni", triangle_frame(triangles), self.offset)


def snapshot_cloth(collection, unit):
    if not is_garment(collection):
        raise ValueError("请先导入或选择一个 NeDO 衣物集合")
    objects = sorted((obj for obj in collection.objects if is_panel(obj, collection)),
                     key=lambda obj: obj[PANEL_INDEX])
    if [obj[PANEL_INDEX] for obj in objects] != list(range(collection["nedo_panel_count"])):
        raise ValueError("衣片集合缺少衣片或有重复衣片，请从源文件重新导入")
    rest = []
    positions = []
    faces = []
    pins = []
    protected_pins = []
    tacks = []
    clearance = []
    clearance_weights = []
    motion_contact = []
    exposed_contact = []
    edge_contact = []
    extra_updates = []
    fabric_blend = []
    uvs = []
    offsets = [0]
    materials = []
    material_lookup = {}
    material_indices = []
    smooth_faces = []
    panel_fabrics = []
    face_counts = []
    has_uvs = False
    for obj in objects:
        panel_rest, panel_positions, panel_faces, panel_pins, uv, panel_has_uv = read_panel(obj, unit)
        rest.append(panel_rest)
        positions.append(panel_positions)
        faces.append(panel_faces + offsets[-1])
        _, density, bend = FABRIC_PRESETS.get(obj.get(PANEL_FABRIC), (None, -1., -1.))
        panel_fabrics.append((density, bend))
        face_counts.append(len(panel_faces))
        pins.extend(offsets[-1] + index for index in panel_pins)
        if panel_pins and obj.vertex_groups.get(ANCHOR_CLEARANCE_GROUP) is not None:
            selected = set(selected_group(obj, ANCHOR_CLEARANCE_GROUP))
            protected_pins.extend(offsets[-1] + index for index in panel_pins if index in selected)
        tacks.extend(offsets[-1] + index for index in selected_group(obj, TACK_GROUP))
        panel_clearance = group_weights(obj, CLEARANCE_GROUP)
        clearance_weights.append(panel_clearance)
        clearance.extend(offsets[-1] + np.flatnonzero(panel_clearance > 0.5))
        motion_contact.extend(offsets[-1] + index for index in selected_group(obj, MOTION_CONTACT_GROUP))
        exposed_contact.extend(offsets[-1] + index for index in selected_group(obj, EXPOSED_CONTACT_GROUP))
        edge_contact.extend(offsets[-1] + index for index in selected_group(obj, EDGE_CONTACT_GROUP))
        extra_updates.append(group_weights(obj, EXTRA_UPDATE_GROUP))
        fabric_blend.append(group_weights(obj, FABRIC_BLEND_GROUP))
        offsets.append(offsets[-1] + len(panel_rest))
        uvs.append(uv)
        has_uvs |= panel_has_uv
        local_indices = {}
        for index, slot in enumerate(obj.material_slots):
            material = slot.material
            if material not in material_lookup:
                material_lookup[material] = len(materials)
                materials.append(material)
            local_indices[index] = material_lookup[material]
        if not local_indices:
            if None not in material_lookup:
                material_lookup[None] = len(materials)
                materials.append(None)
            local_indices[0] = material_lookup[None]
        material_indices.extend(local_indices[face.material_index] for face in obj.data.polygons)
        smooth_faces.extend(face.use_smooth for face in obj.data.polygons)

    stitches = []
    seams = json.loads(collection["nedo_stitches"])
    garment_tacks = json.loads(collection.get(CLOTH_TACKS, "[]"))
    for endpoints in seams + garment_tacks:
        indices = []
        for panel_index, local_index in endpoints:
            if not 0 <= panel_index < len(objects) or not 0 <= local_index < len(rest[panel_index]):
                raise ValueError("缝线端点超出衣片顶点范围")
            indices.append(offsets[panel_index] + local_index)
        if len(indices) != 2 or indices[0] == indices[1]:
            raise ValueError("缝线必须连接两个不同的顶点")
        stitches.append(indices)
    arrays = {
        "rest": np.concatenate(rest),
        "positions": np.concatenate(positions),
        "faces": np.concatenate(faces),
        "stitches": np.asarray(stitches, dtype=np.int32).reshape(-1, 2),
        "pin_indices": np.asarray(pins, dtype=np.int32),
        "clearance_indices": np.asarray(clearance, dtype=np.int32),
    }
    if protected_pins:
        arrays["protected_pin_indices"] = np.asarray(protected_pins, dtype=np.int32)
    return ClothSnapshot(arrays, np.concatenate(uvs) if has_uvs else None,
                         materials, material_indices, smooth_faces, np.asarray(tacks, dtype=np.int32),
                         np.asarray(motion_contact, dtype=np.int32), np.concatenate(clearance_weights),
                         np.asarray(exposed_contact, dtype=np.int32), np.asarray(edge_contact, dtype=np.int32),
                         np.concatenate(extra_updates), tuple(offsets), np.concatenate(fabric_blend),
                         np.repeat(np.asarray(panel_fabrics, dtype=np.float32), face_counts, axis=0)
                         if any(d >= 0 or b >= 0 for d, b in panel_fabrics) else None)


def contact_guide_vectors(collection, snapshot):
    panels = sorted((obj for obj in collection.objects if is_panel(obj, collection)),
                    key=lambda obj: obj[PANEL_INDEX])
    directions = np.zeros_like(snapshot.arrays["positions"])
    for index, panel in enumerate(panels):
        attribute = panel.data.attributes.get(CONTACT_DIRECTION_ATTRIBUTE)
        if attribute is None:
            continue
        if attribute.domain != "POINT" or attribute.data_type != "FLOAT_VECTOR":
            raise ValueError(f"{panel.name} 的 {CONTACT_DIRECTION_ATTRIBUTE} 须为点域三维向量")
        first = snapshot.panel_offsets[index]
        values = directions[first:first + len(panel.data.vertices)]
        attribute.data.foreach_get("vector", values.ravel())
    if not np.isfinite(directions).all():
        raise ValueError(f"{CONTACT_DIRECTION_ATTRIBUTE} 须使用有限的方向值")
    fixed = np.concatenate((snapshot.arrays["pin_indices"], snapshot.tack_indices))
    directions[fixed] = 0.
    lengths = np.linalg.norm(directions.astype(np.float64), axis=1)
    selected = lengths > 1.e-8
    if not selected.any():
        raise ValueError(f"请在自由衣片顶点填写 {CONTACT_DIRECTION_ATTRIBUTE} 方向")
    directions[~selected] = 0.
    non_unit = selected & (np.abs(lengths - 1.) > 1.e-6)
    directions[non_unit] /= lengths[non_unit, None]
    return directions


def bounded_contact_inputs(collection, snapshot, start, end):
    try:
        regions = json.loads(collection.get(BOUNDED_CONTACT_REGIONS, "[]"))
    except (TypeError, ValueError) as error:
        raise ValueError("受限遮挡接触区域须填写有效的 JSON 列表") from error
    if not isinstance(regions, list):
        raise ValueError("受限遮挡接触区域须填写有效的 JSON 列表")
    panels = sorted((obj for obj in collection.objects if is_panel(obj, collection)),
                    key=lambda obj: obj[PANEL_INDEX])
    fixed = np.concatenate((snapshot.arrays["pin_indices"], snapshot.tack_indices))
    members, frames, limits = [], [], []
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError("每个受限遮挡接触区域须指定顶点组、起止帧和毫米限幅")
        name, first, last, limit = (region.get(key) for key in ("group", "start", "end", "extra_mm"))
        if (not isinstance(name, str) or not name.strip() or type(first) is not int or type(last) is not int
                or first > last or type(limit) not in (float, int) or not np.isfinite(limit) or limit <= 0):
            raise ValueError("受限遮挡接触须有有效顶点组、整数起止帧及正毫米限幅")
        begin, finish = max(first, start + 1), min(last, end)
        if begin > finish:
            continue
        selected = [snapshot.panel_offsets[index] + vertex for index, obj in enumerate(panels)
                    for vertex in selected_group(obj, name)]
        vertices = np.setdiff1d(np.asarray(selected, dtype=np.int32), fixed)
        if not len(vertices):
            raise ValueError(f"受限遮挡接触区域 {name} 需要权重大于 0.5 的非固定顶点")
        members.append(vertices)
        frames.append((begin - start, finish - start))
        limits.append(limit * .001)
    if not members:
        return {}
    return {"bounded_contact_vertices": np.concatenate(members),
            "bounded_contact_offsets": np.cumsum([0, *(len(member) for member in members)], dtype=np.int32),
            "bounded_contact_frames": np.asarray(frames, dtype=np.int32),
            "bounded_contact_limits": np.asarray(limits, dtype=np.float32)}


def sewing_hinges(collection, snapshot, group_numbers):
    seam_groups = json.loads(collection.get(MD_SEAM_GROUPS, "[]"))
    if not seam_groups:
        raise ValueError("请先从同源 MD 工程恢复纸样和缝线组")
    try:
        selected = {int(number) for number in group_numbers.replace("，", ",").split(",") if number.strip()}
    except ValueError as error:
        raise ValueError("MD 缝线组号应为以逗号分隔的整数") from error
    if selected - {int(seam["group_index"]) + 1 for seam in seam_groups}:
        raise ValueError("所选 MD 缝线组不存在")

    edge_opposites = defaultdict(list)
    for a, b, c in snapshot.arrays["faces"]:
        for i, j, opposite in ((a, b, c), (b, c, a), (c, a, b)):
            edge_opposites[tuple(sorted((i, j)))].append(opposite)
    stitches = {tuple(sorted(pair)) for pair in snapshot.arrays["stitches"]}
    offsets = snapshot.panel_offsets

    def vertices(side):
        result = []
        for panel, local in side:
            if not 0 <= panel < len(offsets) - 1 or not 0 <= local < offsets[panel + 1] - offsets[panel]:
                raise ValueError("MD 缝线端点超出衣片范围，请重新恢复同源纸样")
            result.append(offsets[panel] + local)
        return result

    hinges = {}
    for seam in seam_groups:
        if selected and int(seam["group_index"]) + 1 not in selected:
            continue
        first, second = vertices(seam["side_a"]), vertices(seam["side_b"])
        for ai, aj, bi, bj in zip(first, first[1:], second, second[1:]):
            if tuple(sorted((ai, bi))) not in stitches or tuple(sorted((aj, bj))) not in stitches:
                continue
            edge_a, edge_b = tuple(sorted((ai, aj))), tuple(sorted((bi, bj)))
            face_a, face_b = edge_opposites.get(edge_a, ()), edge_opposites.get(edge_b, ())
            if edge_a != edge_b and len(face_a) == len(face_b) == 1:
                hinges[tuple(sorted((edge_a, edge_b)))] = (face_a[0], face_b[0], ai, bi, aj, bj)
    if not hinges:
        raise ValueError("所选缝线缺少可配对的两侧外边")

    indices = np.asarray(list(hinges.values()), dtype=np.int32)
    positions = snapshot.arrays["positions"]
    a, b, ai, bi, aj, bj = positions[indices].astype(np.float64).transpose(1, 0, 2)
    left, right = (ai + bi) * 0.5, (aj + bj) * 0.5
    vectors = np.stack((np.cross(left - a, right - a), np.cross(right - b, left - b), right - left))
    lengths = np.linalg.norm(vectors, axis=2)
    valid = (lengths >= 1.e-6).all(axis=0)
    if not valid.any():
        raise ValueError("缝线初始形状退化，请先检查摆衣")
    n1, n2, tangent = vectors[:, valid] / lengths[:, valid, None]
    cosine = np.einsum("ij,ij->i", n1, n2)
    sine = np.einsum("ij,ij->i", tangent, np.cross(n1, n2))
    indices = indices[valid]
    first = np.linalg.norm(positions[indices[:, 2]] - positions[indices[:, 4]], axis=1)
    second = np.linalg.norm(positions[indices[:, 3]] - positions[indices[:, 5]], axis=1)
    return indices, np.arctan2(sine, cosine).astype(np.float32), (0.5 * (first + second)).astype(np.float32)


def mesh_signature(mesh, determinant):
    loop_vertices = np.empty(len(mesh.loops), dtype=np.int32)
    loop_sizes = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vertices)
    mesh.polygons.foreach_get("loop_total", loop_sizes)
    return len(mesh.vertices), topology_id(loop_vertices), topology_id(loop_sizes), determinant < 0


def collider_sample(collider, depsgraph, unit, topology=None):
    evaluated = collider.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    if mesh is None:
        raise ValueError(f"碰撞体 {collider.name} 无法生成求值网格")
    try:
        positions = world_vertices(evaluated, mesh, unit)
        determinant = evaluated.matrix_world.to_3x3().determinant()
        signature = mesh_signature(mesh, determinant)
        faces = triangles(mesh) if topology is None else None
        if faces is not None and determinant < 0:
            faces = faces[:, (0, 2, 1)]
    finally:
        evaluated.to_mesh_clear()
    if not len(positions) or (faces is not None and not len(faces)) or not np.isfinite(positions).all():
        raise ValueError(f"碰撞体 {collider.name} 的求值网格为空或含无效坐标")
    if determinant == 0:
        raise ValueError(f"碰撞体 {collider.name} 的对象变换含零缩放")
    if topology is not None and topology != signature:
        raise ValueError(f"碰撞体 {collider.name} 的网格拓扑随时间改变")
    return positions, faces, signature


def write_mdd(path, positions, fps, unit, *, half_frames=None):
    frames, vertices, _ = positions.shape
    if half_frames is not None and half_frames.shape != (frames - 1, vertices, 3):
        raise ValueError("半帧缓存与整数帧缓存的顶点数或帧数不一致")
    sample_count = 2 * frames - 1 if half_frames is not None else frames
    sample_rate = 2 * fps if half_frames is not None else fps
    staging_path = path.with_suffix(".mdd.part")
    try:
        with staging_path.open("wb") as stream:
            stream.write(struct.pack(">ii", sample_count, vertices))
            stream.write((np.arange(sample_count, dtype=np.float64) / sample_rate).astype(">f4").tobytes())
            for index, vertices_in_frame in enumerate(positions):
                stream.write((vertices_in_frame / unit).astype(">f4").tobytes())
                if half_frames is not None and index < frames - 1:
                    stream.write((half_frames[index] / unit).astype(">f4").tobytes())
        staging_path.replace(path)
    finally:
        staging_path.unlink(missing_ok=True)


def show_mesh_source(view_layer, garment, original):
    """Switch the whole source and its animated remainder together with the cloth."""
    source = garment.get("nedo_mesh_source")
    remainder = garment.get("nedo_remainder")
    if source is not None:
        if source.name in view_layer.objects:
            source.hide_set(not original or garment["nedo_source_hidden"], view_layer=view_layer)
        source.hide_render = not original or garment["nedo_source_render_hidden"]
    if remainder is not None:
        if remainder.name in view_layer.objects:
            remainder.hide_set(original, view_layer=view_layer)
        remainder.hide_render = original or garment["nedo_source_render_hidden"]
    if original:
        for obj in garment.objects:
            if is_panel(obj, garment) or "nedo_cache" in obj:
                if obj.name in view_layer.objects:
                    obj.hide_set(True, view_layer=view_layer)
                obj.hide_render = True


def show_result(view_layer, garment, enabled):
    result = garment.get("nedo_result")
    if result is None and enabled:
        raise ValueError("当前衣物还没有模拟缓存")
    show_mesh_source(view_layer, garment, False)
    for obj in garment.objects:
        if is_panel(obj, garment):
            obj.hide_set(enabled, view_layer=view_layer)
            obj.hide_render = enabled
    if result is not None:
        result.hide_set(not enabled, view_layer=view_layer)
        result.hide_render = not enabled
    preview = garment.get(FIT_RESULT)
    if preview is not None:
        preview.hide_set(True, view_layer=view_layer)
        preview.hide_render = True


def add_result(view_layer, garment, snapshot, positions, cache_path, start, unit, relative,
               *, samples_per_frame=1, fit_panels=None, fps=24.):
    """Use a native MDD modifier so playback works with the add-on disabled."""
    mesh = bpy.data.meshes.new(f"{garment.name} · NeDO")
    obj = None
    try:
        mesh.from_pydata(positions[0] / unit, [], snapshot.arrays["faces"], shade_flat=False)
        for material in snapshot.materials:
            mesh.materials.append(material)
        mesh.polygons.foreach_set("material_index", snapshot.material_indices)
        mesh.polygons.foreach_set("use_smooth", snapshot.smooth_faces)
        set_uvs(mesh, snapshot.uv)
        if mesh.uv_layers.active and garment.get("nedo_uv_name"):
            mesh.uv_layers.active.name = garment["nedo_uv_name"]
        mesh.update()
        obj = bpy.data.objects.new(mesh.name, mesh)
        garment.objects.link(obj)
        modifier = obj.modifiers.new("NeDO MDD", "MESH_CACHE")
        modifier.cache_format = "MDD"
        modifier.filepath = bpy.path.relpath(str(cache_path)) if relative else str(cache_path)
        modifier.forward_axis = "POS_Y"
        modifier.up_axis = "POS_Z"
        modifier.time_mode = "FRAME"
        modifier.play_mode = "SCENE"
        # Blender evaluates FRAME caches at scene_frame * frame_scale - frame_start.
        modifier.frame_start = start * samples_per_frame
        modifier.frame_scale = samples_per_frame
        obj["nedo_frames"] = len(positions)
        obj["nedo_cache_samples_per_frame"] = samples_per_frame
        obj["nedo_cache"] = modifier.filepath
        if fit_panels is not None:
            modifier.play_mode = "CUSTOM"
            modifier.frame_start = 0
            modifier.eval_frame = len(positions) - 1
            obj["nedo_fit_panels"] = list(fit_panels)
            obj["nedo_fit_anchor"] = start
            obj["nedo_fit_fps"] = fps
            obj["nedo_fit_signature"] = fit_signature(snapshot, unit)
            show_result(view_layer, garment, False)
            garment[FIT_RESULT] = obj
            show_fit_result(view_layer, garment)
            return obj
        previous = garment.get("nedo_result")
        if previous is not None:
            previous.hide_set(True, view_layer=view_layer)
            previous.hide_render = True
        garment["nedo_result"] = obj
        show_result(view_layer, garment, True)
        return obj
    except Exception:
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        raise


def fit_signature(snapshot, unit):
    digest = hashlib.sha256()
    for key in ("positions", "rest", "faces", "stitches"):
        digest.update(snapshot.arrays[key].tobytes())
    digest.update(struct.pack("<d", unit))
    return digest.hexdigest()


def show_fit_result(view_layer, garment):
    preview = garment[FIT_RESULT]
    show_result(view_layer, garment, False)
    for obj in garment.objects:
        if is_panel(obj, garment):
            obj.hide_set(True, view_layer=view_layer)
            obj.hide_render = True
    preview.hide_set(False, view_layer=view_layer)
    preview.hide_render = False


def discard_fit_result(view_layer, garment):
    show_result(view_layer, garment, False)
    del garment[FIT_RESULT]
