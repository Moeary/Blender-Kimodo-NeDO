"""Read supported MD garment PAC records and Wavefront OBJ into Blender-space data."""

from __future__ import annotations

from collections import defaultdict
from io import BytesIO
from math import dist, isfinite
from pathlib import Path
import re
import shlex
import struct
from zipfile import BadZipFile, ZipFile


_UINT = struct.Struct("<I")
_MAP = 22
_MAP_LIST = 20
_ARRAY = 21
_BYTES = 15
_MAX_ENTRY_BYTES = 256 * 1024 * 1024
_TEXTURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".tga"}
_DEFAULT_COLOR = (0.8, 0.8, 0.8, 1.0)


class _UnsupportedGarment(ValueError):
    pass


def _read_map(data):
    """PAC map has parallel name-length, type, and payload-length tables."""
    if not data:
        raise _UnsupportedGarment("PAC 字段表为空")
    count = data[0]
    offset = 1 + count * 6
    if offset > len(data):
        raise _UnsupportedGarment("PAC 字段表被截断")
    sizes = struct.unpack_from(f"<{count}I", data, 1 + count * 2)
    result = {}
    for index, size in enumerate(sizes):
        name_end = offset + data[1 + index]
        value_end = name_end + size
        if value_end > len(data):
            raise _UnsupportedGarment("PAC 字段超出记录边界")
        name = bytes(data[offset:name_end]).decode("ascii")
        if not name or name in result:
            raise _UnsupportedGarment("PAC 字段名称无效")
        result[name] = (data[1 + count + index], data[name_end:value_end])
        offset = value_end
    if offset != len(data):
        raise _UnsupportedGarment("PAC 字段长度与记录长度不符")
    return result


def _field(record, name, kinds=None):
    kind, data = record[name]
    if kinds is not None and kind not in kinds:
        raise _UnsupportedGarment(f"PAC 字段 {name} 的存储类型未知")
    return data


def _map(record, name):
    return _read_map(_field(record, name, (_MAP,)))


def _record_list(record, name):
    data = _field(record, name, (_MAP_LIST,))
    count = _UINT.unpack_from(data)[0]
    if count == 0 and len(data) == 4:
        return
    offset = 5 + count * 4
    if offset > len(data) or data[4] != _MAP:
        raise _UnsupportedGarment(f"PAC 列表 {name} 的格式未知")
    sizes = struct.unpack_from(f"<{count}I", data, 5)
    if offset + sum(sizes) != len(data):
        raise _UnsupportedGarment(f"PAC 列表 {name} 的记录长度不符")
    for size in sizes:
        yield _read_map(data[offset:offset + size])
        offset += size


def _integer(record, name):
    return _UINT.unpack(_field(record, name, (4, 5)))[0]


def _truth(record, name, default=True):
    if name not in record:
        return default
    data = _field(record, name, (1,))
    if len(data) != 1 or data[0] not in (0, 1):
        raise _UnsupportedGarment(f"PAC 布尔值 {name} 无效")
    return bool(data[0])


def _string(record, name, default=""):
    if name not in record:
        return default
    return bytes(_field(record, name, (_BYTES,))).decode("utf-8", errors="replace") or default


def _array_uint(record, name):
    data = _field(record, name, (_ARRAY,))
    count = _UINT.unpack_from(data)[0]
    if count == 0 and len(data) == 4:
        return []
    if len(data) != 5 + count * 4 or data[4] not in (4, 5):
        raise _UnsupportedGarment(f"PAC 索引数组 {name} 的格式未知")
    return [item[0] for item in struct.iter_unpack("<I", data[5:])]


def _vectors(record, name, layout, count):
    data = _field(record, name, (_BYTES,))
    if len(data) != struct.calcsize(layout) * count:
        raise _UnsupportedGarment(f"PAC 网格字段 {name} 的元素数量不符")
    return list(struct.iter_unpack(layout, data))


def _blender_xyz(point, scale):
    x, y, z = point
    return (x * scale, -z * scale, y * scale)


def _cad_lines(shape, vertex_count, *, inner):
    endpoints = [
        struct.unpack("<2f", _field(point, "v2Position", (10,)))
        for point in _record_list(shape, "listPoint")
    ]
    for line in _record_list(shape, "listLine"):
        mesh_points = _record_list(line, "listMeshPoint") if "listMeshPoint" in line else ()
        mesh_indices = [
            _integer(point, "uiMeshPointIndex") for point in mesh_points
        ]
        if any(index >= vertex_count for index in mesh_indices):
            raise _UnsupportedGarment("PAC 纸样线段引用的网格顶点越界")
        control_points = _record_list(line, "listPoint") if "listPoint" in line else ()
        points = [struct.unpack("<2f", _field(point, "v2Position", (10,))) for point in control_points]
        if not points:
            start = _integer(line, "uiStartPointIndex")
            end = _integer(line, "uiEndPointIndex")
            if start < len(endpoints) and end < len(endpoints):
                points = [endpoints[start], endpoints[end]]
        yield {
            "name": _string(line, "qsNameUTF8"),
            "inner": inner,
            "hole": _truth(shape, "bHole", False),
            "line_type": _integer(line, "iLineType"),
            "control_points_local": [(x * 0.001, y * 0.001) for x, y in points],
            "mesh_vertex_indices": mesh_indices,
        }


def _read_fabrics(root):
    materials = []
    for index, fabric in enumerate(_record_list(root, "listFabric")):
        name = _string(fabric, "qsFabricNameUTF8", f"Fabric {index + 1}")
        color = _DEFAULT_COLOR
        colorway = _map(fabric, "mapColorwayInfo")
        colorways = list(_record_list(colorway, "listColorwayInfo"))
        if colorways:
            active = _integer(colorway, "uiCurrentColorwayIndex") if "uiCurrentColorwayIndex" in colorway else 0
            front = next(_record_list(colorways[min(active, len(colorways) - 1)], "listFaceMaterial"), None)
            if front and "v4Diffuse" in front:
                color = struct.unpack("<4f", _field(front, "v4Diffuse", (12,)))
        physical = _map(fabric, "mapPhysical")
        coefficients = {}
        for key in ("fDensity", "fFriction", "fThickness", "fSuK", "fSvK", "fHK", "fBuK", "fBvK",
                    "fBhK", "fBuLR", "fBvLR", "fBhLR", "fBucklingStiffnessU", "fBucklingStiffnessV",
                    "fBucklingStiffnessH", "fIDS"):
            if key in physical:
                coefficients[key] = struct.unpack("<f", _field(physical, key, (6,)))[0]
        preset = _string(physical, "qsPhysicalPropertyNameUTF8")
        materials.append({"name": name, "color": color, "md_properties": coefficients, "md_fabric_preset": preset})
    return materials


def _read_panel(record, number, material_count, version=1000):
    shape = _map(record, "mapFabricShape2D")
    mesh = _map(shape, "mapMesh2D")
    count = _integer(mesh, "uiVertexCount2D")
    three_d_count = (_integer(_map(record, "mapMesh3D"), "uiVertexCount3D")
                     if version == 1000 else len(_field(record, "baPosition3D", (_BYTES,))) // 12)
    if count < 3 or count != three_d_count:
        raise _UnsupportedGarment("PAC 的 2D 与 3D 网格顶点不能一一对应")
    drape = _vectors(record, "baPosition3D", "<3f", count)
    rest = _vectors(mesh, "baRest", "<2f", count)
    faces = _vectors(mesh, "baTri", "<3I", _integer(mesh, "uiTriangleCount"))
    if not faces or any(len(set(face)) != 3 or max(face) >= count for face in faces):
        raise _UnsupportedGarment("PAC 的三角形顶点索引无效")
    if not all(isfinite(value) for points in (drape, rest) for point in points for value in point):
        raise _UnsupportedGarment("PAC 网格包含无效坐标")

    material = _integer(shape, "iFabricIndex")
    if material_count and material >= material_count:
        raise _UnsupportedGarment("PAC 衣片引用的面料编号越界")
    element = _map(record, "mapElement")
    dynamics = _map(record, "mapPatternDynamics")
    name = _string(element, "qsNameUTF8", f"Pattern {number + 1}")
    panel = {
        "name": name,
        "vertices": [_blender_xyz(point, 0.001) for point in drape],
        "rest_vertices": [(x * 0.001, y * 0.001, 0.0) for x, y in rest],
        "faces": faces,
        "face_materials": [material] * len(faces) if material_count else [0] * len(faces),
        "md_pattern_id": _integer(element, "uiID"),
        "md_layer": _integer(dynamics, "iLayer"),
    }
    for values, field, key in ((record, "fEdgeLength", "md_particle_distance_mm"),
                               (dynamics, "fAdditionalCollisionThickness", "md_collision_extra_mm")):
        if field in values:
            value = struct.unpack("<f", _field(values, field, (6,)))[0]
            if isfinite(value):
                panel[key] = value
    boundary = list(_cad_lines(_map(record, "mapShape2D"), count, inner=False))
    inner = [
        line
        for inner_shape in _record_list(record, "listInnerShape")
        for line in _cad_lines(inner_shape, count, inner=True)
    ]
    panel["cad"] = {"outer_lines": boundary, "inner_lines": inner}
    if version == 1001:
        matrix = struct.unpack("<9f", _field(shape, "m3LtoUV", (13,)))
        tex = _vectors(mesh, "baTex", "<2f", count)
        if (not all(map(isfinite, matrix)) or abs(matrix[2]) > 1e-6
                or abs(matrix[5]) > 1e-6 or abs(matrix[8] - 1) > 1e-6):
            raise _UnsupportedGarment("PAC UV 变换不是已验证的仿射格式")
        coords = [((x * matrix[0] + y * matrix[3] + matrix[6]) * .001,
                   (x * matrix[1] + y * matrix[4] + matrix[7]) * .001) for x, y in tex]
        if not all(isfinite(value) for uv in coords for value in uv):
            raise _UnsupportedGarment("PAC UV 包含无效坐标")
        panel["uvs"] = [tuple(coords[index] for index in face) for face in faces]
    return panel


def _read_seams(editor, panels, warnings):
    groups = _map(editor, "mapSeamLinePairGroup")
    seams = []
    stitched = set()
    unevaluated = 0
    for index, group in enumerate(_record_list(groups, "listSeamLinePairGroup")):
        group_pairs = _map(group, "mapSeamLinePairList")
        group_properties = {}
        if group.get("mapSeamLinePairProperty", (None,))[0] == _MAP:
            try:
                group_properties = _map(group, "mapSeamLinePairProperty")
            except (_UnsupportedGarment, UnicodeDecodeError):
                warnings.append(f"MD 缝线组 {index + 1} 的可选属性无法读取。")
        for pair in _record_list(group_pairs, "listSeamLinePair"):
            if not _truth(pair, "bActive"):
                continue
            sides = []
            for key in ("mapSeamLine0", "mapSeamLine1"):
                seam_line = _map(pair, key)
                panel_index = _integer(_map(seam_line, "mapParamLine"), "uiSelfIndex")
                indices = _array_uint(seam_line, "arrMeshPointIndex")
                if panel_index >= len(panels):
                    raise _UnsupportedGarment("PAC 缝线引用的衣片编号越界")
                if any(vertex >= len(panels[panel_index]["vertices"]) for vertex in indices):
                    raise _UnsupportedGarment("PAC 缝线引用的顶点编号越界")
                sides.append([(panel_index, vertex) for vertex in indices])
            if not sides[0] or len(sides[0]) != len(sides[1]):
                unevaluated += 1
                continue
            properties = {}
            for name in ("fRestSineAngle", "fBKScale"):
                kind, data = pair.get(name, group_properties.get(name, (None, b"")))
                if kind == 6 and len(data) == 4:
                    value = struct.unpack("<f", data)[0]
                    if isfinite(value):
                        properties[name] = value
            kind, data = group_properties.get("enSeamOn3D", (None, b""))
            if kind in (4, 5) and len(data) == 4:
                properties["enSeamOn3D"] = _UINT.unpack(data)[0]
            seams.append({"group_index": index, "side_a": sides[0], "side_b": sides[1],
                          "md_properties": properties})
            # Both cached chains are already oriented for pairwise sewing.
            for a, b in zip(*sides):
                if a != b:
                    stitched.add(tuple(sorted((a, b))))
    if unevaluated:
        warnings.append(f"跳过 {unevaluated} 条缺少成对网格顶点的 MD 缝线。")
    return sorted(stitched), seams


def _companion_atlas(path):
    candidates = []
    for folder in (path.parent, *(entry for entry in path.parent.iterdir() if entry.is_dir())):
        for image in folder.iterdir():
            if image.is_file() and image.suffix.lower() in _TEXTURE_SUFFIXES and image.stem.lower() == "1001_basecolor":
                candidates.append(image)
    return str(candidates[0].resolve()) if len(candidates) == 1 else None


def _companion_udim(path):
    """Use one unambiguous set of sibling diffuse tiles, beginning with 1001."""
    sets = defaultdict(dict)
    for file in path.parent.iterdir():
        if not file.is_file() or file.suffix.lower() not in _TEXTURE_SUFFIXES:
            continue
        match = re.fullmatch(r"(.*(?:diffuse|basecolor)[_.-])(1[0-9]{3})", file.stem, re.IGNORECASE)
        if match:
            prefix, number = match.groups()
            sets[(prefix, file.suffix)][int(number)] = file.resolve()
    candidates = [(prefix, suffix, paths) for (prefix, suffix), paths in sets.items() if 1001 in paths]
    if len(candidates) != 1:
        return None
    prefix, suffix, paths = candidates[0]
    return {"template": str(paths[1001].with_name(prefix + "<UDIM>" + suffix)),
            "first": str(paths[1001]), "numbers": sorted(paths)}


def _native_result(path, pac):
    root = _read_map(memoryview(pac))
    version = _integer(root, "uiVersion")
    if version not in (1000, 1001):
        raise _UnsupportedGarment(f"PAC 版本 {version} 尚未验证")
    editor = _map(root, "mapPatternEditor")
    records = _map(editor, "mapPatternList")
    materials = _read_fabrics(root)
    panels = [
        _read_panel(record, index, len(materials), version)
        for index, record in enumerate(_record_list(records, "listPattern"))
    ]
    if not panels:
        raise _UnsupportedGarment("PAC 中没有带网格的衣片")
    all_rest = [vertex for panel in panels for vertex in panel["rest_vertices"]]
    low_x = min(point[0] for point in all_rest)
    low_y = min(point[1] for point in all_rest)
    span = max(max(point[0] for point in all_rest) - low_x, max(point[1] for point in all_rest) - low_y)
    if span <= 0:
        raise _UnsupportedGarment("PAC 纸样的 2D 范围无效")
    # The MD10 unified 1001 atlas uses a square and three percent of padding.
    factor = 0.94 / span
    if version == 1000:
        for panel in panels:
            uvs = [(0.03 + (x - low_x) * factor, 0.03 + (y - low_y) * factor) for x, y, _ in panel["rest_vertices"]]
            panel["uvs"] = [tuple(uvs[index] for index in face) for face in panel["faces"]]
    warnings = []
    stitches, seams = _read_seams(editor, panels, warnings)
    companion = _companion_obj(path)
    atlas = _companion_atlas(path) if version == 1000 and companion and _is_clo_obj(companion) else None
    if atlas:
        for material in materials:
            material["base_color_texture"] = atlas
        warnings.append("使用同目录 CLO 导出的 1001_BaseColor 贴图。")
    if version == 1001:
        tiles = _companion_udim(path)
        if tiles:
            for material in materials:
                material["base_color_udim"] = tiles
        else:
            warnings.append("已恢复 PAC 原始 UV，使用文件内的面料颜色。")
    return {
        "name": path.stem,
        "panels": panels,
        "stitches": stitches,
        "seam_groups": seams,
        "materials": materials,
        "warnings": warnings,
        "source": "md10-pac" if version == 1000 else "md1001-pac",
    }


def _archive_entry(archive, suffix):
    entries = [info for info in archive.infolist() if Path(info.filename).suffix.lower() == suffix and not info.is_dir()]
    if len(entries) != 1:
        raise _UnsupportedGarment(f"工程中需要恰好一个 {suffix} 衣物条目，实际有 {len(entries)} 个")
    if entries[0].file_size > _MAX_ENTRY_BYTES:
        raise _UnsupportedGarment(f"{suffix} 条目超过支持的大小")
    return archive.read(entries[0])


def _read_pac(path):
    if path.suffix.lower() == ".pac":
        if path.stat().st_size > _MAX_ENTRY_BYTES:
            raise _UnsupportedGarment("PAC 文件超过支持的大小")
        return path.read_bytes()
    with ZipFile(path) as archive:
        if path.suffix.lower() == ".zpac":
            return _archive_entry(archive, ".pac")
        payload = _archive_entry(archive, ".zpac")
    with ZipFile(BytesIO(payload)) as archive:
        return _archive_entry(archive, ".pac")


def _companion_obj(path):
    same_stem = path.with_suffix(".obj")
    if same_stem.is_file():
        return same_stem
    files = [entry for entry in path.parent.iterdir() if entry.is_file()]
    objs = [entry for entry in files if entry.suffix.lower() == ".obj"]
    projects = [entry for entry in files if entry.suffix.lower() in {".zprj", ".zpac", ".pac"}]
    if len(objs) == len(projects) == 1:
        return objs[0]
    return None


def _is_clo_obj(path):
    with path.open("rb") as stream:
        return b"clo virtual fashion" in stream.read(4096).lower()


def _material_library(path):
    materials = {}
    active = None
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            fields = line.split("#", 1)[0].split(None, 1)
            if len(fields) < 2:
                continue
            key, value = fields
            value = value.strip()
            if key == "newmtl" and value:
                active = {"name": value, "color": _DEFAULT_COLOR}
                materials[value] = active
            elif active is not None and key == "Kd":
                color = tuple(float(item) for item in value.split()[:3])
                if len(color) == 3 and all(isfinite(item) for item in color):
                    active["color"] = (*color, active["color"][3])
            elif active is not None and key in {"d", "Tr"}:
                alpha = float(value.split()[-1])
                if isfinite(alpha):
                    active["color"] = (*active["color"][:3], alpha if key == "d" else 1.0 - alpha)
            elif active is not None and key == "map_Kd" and value:
                raw_path = path.parent / value.strip('"')
                if not raw_path.is_file():
                    tokens = shlex.split(value, posix=False)
                    for index, token in enumerate(tokens):
                        if not token.startswith("-"):
                            candidate = path.parent / " ".join(tokens[index:]).strip('"')
                            if candidate.is_file():
                                raw_path = candidate
                                break
                if raw_path.is_file():
                    active["base_color_texture"] = str(raw_path.resolve())
    return materials


def _obj_index(token, size):
    index = int(token)
    if index == 0 or not -size <= index <= size:
        raise ValueError(f"OBJ 索引 {index} 超出范围")
    return index - 1 if index > 0 else size + index


def _polygon_triangles(corners, positions):
    if len(corners) == 3:
        yield tuple(corners)
        return
    points = [positions[vertex] for vertex, _ in corners]
    # Use the most stable projection of the polygon's Newell normal.
    normal = [sum((a[(axis + 1) % 3] - b[(axis + 1) % 3]) * (a[(axis + 2) % 3] + b[(axis + 2) % 3])
                  for a, b in zip(points, points[1:] + points[:1])) for axis in range(3)]
    axis = max(range(3), key=lambda i: abs(normal[i]))
    if normal[axis] == 0:
        raise ValueError("OBJ 多边形面积为零")
    projected = [(point[(axis + 1) % 3], point[(axis + 2) % 3]) for point in points]
    direction = 1 if normal[axis] > 0 else -1

    def cross(a, b, c):
        ax, ay = projected[a]
        bx, by = projected[b]
        cx, cy = projected[c]
        return direction * ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))

    active = list(range(len(corners)))
    while len(active) > 3:
        for i, b in enumerate(active):
            a, c = active[i - 1], active[(i + 1) % len(active)]
            if cross(a, b, c) <= 0:
                continue
            if any(cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0
                   for p in active if p not in (a, b, c)):
                continue
            yield (corners[a], corners[b], corners[c])
            del active[i]
            break
        else:
            raise ValueError("OBJ 多边形无法三角化")
    yield tuple(corners[index] for index in active)


def _obj_result(path, scale):
    if not isfinite(scale) or scale <= 0:
        raise ValueError("OBJ 单位比例必须是有限正数")
    vertices = []
    uvs = []
    grouped_faces = defaultdict(list)
    materials_by_name = {}
    material = "Default"
    group = path.stem
    object_name = ""
    clo_obj = _is_clo_obj(path)
    warnings = []
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line_number, line in enumerate(stream, start=1):
            fields = line.split("#", 1)[0].split(None, 1)
            if len(fields) < 2:
                continue
            key, value = fields
            try:
                if key == "v":
                    point = tuple(float(word) for word in value.split()[:3])
                    if len(point) != 3 or not all(isfinite(coord) for coord in point):
                        raise ValueError("顶点坐标无效")
                    vertices.append(_blender_xyz(point, scale))
                elif key == "vt":
                    uv = tuple(float(word) for word in value.split()[:2])
                    if len(uv) != 2 or not all(isfinite(coord) for coord in uv):
                        raise ValueError("UV 坐标无效")
                    uvs.append(uv)
                elif key == "o":
                    object_name = value.strip()
                    group = object_name
                elif key == "g":
                    group = f"{object_name}/{value.strip()}" if object_name else value.strip()
                elif key == "usemtl":
                    material = value.strip()
                elif key == "mtllib":
                    mtl_file = path.parent / value.strip().strip('"')
                    library_files = [mtl_file] if mtl_file.is_file() else [path.parent / name.strip('"') for name in shlex.split(value, posix=False)]
                    for library in library_files:
                        if library.is_file():
                            materials_by_name.update(_material_library(library))
                        else:
                            warnings.append(f"找不到 OBJ 材质库 {library.name}。")
                elif key == "f":
                    corners = []
                    for vertex in value.split():
                        indices = vertex.split("/")
                        vertex_index = _obj_index(indices[0], len(vertices))
                        uv_index = _obj_index(indices[1], len(uvs)) if len(indices) > 1 and indices[1] else None
                        corners.append((vertex_index, uv_index))
                    if len(corners) < 3 or len({vertex for vertex, _ in corners}) != len(corners):
                        raise ValueError("面顶点数量不足或重复")
                    group_key = (group, material if clo_obj else "")
                    for face in _polygon_triangles(corners, vertices):
                        grouped_faces[group_key].append((face, material))
            except ValueError as exc:
                raise ValueError(f"{path.name} 第 {line_number} 行: {exc}") from exc

    if not grouped_faces:
        raise ValueError(f"{path.name} 没有可导入的 OBJ 三角形")
    used_materials = dict.fromkeys(material for group in grouped_faces.values() for _, material in group)
    material_indices = dict(zip(used_materials, range(len(used_materials))))
    atlas = _companion_atlas(path) if clo_obj else None
    materials = []
    for name in used_materials:
        info = materials_by_name.get(name, {"name": name, "color": _DEFAULT_COLOR})
        if atlas:
            info.setdefault("base_color_texture", atlas)
        materials.append(info)
    panels = []
    for (group, tag), data in grouped_faces.items():
        used_vertices = sorted({index for face, _ in data for index, _ in face})
        local_index = {index: local for local, index in enumerate(used_vertices)}
        name = f"{group} · {tag}" if tag else group
        panel = {
            "name": name,
            "vertices": [vertices[index] for index in used_vertices],
            "faces": [tuple(local_index[index] for index, _ in face) for face, _ in data],
            "face_materials": [material_indices[material] for _, material in data],
        }
        if any(uv is not None for face, _ in data for _, uv in face):
            panel["uvs"] = [tuple(uvs[uv] if uv is not None else (0.0, 0.0) for _, uv in face) for face, _ in data]
        panels.append(panel)
    warnings.append("OBJ 只提供网格、UV 和材质。纸样原长与缝线需从 MD 工程取得或在编辑器中设置。")
    return {"name": path.stem, "panels": panels, "stitches": [], "materials": materials, "warnings": warnings, "source": "obj"}


def load_garment(path, obj_scale=0.01):
    """Import one garment with vertex coordinates in meters and Z up."""
    path = Path(path).expanduser().resolve()
    extension = path.suffix.lower()
    if not path.is_file():
        raise FileNotFoundError(path)
    if extension == ".obj":
        return _obj_result(path, obj_scale)
    if extension not in {".zprj", ".zpac", ".pac"}:
        raise ValueError(f"不支持衣服文件类型 {extension or path.name}")
    try:
        return _native_result(path, _read_pac(path))
    except (_UnsupportedGarment, KeyError, BadZipFile, struct.error, UnicodeError, NotImplementedError, RuntimeError) as exc:
        companion = _companion_obj(path)
        if companion is None:
            raise ValueError(f"无法读取 {path.name} 的 MD 衣片数据，也找不到配套 OBJ。{exc}") from exc
        fallback = _obj_result(companion, obj_scale)
        fallback["name"] = path.stem
        fallback["source"] = "paired-obj"
        fallback["warnings"].insert(0, f"MD 工程读取失败，已使用配套 {companion.name}。{exc}")
        return fallback
