"""Sample a primary animated body and additional evaluated collision meshes."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from . import geometry


def is_collider(obj):
    return obj.type == "MESH" and geometry.PANEL_INDEX not in obj and "nedo_cache" not in obj


def largest_surface(faces):
    neighbors = defaultdict(set)
    for a, b, c in faces.tolist():
        neighbors[a].update((b, c))
        neighbors[b].update((a, c))
        neighbors[c].update((a, b))
    unseen = set(neighbors)
    largest = set()
    for first in sorted(neighbors):
        if first not in unseen:
            continue
        component = {first}
        todo = [first]
        while todo:
            found = neighbors[todo.pop()] - component
            component.update(found)
            todo.extend(found)
        unseen.difference_update(component)
        if len(component) > len(largest):
            largest = component
    return np.asarray(sorted(largest), dtype=np.int32)


def boundary_loops(faces):
    edge_uses = defaultdict(list)
    for a, b, c in faces.tolist():
        for start, end in ((a, b), (b, c), (c, a)):
            edge_uses[min(start, end), max(start, end)].append((start, end))
    outgoing = {}
    incoming = set()
    for uses in edge_uses.values():
        if len(uses) == 2 and uses[0] == uses[1][::-1]:
            continue
        if len(uses) != 1:
            raise ValueError("网格存在非流形边或相邻面朝向不一致")
        start, end = uses[0]
        if start in outgoing or end in incoming:
            raise ValueError("碰撞壳边界存在分叉")
        outgoing[start] = end
        incoming.add(end)
    if set(outgoing) != incoming:
        raise ValueError("碰撞壳边界无法闭合")
    loops = []
    for first in sorted(outgoing):
        if first not in outgoing:
            continue
        ring = [first]
        end = outgoing.pop(first)
        while end != first:
            ring.append(end)
            end = outgoing.pop(end)
        loops.append(np.asarray(ring, dtype=np.int32))
    return loops


@dataclass
class SkinShell:
    representatives: np.ndarray
    loops: list
    faces: np.ndarray

    @classmethod
    def build(cls, positions, source_faces):
        # Bind coincident UV seam vertices once in the starting pose. The
        # selected source vertices keep their evaluated positions on every pose.
        _, representatives, mapping = np.unique(
            np.round(positions, 5), axis=0, return_index=True, return_inverse=True,
        )
        faces = mapping.ravel()[source_faces]
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 0] != faces[:, 2]) & (faces[:, 1] != faces[:, 2])]
        if not len(faces):
            raise ValueError("焊接后没有有效的碰撞三角面")
        _, unique_faces = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        faces = faces[np.sort(unique_faces)]
        kept = largest_surface(faces)
        renumber = np.full(len(representatives), -1, dtype=np.int32)
        renumber[kept] = np.arange(len(kept), dtype=np.int32)
        faces = renumber[faces]
        faces = faces[(faces >= 0).all(axis=1)]
        loops = boundary_loops(faces)
        if loops:
            caps = [
                (end, start, len(kept) + index)
                for index, ring in enumerate(loops)
                for start, end in zip(ring, np.roll(ring, -1))
            ]
            faces = np.vstack((faces, np.asarray(caps, dtype=np.int32)))
        shell = cls(representatives[kept], loops, faces)
        vertices = shell.evaluate(positions).astype(np.float64)
        tri = (vertices - vertices.mean(axis=0))[faces]
        oriented_volume = np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
        if oriented_volume < 0:
            shell.faces = faces[:, ::-1].copy()
        return shell

    def evaluate(self, source_positions):
        vertices = source_positions[self.representatives]
        if self.loops:
            caps = [vertices[ring].mean(axis=0) for ring in self.loops]
            return np.vstack((vertices, caps))
        return vertices


class ColliderSampler:
    def __init__(self, settings, view_layer, unit):
        additional = settings.extra_colliders
        extras = [] if additional is None else sorted(
            (obj for obj in additional.all_objects if obj.type == "MESH" and obj != settings.collider),
            key=lambda obj: obj.name,
        )
        self.objects = [settings.collider, *extras]
        self.unit = unit
        self.seal_extras = settings.seal_extra_colliders
        for obj in self.objects:
            if obj.name not in view_layer.objects:
                raise ValueError(f"碰撞体 {obj.name} 不在当前视图层")
            garment = settings.active_garment
            if (not is_collider(obj) or (garment and obj == garment.get("nedo_mesh_source"))
                    or (garment and obj.name in garment.objects and obj != garment.get("nedo_remainder"))):
                raise ValueError(f"碰撞体 {obj.name} 须为衣物及烘焙结果之外的独立网格")
        self.signatures = []
        self.shells = []
        self.faces = None
        self.primary_faces = None

    def sample(self, depsgraph):
        first = self.faces is None
        points = []
        parts = []
        offset = 0
        for index, obj in enumerate(self.objects):
            topology = None if first else self.signatures[index]
            positions, faces, signature = geometry.collider_sample(obj, depsgraph, self.unit, topology)
            if first:
                shell = None
                if index and self.seal_extras:
                    try:
                        shell = SkinShell.build(positions, faces)
                    except ValueError as error:
                        raise ValueError(f"无法为附加网格 {obj.name} 生成碰撞壳 · {error}") from error
                self.signatures.append(signature)
                self.shells.append(shell)
            else:
                shell = self.shells[index]
            if shell is not None:
                positions = shell.evaluate(positions)
                faces = shell.faces
            if first:
                if index == 0:
                    self.primary_faces = faces
                parts.append(faces + offset if offset else faces)
                offset += len(positions)
            points.append(positions)
        if first:
            self.faces = np.concatenate(parts) if len(parts) > 1 else parts[0]
        combined = np.concatenate(points) if len(points) > 1 else points[0]
        return combined, points[0]
