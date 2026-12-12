"""Check the starting arrangement before giving it to the contact solver."""

import numpy as np
from mathutils.bvhtree import BVHTree


def edges_cross_triangle(source, target):
    """Test open edge segments against a non-coplanar triangle."""
    direction = np.roll(source, -1, axis=1) - source
    edge_a = target[:, 1] - target[:, 0]
    edge_b = target[:, 2] - target[:, 0]
    perpendicular = np.cross(direction, edge_b[:, None])
    determinant = np.einsum("nij,nj->ni", perpendicular, edge_a)
    nonparallel = np.abs(determinant) > 1e-12
    inverse = np.divide(1.0, determinant, out=np.zeros_like(determinant), where=nonparallel)
    offset = source - target[:, :1]
    u = np.einsum("nij,nij->ni", offset, perpendicular) * inverse
    cross = np.cross(offset, edge_a[:, None])
    v = np.einsum("nij,nij->ni", direction, cross) * inverse
    distance = np.einsum("nj,nij->ni", edge_b, cross) * inverse
    inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.000001)
    return (nonparallel & inside & (distance > 1e-5) & (distance < .99999)).any(axis=1)


def crossing_pairs(cloth, cloth_faces, body=None, body_faces=None):
    """Yield intersecting face pairs, ignoring connected edges and touching endpoints."""
    cloth_tree = BVHTree.FromPolygons(cloth.tolist(), cloth_faces.tolist(), all_triangles=True)
    self_contact = body is None
    if self_contact:
        other_tree, body, body_faces = cloth_tree, cloth, cloth_faces
    else:
        other_tree = BVHTree.FromPolygons(body.tolist(), body_faces.tolist(), all_triangles=True)
    pairs = np.asarray(cloth_tree.overlap(other_tree), dtype=np.int32).reshape((-1, 2))
    if self_contact:
        pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    for start in range(0, len(pairs), 40000):
        indices = pairs[start:start + 40000]
        left, right = cloth_faces[indices[:, 0]], body_faces[indices[:, 1]]
        if self_contact:
            separate = ~(left[:, :, None] == right[:, None, :]).any(axis=(1, 2))
            indices = indices[separate]
            left, right = left[separate], right[separate]
        a = cloth[left].astype(np.float64)
        b = body[right].astype(np.float64)
        yield indices[edges_cross_triangle(a, b) | edges_cross_triangle(b, a)]


def count_crossings(cloth, cloth_faces, body=None, body_faces=None):
    return sum(len(batch) for batch in crossing_pairs(cloth, cloth_faces, body, body_faces))


def guard_skin_sample(cloth, faces, guide, body, body_faces):
    """Roll back new intersections locally, never increasing either crossing count."""
    def contacts(points):
        external = {tuple(pair) for batch in crossing_pairs(points, faces, body, body_faces) for pair in batch}
        internal = {tuple(pair) for batch in crossing_pairs(points, faces) for pair in batch}
        return external, internal

    active = contacts(cloth)
    if not any(active):
        return 0, 0, 0
    base = contacts(guide)
    extra = [found - source for found, source in zip(active, base)]
    best = cloth
    counts = tuple(map(len, active))
    affected = set()
    for _ in range(4):
        if not any(extra):
            break
        affected.update(i for i, _ in extra[0])
        affected.update(i for pair in extra[1] for i in pair)
        indices = np.unique(faces[list(affected)])
        trial = cloth.copy()
        trial[indices] = guide[indices]
        updated = contacts(trial)
        new_counts = tuple(map(len, updated))
        if all(a <= b for a, b in zip(new_counts, counts)) and new_counts != counts:
            best, counts = trial, new_counts
        extra = [found - source for found, source in zip(updated, base)]
    changed = int(np.count_nonzero(np.any(best != cloth, axis=1)))
    if changed:
        cloth[:] = best
    return changed, *counts


def check_mesh_motion(arrays, positions, start, half_frames=None):
    """Reject finite but divergent trajectories before replacing a cache."""
    edges = arrays["faces"][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    a, b = np.unique(np.sort(edges, axis=1), axis=0).T
    initial = arrays["positions"]
    length = np.linalg.norm(initial[a] - initial[b], axis=1)
    # Absolute floors keep tiny UV seam details from triggering on float noise.
    limits = np.minimum(np.maximum(.02, 5 * length), np.maximum(.002, 25 * length))
    for track, offset in ((positions, 0), (half_frames, .5)):
        if track is None:
            continue
        for row, sample in enumerate(track):
            distance = np.linalg.norm(sample[a] - sample[b], axis=1)
            if np.any(distance > limits):
                frame = start + row + offset
                raise ValueError(f"第 {frame:g} 帧布边异常拉伸，未覆盖缓存。请保护细小三角面或增加子步")
