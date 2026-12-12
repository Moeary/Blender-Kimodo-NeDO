# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the offline demonstration in a fresh Blender background process."""

import json
import sys
from pathlib import Path

import bpy
from mathutils.bvhtree import BVHTree
import numpy as np


def one(items):
    item, = list(items)
    return item


def surface(obj, depsgraph):
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.data
    points = [evaluated.matrix_world @ v.co for v in mesh.vertices]
    triangles = [tuple(face.vertices) for face in mesh.polygons]
    assert all(len(face) == 3 for face in triangles)
    return (np.asarray(points, dtype=np.float64),
            BVHTree.FromPolygons(points, triangles, all_triangles=True))


def compare(path, ref, body, body_faces, faces, pins, targets):
    """Report drift for a result produced from the supplied bridge input."""
    with np.load(path, allow_pickle=False) as z:
        points = z["positions"]
        if (points.dtype.kind != "f" or points.shape != ref.shape
                or not np.isfinite(points).all()):
            raise ValueError("Expected finite floating-point positions shaped (60, 144, 3)")
    delta = np.linalg.norm(points - ref, axis=-1) * 1000
    pin_error = np.max(np.abs(points[:, pins] - targets))
    hits = []
    for i, (cloth_frame, body_frame) in enumerate(zip(points, body), 1):
        cloth_tree = BVHTree.FromPolygons(cloth_frame.tolist(), faces.tolist(), all_triangles=True)
        body_tree = BVHTree.FromPolygons(body_frame.tolist(), body_faces.tolist(), all_triangles=True)
        if cloth_tree.overlap(body_tree):
            hits.append(i)
    print(f"Candidate v. 910C vertex distance in mm, mean {delta.mean():.6g}, peak {delta.max():.6g}")
    print(f"Maximum absolute pin error in m {pin_error:.6g}")
    print(f"Frames with cloth/collider triangle intersections {len(hits)}/60", hits)


def main():
    scene = bpy.context.scene
    root = Path(bpy.data.filepath).resolve().parent
    assert bpy.app.background and bpy.data.filepath
    assert (scene.frame_start, scene.frame_end) == (1, 60)
    assert scene.render.fps / scene.render.fps_base == 30
    assert not bpy.data.texts and not bpy.data.libraries
    assert not [p for p in bpy.utils.blend_paths() if p and not p.startswith("//")]
    for data in bpy.data.user_map():
        anim = getattr(data, "animation_data", None)
        assert not anim or not anim.drivers, data.name

    motion = json.loads((root / "bridge-motion.json").read_text(encoding="utf-8"))
    joints = np.asarray(motion["pose"], dtype=np.float64)
    assert joints.shape == (60, 30, 3) and np.isfinite(joints).all()
    with np.load(root / "bridge-input.npz", allow_pickle=False) as source:
        body = source["body_positions"].astype(np.float64)
        pins = source["pin_indices"]
        targets = source["pin_targets"]
        faces = source["faces"]
        body_faces = source["body_faces"]
        assert body.shape == (60, 42, 3) and pins.size == 12
        assert np.isclose(source["body_contact_radius"], .0055)
        assert np.isclose(source["cloth_contact_radius"], .002)
    with np.load(root / "bridge-reference.npz", allow_pickle=False) as result:
        cloth = result["positions"].astype(np.float64)
        assert cloth.shape == (60, 144, 3) and np.isfinite(cloth).all()
        assert np.array_equal(cloth[:, pins], targets)

    objects = scene.objects
    rig = one(o for o in objects if o.type == "ARMATURE")
    panel = one(o for o in objects if o.get("samples") == 60)
    proxy = one(o for o in objects if o.get("role", "").startswith("Collision proxy"))
    detail = one(o for o in objects if o.data == panel.data and o.parent and not o.modifiers)
    large = one(o for o in objects if o.data == proxy.data and o.parent)
    assert len(rig.pose.bones) == 30
    assert len(panel.data.shape_keys.key_blocks) == 60
    assert np.array_equal([tuple(p.vertices) for p in panel.data.polygons], faces)
    assert len(proxy.data.polygons) == 80
    assert detail.parent == large.parent

    worst = dict(joints=0., cloth=0., pins=0., collider=0., detail=0.)

    def measure(key, actual, expected):
        error = float(np.max(np.abs(actual - expected)))
        assert np.isfinite(error) and error <= 2e-6, (scene.frame_current, key, error)
        worst[key] = max(worst[key], error)

    for t in range(60):
        scene.frame_set(t + 1)
        graph = bpy.context.evaluated_depsgraph_get()
        r = rig.evaluated_get(graph)
        actual = np.array([r.matrix_world @ r.pose.bones[name].head for name in motion["names"]])
        measure("joints", actual, joints[t])
        world, cloth_tree = surface(panel, graph)
        sphere, sphere_tree = surface(proxy, graph)
        close, close_tree = surface(detail, graph)
        ball, ball_tree = surface(large, graph)
        measure("cloth", world, cloth[t])
        measure("pins", world[pins], targets[t])
        measure("collider", sphere, body[t])
        # Undo the display turn and magnification before comparing displacements.
        transform = np.array(detail.parent.evaluated_get(graph).matrix_world.to_3x3())
        assert np.allclose(transform.T @ transform, 5.1 ** 2 * np.eye(3), atol=2e-6)
        measure("detail", (close - ball[0]) @ np.linalg.inv(transform).T,
                cloth[t] - body[t, 0])
        assert not cloth_tree.overlap(sphere_tree), ("world intersection", t + 1)
        assert not close_tree.overlap(ball_tree), ("detail intersection", t + 1)
    print("60 frames verified. No cloth/collider triangle intersections in either view.")
    print("Maximum absolute coordinate errors in metres", worst)
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(args) > 1:
        raise ValueError("Pass at most one result NPZ after --")
    if args:
        compare(Path(args[0]), cloth, body, body_faces, faces, pins, targets)


if __name__ == "__main__":
    main()
