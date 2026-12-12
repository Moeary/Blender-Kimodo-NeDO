"""Use a real Kimodo clip to move a collider, then compare pinned NeDO vertices in Blender."""
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

if not bpy.app.background or bpy.data.filepath:
    raise RuntimeError("Use a clean background process")

args = sys.argv[sys.argv.index("--") + 1:]
output = Path(args[0]).resolve()
output.mkdir(parents=True, exist_ok=True)
root = Path(args[1]).resolve() if len(args) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import kimodo_nedo
from kimodo_nedo import motion


def world_vertices(obj):
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return np.array([mesh.matrix_world @ v.co for v in mesh.data.vertices])


def verify():
    scene = bpy.data.scenes.new("Motion drives cloth")
    bpy.context.window.scene = scene
    scene.render.fps = 30
    scene.render.fps_base = 1
    scene.frame_set(1)
    action = scene.kn_motion
    action.mode = "TEXT"
    action.prompt = "A person walks forward."
    action.duration, action.steps, action.seed = 2, 30, 123
    action.start_frame, action.output_fps = 1, 30
    assert bpy.ops.knmotion.generate() == {"FINISHED"}
    started = time.monotonic()
    while motion._pending is not None:
        motion.finish_request()
        if time.monotonic() - started > 360:
            motion.stop()
            raise TimeoutError("Motion request timed out")
        time.sleep(.15)
    assert action.preview, action.status
    assert bpy.ops.knapi.sync_range() == {"FINISHED"}
    cloth = scene.kn_cloth
    assert (cloth.frame_start, cloth.frame_end) == (1, 60)
    cloth.cache_directory = str(output)
    cloth.iterations, cloth.substeps = 8, 8
    cloth.half_frame_cache = False
    scene.frame_set(1)

    # Only translation is copied, so the correct pin displacement can be derived
    # independently from the evaluated Chest bone at every frame.
    rig = action.preview
    center = rig.matrix_world @ rig.pose.bones["Chest"].head
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=.10, location=center)
    body = bpy.context.object
    body.name = "Chest proxy"
    link = body.constraints.new("COPY_LOCATION")
    link.target, link.subtarget = rig, "Chest"
    bpy.context.view_layer.update()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=11, y_subdivisions=11, size=.24,
                                    location=center + Vector((0, .12, .11)))
    fabric = bpy.context.object
    pins = [v.index for v in fabric.data.vertices if v.co.y < -.119]
    assert len(pins) == 12
    fabric.vertex_groups.new(name="edge").add(pins, 1., "REPLACE")
    bpy.context.view_layer.update()
    assert bpy.ops.kncloth.from_mesh(scope="ALL", fit_mode="FREE", pin_mode="GROUP",
                                     pin_group="edge") == {"FINISHED"}
    cloth.collider, cloth.without_collider, cloth.pin_surface = body, False, True
    assert bpy.ops.kncloth.solve() == {"FINISHED"}
    result = cloth.active_garment["nedo_result"]
    positions, chests = [], []
    for frame in range(1, 61):
        scene.frame_set(frame)
        positions.append(world_vertices(result))
        chests.append(tuple(rig.matrix_world @ rig.pose.bones["Chest"].head))
    points = np.stack(positions)
    assert points.shape == (60, 144, 3) and np.isfinite(points).all()
    expected = np.array(chests) - chests[0]
    diff = (points - points[:1]) - expected[:, None, :]
    error = np.max(np.abs(diff[:, pins]))
    displacement = np.linalg.norm(expected, axis=-1).max()
    assert error < 2e-5, error
    assert displacement > .05 and np.abs(diff).max() > .01
    assert bpy.ops.knmotion.discard() == {"CANCELLED"}
    assert action.preview == link.target
    assert bpy.ops.knmotion.keep() == {"FINISHED"}
    assert action.source == link.target and not action.preview
    print("PASS bridge", dict(frames=len(points), vertices=points.shape[1],
                              chest_motion_m=float(displacement), max_pin_error_m=float(error)))


kimodo_nedo.register()
try:
    verify()
finally:
    kimodo_nedo.unregister()
