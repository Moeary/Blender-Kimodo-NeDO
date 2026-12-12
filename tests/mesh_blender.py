"""Run in a fresh background Blender session with --python-exit-code 1."""
from pathlib import Path
import sys

import bpy
import numpy as np

if not bpy.app.background or bpy.data.filepath:
    raise RuntimeError("This test requires a clean background session")
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root if (root / "kimodo_nedo").is_dir() else root.parent))
import kimodo_nedo
from kimodo_nedo.cloth import fit_validation, geometry

kimodo_nedo.register()
bpy.context.window.scene = bpy.data.scenes.new("Conversion test")
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 4, 100
scene.render.fps = 24
scene.unit_settings.scale_length = .1
s = scene.kn_cloth
s.use_scene_range = True
assert bpy.ops.kncloth.short_range() == {"FINISHED"}
assert (s.frame_start, s.frame_end, scene.frame_end) == (4, 51, 100)

# Two quads with a split UV seam. A third material region crosses the cloth.
mesh = bpy.data.meshes.new("combined")
mesh.from_pydata([(-2,0,3), (0,0,3), (0,0,0), (-2,0,0), (0,0,3), (2,0,3), (2,0,0), (0,0,0),
                  (-1,-1,1), (1,-1,1), (0,1,1.5)], [], [(0,3,2,1), (4,7,6,5), (8,10,9)])
mesh.update()
obj = bpy.data.objects.new("MMD mesh", mesh)
scene.collection.objects.link(obj)
obj.scale.x = -1.2
obj.shape_key_add(name="Basis")
morph = obj.shape_key_add(name="fit")
for v in morph.data:
    v.co.y += .34
for frame, value in [(1, 0.), (4, 1.)]:
    morph.value = value
    morph.keyframe_insert(data_path="value", frame=frame)
for material in ("fabric", "skin"):
    mesh.materials.append(bpy.data.materials.new(material))
mesh.polygons[2].material_index = 1
uv = mesh.uv_layers.new(name="Fabric UV")
uv.uv.foreach_set("vector", np.linspace(.01, .99, 22, dtype=np.float32))
obj.vertex_groups.new(name="held").add([0,1,4,5], 1., "REPLACE")
bpy.context.view_layer.update()
geometry.make_active(bpy.context, [obj])
assert bpy.ops.kncloth.use_body() == {"FINISHED"}
scene.frame_set(9)
assert bpy.ops.kncloth.from_mesh(scope="MATERIAL", pin_mode="GROUP", pin_group="held") == {"FINISHED"}
garment = s.active_garment
panel = next(o for o in garment.objects if geometry.is_panel(o, garment))
assert obj.hide_get() and obj.hide_render and not panel.hide_get()
assert s.collider == garment["nedo_remainder"]
assert len(s.collider.data.shape_keys.key_blocks["fit"].data) == 3
assert len(mesh.polygons) == 3 and len(mesh.shape_keys.key_blocks["fit"].data) == 11
assert panel.data.uv_layers.active.name == "Fabric UV"
snap = geometry.snapshot_cloth(garment, .1)
assert len(snap.arrays["rest"]) == 6 and len(snap.arrays["pin_indices"]) == 3
assert snap.materials == [mesh.materials[0]]
assert np.allclose(snap.arrays["rest"][:, 1], .034)
assert np.isclose(np.max(snap.uv), uv.uv[7].vector[1])
assert scene.frame_current == 4
assert bpy.ops.kncloth.show_source() == {"FINISHED"}
assert not obj.hide_get() and s.collider.hide_get() and panel.hide_get()
scene.frame_set(9)
assert bpy.ops.kncloth.check_initial_fit(locate=True) == {"FINISHED"}
assert bpy.context.mode == "EDIT_MESH" and scene.frame_current == 4
assert bpy.context.active_object == panel and bpy.context.object.data.total_face_sel > 0
bpy.ops.mesh.select_all(action="SELECT")
assert bpy.ops.kncloth.tack_points(permanent=True) == {"FINISHED"}
assert bpy.ops.kncloth.tack_points(permanent=True, remove=True) == {"FINISHED"}
bpy.ops.object.mode_set(mode="OBJECT")
assert not geometry.selected_group(panel, geometry.PIN_GROUP)

# Finite output can still be a failed solve, including intermediate samples.
start = snap.arrays["positions"]
bad = start.copy()
bad[0, 0] += 10.
try:
    fit_validation.check_mesh_motion(snap.arrays, [start, start], 4, [bad])
except ValueError as error:
    assert "4.5" in str(error)
else:
    raise AssertionError("Exploded half frame was accepted")
kimodo_nedo.unregister()
kimodo_nedo.register()
assert bpy.ops.kncloth.from_mesh.get_rna_type()
print("MESH_CONVERSION_OK")
