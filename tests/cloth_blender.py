"""Background-only integration test. After -- pass output folder and optional add-on root."""
import json
from pathlib import Path
import shutil
import struct
import sys

import bpy
import numpy as np

if not bpy.app.background or bpy.data.filepath:
    raise RuntimeError("Requires a background process without an opened file")
args = sys.argv[sys.argv.index("--")+1:]
out = Path(args[0]).resolve()
root = Path(args[1]).resolve() if len(args)>1 else Path(__file__).resolve().parents[1]
out.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(root))
import kimodo_nedo
from kimodo_nedo.cloth import jobs

assert Path(kimodo_nedo.__file__).resolve().parents[1] == root
kimodo_nedo.register()
bake = jobs.WorkerJob.bake


def capture(job):
    shutil.copyfile(job.input_path, out / (case + "_input.npz"))
    shutil.copyfile(job.output_path, out / (case + "_result.npz"))
    print(job.log_path.read_text(encoding="utf-8"))
    return bake(job)


jobs.WorkerJob.bake = capture
cases = ("pinned", "sphere", "dense", "long", "long2x")
if len(args)>2:
    assert args[2] in cases
    cases = [args[2]]
for case in cases:
    half = not case.startswith("long")
    rate = 2 if half else 1
    frames = {"dense":10,"long":48,"long2x":48}.get(case,4)
    cuts = 24 if case in ("dense","long","long2x") else 9
    scene = bpy.data.scenes.new("HTTP " + case)
    bpy.context.window.scene = scene
    scene.render.fps = 24
    scene.frame_set(1)
    s = scene.kn_cloth
    s.use_scene_range = False
    s.frame_start, s.frame_end = 1, frames
    s.iterations, s.substeps = 8, (8 if case=="pinned" else 7)
    s.cache_directory = str(out)
    s.half_frame_cache = half
    assert bpy.ops.kncloth.check_runtime() == {"FINISHED"}
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts, y_subdivisions=cuts, size=.24, location=(0,0,.3))
    obj = bpy.context.object
    held = [v.index for v in obj.data.vertices if v.co.y > .119]
    obj.vertex_groups.new(name="held").add(held, 1., "REPLACE")
    bpy.context.view_layer.update()
    assert bpy.ops.kncloth.from_mesh(scope="ALL", fit_mode="FREE", pin_mode="GROUP", pin_group="held") == {"FINISHED"}
    s.without_collider = case=="pinned"
    if case!="pinned":
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=.08, location=(0,.05,.2))
        ball = bpy.context.object
        for frame, x in [(1,0.),(frames,.012)]:
            ball.location.x = x
            ball.keyframe_insert(data_path="location",frame=frame)
        scene.frame_set(1)
        s.collider = ball
        s.pin_surface = True
        if case in ("dense", "long", "long2x"):
            s.body_sample_segments = 3
            s.fit_contacts = s.mesh_contacts = s.winding_body_contacts = True
            s.local_substeps = s.keyframed_iterations = True
            s.local_substeps_start, s.local_substeps_end = 4, 5
            track = [(1,8),(4,10),(6,8)]
            if case=="long2x":
                track = list(enumerate((16,18,18,20,18,16),1))
            for frame, count in track:
                s.iterations = count
                s.keyframe_insert(data_path="iterations",frame=frame)
            scene.frame_set(1)
    if case in {"pinned", "long"}:
        assert bpy.ops.kncloth.export_input() == {"FINISHED"}
        exported = Path(s.last_input)
        assert exported.parent == out and exported.is_file()
    assert bpy.ops.kncloth.solve() == {"FINISHED"}
    if case in {"pinned", "long"}:
        with np.load(exported, allow_pickle=False) as a, np.load(out/(case+"_input.npz"), allow_pickle=False) as b:
            assert sorted(a.files) == sorted(b.files)
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
    result = s.active_garment["nedo_result"]
    cache = Path(bpy.path.abspath(result["nedo_cache"]))
    with cache.open("rb") as f:
        n,v = struct.unpack(">ii", f.read(8))
        assert (n,v) == ((frames-1)*rate+1,len(obj.data.vertices))
        times = np.fromfile(f, dtype=">f4", count=n)
        mdd = np.fromfile(f, dtype=">f4").reshape(n,v,3)
    np.testing.assert_allclose(times, np.arange(n)/(24*rate), atol=1e-7)
    with np.load(out/(case+"_result.npz"),allow_pickle=False) as z:
        np.testing.assert_array_equal(mdd[::rate], z["positions"])
        if half:
            np.testing.assert_array_equal(mdd[1::2], z["midpoints"])
        else:
            assert "midpoints" not in z
        device = str(z["device"].item())
        assert device.strip()
    with np.load(out/(case+"_input.npz"),allow_pickle=False) as z:
        pins = z["pin_indices"]
        assert len(pins)==len(held)>0
        expected = [.012,0.,0.] if case!="pinned" else [0.,0.,0.]
        drift = float(np.max(np.abs(mdd[-1,pins]-mdd[0,pins]-expected)))
        assert drift < 1e-6
    drop = float(np.max(mdd[0,:,2]-mdd[-1,:,2]))
    assert drop > .001 and np.isfinite(mdd).all()
    peak = 0.
    for i, sample in enumerate(mdd):
        scene.frame_set(1+i//rate, subframe=(i%rate)/rate)
        evaluated = result.evaluated_get(bpy.context.evaluated_depsgraph_get())
        coords = np.empty((v,3), np.float32)
        evaluated.data.vertices.foreach_get("co",coords.ravel())
        peak = max(peak,float(np.max(np.abs(coords-sample))))
    assert peak < 1e-6, peak
    stats = dict(case=case,device=device,samples=n,vertices=v,pins=len(pins),
                 pin_error_m=drift,playback_error_m=peak,drop_m=drop,cache=cache.name)
    print("PASS",stats,flush=True)
    (out/(case+".json")).write_text(json.dumps(stats,indent=2),encoding="utf-8")
kimodo_nedo.unregister()
