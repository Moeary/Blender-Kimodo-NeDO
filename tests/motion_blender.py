"""Blender background integration against a live Kimodo API."""
import json
from pathlib import Path
import sys
import time

import bpy

if not bpy.app.background or bpy.data.filepath:
    raise RuntimeError("Use an empty background process")
source = (Path(sys.argv[sys.argv.index("--") + 1]).resolve()
          if "--" in sys.argv else Path(__file__).resolve().parents[1])
sys.path.insert(0, str(source))
import kimodo_nedo
from kimodo_nedo import motion

kimodo_nedo.register()
scene = bpy.data.scenes.new("Kimodo API integration")
bpy.context.window.scene = scene
scene.render.fps = 30
scene.render.fps_base = 1
scene.frame_set(1)
s = scene.kn_motion
s.prompt = "A person walks."
s.seed = 42
s.duration = 3
s.steps = 36
s.start_frame, s.end_frame = 1, 90
s.output_fps = 30


def finish():
    start = time.monotonic()
    while motion._pending is not None:
        motion.finish_request()
        if time.monotonic() - start > 360:
            motion.stop()
            raise TimeoutError("Kimodo took over six minutes")
        time.sleep(.15)
    print("RESULT", s.status, flush=True)


try:
    assert bpy.ops.knmotion.health() == {"FINISHED"}
    finish()
    assert "已加载" in s.status or "已连接" in s.status, s.status
    for mode in ("TEXT", "START", "START_END"):
        s.mode = mode
        if mode != "TEXT":
            s.source = s.preview
        assert bpy.ops.knmotion.generate() == {"FINISHED"}
        request = json.loads(s.last_job)
        assert set(request) == {"payload", "scene_fps", "output_fps", "frame", "end_frame"}
        payload = request["payload"]
        if mode != "TEXT":
            constraint = payload["constraints"][0]
            assert constraint["frame_indices"] == ([0] if mode == "START" else [0, 89])
            assert len(constraint["local_joints_rot"][0]) == 77
        else:
            assert "constraints" not in payload
        finish()
        assert s.status.startswith("已导入"), s.status
        assert len(s.preview.pose.bones) == 78
        assert tuple(round(x) for x in motion.pmx_motion.action_range(s.preview)) == (1, 90)
        assert bpy.ops.knapi.sync_range() == {"FINISHED"}
        assert (scene.kn_cloth.frame_start, scene.kn_cloth.frame_end) == (1, 90)
        print("PASS", mode, flush=True)
    assert bpy.ops.knmotion.discard() == {"FINISHED"} and s.preview is None
    assert bpy.ops.knmotion.new_source() == {"FINISHED"}
    assert motion.pmx_motion.is_soma(s.source)
    print("PASS standalone SOMA source")
finally:
    kimodo_nedo.unregister()
