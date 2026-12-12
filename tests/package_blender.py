"""Load the packaged Blender extension via an isolated module name in a background process."""
from pathlib import Path
import ast
import importlib
import sys
import tempfile
import zipfile

import bpy

if not bpy.app.background or bpy.data.filepath:
    raise RuntimeError("Use a background process without an opened file")

release = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
ui = bpy.types.UILayout.bl_rna.functions
assert "placeholder" in ui["prop"].parameters.keys()
icon_set = set(ui["operator"].parameters["icon"].enum_items.keys())

with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    package = root / "test_extension" / "kimodo_nedo"
    with zipfile.ZipFile(release) as z:
        assert z.testzip() is None
        assert "blender_manifest.toml" in z.namelist()
        z.extractall(package)
    for src in package.rglob("*.py"):
        module = ast.parse(src.read_text("utf8"))
        for arg in ast.walk(module):
            if (isinstance(arg, ast.keyword) and arg.arg == "icon"
                    and isinstance(arg.value, ast.Constant) and isinstance(arg.value.value, str)):
                assert arg.value.value in icon_set, (src.name, arg.value.value)
    sys.path.insert(0, str(root))
    addon = importlib.import_module("test_extension.kimodo_nedo")
    addons = bpy.context.preferences.addons
    record = addons.new()
    record.module = addon.__name__
    try:
        addon.register()
        prefs = addon.services.preference(bpy.context)
        assert prefs is not None
        for key in ("kimodo", "nedo"):
            setattr(prefs, key + "_url", "https://example.org/one")
            setattr(prefs, key + "_token", "ephemeral-test-only")
            assert getattr(prefs, key + "_token") == "ephemeral-test-only"
            assert prefs.bl_rna.properties[key + "_token"].is_skip_save
            setattr(prefs, key + "_url", "https://example.org/two")
            assert not getattr(prefs, key + "_token")
        addon.unregister()
        assert not addon.services._session
        assert not hasattr(bpy.types.Scene, "kn_motion")
        assert not hasattr(bpy.types.Scene, "kn_cloth")
        assert not hasattr(bpy.types.Material, "kn_fabric")
        addon.register()
        addon.unregister()
        print("PASS packaged extension, RNA, UI icons, URL-bound tokens, registration")
    finally:
        addons.remove(record)
        sys.path.remove(str(root))
