# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep API endpoints in preferences and credentials out of scene data."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import bpy
from bpy.props import StringProperty
from bpy.types import AddonPreferences, Operator, Panel

from .transport import parse_endpoint

DEFAULTS = {"kimodo": "http://127.0.0.1:18682", "nedo": "http://127.0.0.1:19118"}
_session = {}


def preference(context):
    addon = context.preferences.addons.get(__package__)
    return addon.preferences if addon else None


def address(service, prefs):
    saved = getattr(prefs, service + "_url", "") if prefs else ""
    return (saved.strip() or os.getenv(service.upper() + "_API_URL", "").strip()
            or DEFAULTS[service]).rstrip("/")


def secret(service):
    def get(prefs):
        return _session.get((service, address(service, prefs)), "")

    def set_value(prefs, value):
        _session[service, address(service, prefs)] = value.strip()

    return StringProperty(name="本次会话令牌", description="仅在内存中保存，关闭 Blender 后清除",
                          subtype="PASSWORD", options={"SKIP_SAVE"}, get=get, set=set_value)


def connection(context, service):
    if not bpy.app.online_access:
        raise ValueError("Blender 未允许联网。请检查偏好设置中的网络访问选项")
    prefs = preference(context)
    url = address(service, prefs)
    parse_endpoint(url)
    token = _session.get((service, url), "")
    # Never forward an environment token to an arbitrary new address.
    if not token and url == address(service, None):
        token = os.getenv(service.upper() + "_API_TOKEN", "").strip()
    return dict(service=service, url=url, token=token)


def start(config, folder, log_path, *arguments):
    python = Path(sys.prefix) / "bin" / ("python.exe" if os.name == "nt" else "python3")
    if not python.is_file():
        python = python.with_name(f"python{sys.version_info.major}.{sys.version_info.minor}")
    if not python.is_file():
        raise RuntimeError("找不到 Blender 自带的 Python 解释器")
    script = Path(__file__).with_name("transport.py")
    args = [str(python), "-I", "-B", "-u", "-X", "utf8", str(script), *map(str, arguments)]
    env = {k: v for k, v in os.environ.items()
           if k.upper() in {"PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG",
                            "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR", "LD_LIBRARY_PATH"}}
    msg = json.dumps(dict(config, cancel=str(folder / "cancel"))).encode("utf-8")
    if len(msg) > 8192:
        raise ValueError("API 地址或令牌过长")
    with log_path.open("wb") as log_file:
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=log_file,
                                stderr=subprocess.STDOUT, env=env,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    try:
        with proc.stdin:
            proc.stdin.write(msg)
    except OSError:
        proc.kill()
        proc.wait()
        raise
    return proc


def last_line(log_path):
    if not log_path.is_file():
        return ""
    with log_path.open("rb") as f:
        f.seek(max(0, f.seek(0, os.SEEK_END)-4096))
        lines = f.read().decode("utf-8", "replace").strip().splitlines()
    return lines[-1] if lines else ""


def redraw():
    if bpy.context.screen:
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def draw_connections(layout, prefs):
    if prefs is None:
        layout.label(text="开发模式 · 采用环境变量或默认地址")
        return
    for key, label in (("kimodo", "Kimodo"), ("nedo", "NeDO")):
        box = layout.box()
        box.label(text=label, icon="URL")
        box.prop(prefs, key + "_url", text="地址", placeholder=address(key, None))
        box.prop(prefs, key + "_token", text="令牌")
        try:
            url = parse_endpoint(address(key, prefs))
            if url.scheme == "http" and url.hostname not in ("127.0.0.1", "localhost", "::1"):
                box.label(text="远端建议用 HTTPS 或 SSH 隧道", icon="ERROR")
        except ValueError:
            box.label(text="服务地址无效", icon="ERROR")
        box.operator("knmotion.health" if key == "kimodo" else "kncloth.check_runtime",
                     text="检查 " + label, icon="LINKED")
    layout.label(text="令牌仅用于本次会话", icon="LOCKED")


class KNAPI_Preferences(AddonPreferences):
    bl_idname = __package__
    kimodo_url: StringProperty(name="Kimodo API", default="")
    nedo_url: StringProperty(name="NeDO API", default="")
    kimodo_token: secret("kimodo")
    nedo_token: secret("nedo")

    def draw(self, context):
        draw_connections(self.layout, self)


class KNAPI_PT_Services(Panel):
    bl_label = "API · 服务连接"
    bl_category = "Kimodo + NeDO"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_order = 1
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        draw_connections(self.layout, preference(context))


class KNAPI_OT_SyncRange(Operator):
    bl_idname = "knapi.sync_range"
    bl_label = "沿用动作帧段"
    bl_description = "把 SOMA 预览的帧段用于 NeDO 烘焙，保留当前工程的时间轴和帧率"
    bl_options = {"UNDO"}

    def execute(self, context):
        from .motion.pmx_motion import action_range
        preview = context.scene.kn_motion.preview
        cloth = context.scene.kn_cloth
        if not preview or not preview.animation_data or not preview.animation_data.action:
            self.report({"WARNING"}, "请先生成 SOMA 动作预览")
            return {"CANCELLED"}
        a, b = action_range(preview)
        if b <= a:
            self.report({"WARNING"}, "动作至少需要两帧")
            return {"CANCELLED"}
        cloth.use_scene_range = False
        cloth.frame_start, cloth.frame_end = math.floor(a), math.ceil(b)
        self.report({"INFO"}, f"NeDO · {cloth.frame_start}–{cloth.frame_end} 帧")
        return {"FINISHED"}


CLASSES = (KNAPI_Preferences, KNAPI_OT_SyncRange, KNAPI_PT_Services)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    _session.clear()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
