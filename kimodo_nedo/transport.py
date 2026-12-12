# SPDX-License-Identifier: GPL-3.0-or-later
"""Standard-library worker. Only this child process performs network I/O."""
import argparse
import contextlib
import http.client
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit


MIB = 1024 ** 2
MAX_NPZ = 512 * MIB
MAX_BVH = 8 * MIB
CHECKPOINT = "5df65e05d5b5f9247aa3b35abc78bd22505d395375afcaa14f8263476f85762a"


class ServiceError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(f"HTTP {code} · {message}")
        self.code = code


def parse_endpoint(url):
    if not isinstance(url, str) or not url or any(ord(c) < 33 for c in url) or "\\" in url:
        raise ValueError("服务地址无效")
    base = urlsplit(url)
    if (base.scheme not in ("http", "https") or not base.hostname
            or base.username is not None or base.query or base.fragment or base.port == 0
            or not re.fullmatch(r"[/A-Za-z0-9_.~-]*", base.path)
            or ".." in base.path.split("/")):
        raise ValueError("请填写 HTTP(S) 服务根地址，不要附带密钥、查询参数或片段")
    return base


def safe_error(body, token):
    try:
        data = json.loads(body)
        text = data.get("error") or data.get("detail")
        if not isinstance(text, str):
            return "请求不符合服务端参数要求"
        message = " ".join(text.split())
        return (message.replace(token, "•••") if token else message)[:220]
    except (ValueError, AttributeError):
        return "服务返回异常，请检查地址和后端日志"


class Client:
    def __init__(self, url, token, cancel):
        self.base = parse_endpoint(url)
        self.cancel = cancel
        if not isinstance(token, str) or not re.fullmatch(r"[!-~]{0,2048}", token):
            raise ValueError("API 令牌含无效字符")
        if token and self.base.scheme == "http" and self.base.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("使用令牌时，请改用 HTTPS 或本机回环 SSH 隧道")
        self.token = token

    def check(self):
        if self.cancel.exists():
            raise RuntimeError("任务已取消")

    def request(self, method, route, *, payload=None, src=None, dst=None, half=False,
                limit=MAX_NPZ, timeout=15):
        if method != "DELETE":
            self.check()
        cls = http.client.HTTPSConnection if self.base.scheme == "https" else http.client.HTTPConnection
        conn = cls(self.base.hostname, self.base.port, timeout=timeout)
        path = self.base.path.rstrip("/") + route
        headers = {"Accept": "*/*", "User-Agent": "Blender-Kimodo-NeDO/1"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        with contextlib.ExitStack() as stack:
            stack.callback(conn.close)
            body = None
            if src is not None:
                size = src.stat().st_size
                if not 0 < size <= MAX_NPZ:
                    raise ValueError("输入超过 512 MiB 或文件为空")
                headers.update({"Content-Type": "application/octet-stream",
                                "Content-Length": str(size), "X-NeDO-Protocol": "1",
                                "X-NeDO-Half-Frame": str(int(half))})
                body = stack.enter_context(src.open("rb"))
            elif payload is not None:
                headers["Content-Type"] = "application/json"
                body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            # http.client never follows redirects or forwards the key to another origin.
            conn.request(method, path, body, headers)
            reply = conn.getresponse()
            if reply.status not in (200, 201, 202, 204):
                info = safe_error(reply.read(4096), self.token)
                if reply.status in (401, 403):
                    info = "服务拒绝访问，请检查令牌与服务地址"
                raise ServiceError(reply.status, info)
            if method == "DELETE" or reply.status == 204:
                return None
            if dst is None:
                data = reply.read(MIB + 1)
                if len(data) > MIB:
                    raise ValueError("服务状态响应过大")
                result = json.loads(data)
                if not isinstance(result, dict):
                    raise ValueError("状态响应格式有误")
                return result
            length = reply.getheader("Content-Length")
            if length is not None and not 0 < int(length) <= limit:
                raise ValueError("返回的文件大小无效")
            tmp = dst.with_suffix(".part")
            size = 0
            try:
                with tmp.open("wb") as out:
                    while True:
                        self.check()
                        chunk = reply.read(min(MIB, limit + 1 - size))
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > limit:
                            raise ValueError("下载文件超过大小限制")
                        out.write(chunk)
                if not size or (length is not None and size != int(length)):
                    raise ValueError("下载的文件不完整")
                if dst.suffix == ".bvh":
                    data = tmp.read_bytes()
                    if not data.startswith(b"HIERARCHY") or b"\nMOTION" not in data:
                        raise ValueError("无效的 BVH 响应")
                else:
                    with tmp.open("rb") as f:
                        if f.read(4) != b"PK\x03\x04":
                            raise ValueError("无效的 NPZ 响应")
                self.check()
                os.replace(tmp, dst)
            finally:
                tmp.unlink(missing_ok=True)

    def health(self, service):
        if service == "kimodo":
            result = self.request("GET", "/health")
            if not result.get("model"):
                raise ValueError("请使用 Kimodo API 地址")
            device = result.get("backend", "Kimodo")
            if result.get("weights_present") is False:
                raise RuntimeError("Kimodo 动作权重未就绪，请检查服务端配置")
            print(f"{result['model']} · {device} · " + ("已加载" if result.get("loaded") else "已连接"))
        else:
            result = self.request("GET", "/v1/info")
            if (result.get("protocol") != 1 or result.get("sha256") != CHECKPOINT
                    or result.get("service", "nedo").lower() != "nedo"):
                raise ValueError("NeDO 协议或模型校验失败，请检查服务版本")
            print(f"NeDO · {result['device']} · {result['physics']} · {result['checkpoint']}")

    def poll(self, task, dst, motion):
        ident = task.get("id") or task.get("job_id")
        if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", ident):
            raise ValueError("无效的服务端作业号")
        route = "/v1/jobs/" + ident
        last = None
        try:
            while True:
                self.check()
                state = self.request("GET", route)
                status = state["status"]
                if status == "done":
                    suffix = "?format=bvh" if motion else ""
                    self.request("GET", route + "/result" + suffix, dst=dst, timeout=90,
                                 limit=MAX_BVH if motion else MAX_NPZ)
                    print("动作已生成" if motion else "完成 · 网络调用 %s 次" % state.get("network_calls", "—"))
                    return
                if status not in ("queued", "running"):
                    raise RuntimeError(safe_error(json.dumps(state), self.token) if state.get("error") else status)
                if motion:
                    fraction = min(1.0, max(0.0, float(state.get("progress") or 0)))
                    line = f"Kimodo · {state.get('phase', status)} · {fraction:.0%}"
                else:
                    line = f"Frame {int(state.get('frame') or 0)}/{int(state.get('frames') or 0)}"
                if line != last:
                    print(line, flush=True)
                    last = line
                time.sleep(.2)
        finally:
            with contextlib.suppress(Exception):
                self.request("DELETE", route, timeout=5)

    def generate(self, src, dst):
        payload = json.loads(src.read_text(encoding="utf-8"))
        try:
            job = self.request("POST", "/v1/generate", payload=payload)
        except ServiceError as exc:
            if exc.code not in (404, 405):
                raise
            print("Kimodo · 同步兼容模式", flush=True)
            self.request("POST", "/generate?format=bvh", payload=payload, dst=dst,
                         limit=MAX_BVH, timeout=240)
            return
        self.poll(job, dst, True)

    def simulate(self, src, dst, half):
        self.health("nedo")
        job = self.request("POST", "/v1/simulate", src=src, half=half, timeout=120)
        self.poll(job, dst, False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["check", "solve", "generate"])
    parser.add_argument("src", type=Path, nargs="?")
    parser.add_argument("dst", type=Path, nargs="?")
    parser.add_argument("--half-frame-cache", action="store_true")
    args = parser.parse_args()
    config = json.loads(sys.stdin.buffer.read(16384))
    client = Client(config["url"], config["token"], Path(config["cancel"]))
    if args.operation == "check":
        client.health(config["service"])
    elif args.operation == "generate":
        client.generate(args.src, args.dst)
    else:
        client.simulate(args.src, args.dst, args.half_frame_cache)


if __name__ == "__main__":
    try:
        main()
    except (OSError, http.client.HTTPException) as exc:
        sys.exit(f"API 连接失败 · {exc}")
    except Exception as exc:
        sys.exit(f"API · {exc}")
