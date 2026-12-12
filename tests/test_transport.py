"""Exercise the extension's standard-library client without Blender or any GPU."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

TRANSPORT = Path(__file__).resolve().parents[1] / "kimodo_nedo" / "transport.py"
sys.path.insert(0, str(TRANSPORT.parent))
from transport import Client, ServiceError, CHECKPOINT, parse_endpoint  # noqa: E402

BVH = b"HIERARCHY\nROOT sample\nMOTION\n"
NPZ = b"PK\x03\x04mock"
IDENT = "/v1/jobs/task-001"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def handle_request(self):
        s = self.server
        size = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(size)
        s.seen.append((self.command, self.path, dict(self.headers), data))
        verb = self.command
        code = 200
        if self.headers.get("Authorization") != "Bearer test-only":
            code, result = 401, {}
        elif self.path == "/health":
            result = {"model": "test", "loaded": True}
        elif self.path == "/v1/info":
            result = dict(protocol=1, service="nedo", sha256=s.digest,
                          checkpoint="test", device="test", physics="test")
        elif self.path == "/v1/generate" and s.legacy:
            code, result = 404, {}
        elif self.path == "/generate?format=bvh":
            result = s.motion
        elif self.path in ("/v1/simulate", "/v1/generate") and verb == "POST":
            code, result = 202, {"id": s.ident, "status": "queued"}
        elif self.path == IDENT and verb == "DELETE":
            result = {"status": "released"}
        elif self.path == IDENT:
            status = s.statuses.pop(0)
            result = {"status": status, "progress": .5, "frame": 1, "frames": 2}
            if status == "failed":
                result["error"] = "test-only failed"
        elif self.path == IDENT + "/result?format=bvh":
            result = s.motion
        elif self.path == IDENT + "/result":
            result = NPZ
        else:
            code, result = 404, {}
        if not isinstance(result, bytes):
            result = json.dumps(result).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(result)))
        self.end_headers()
        self.wfile.write(result)

    do_GET = do_POST = do_DELETE = handle_request


class TestTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = Path(self.tmp.name) / "request.json"
        self.src.write_bytes(b'{"prompt":"A person walks."}')
        self.dst = Path(self.tmp.name) / "result.bvh"
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.cancel = Path(self.tmp.name) / "cancel"
        self.client = Client(self.url, "test-only", self.cancel)
        self.server.seen = []
        self.server.statuses = ["queued", "running", "done"]
        self.server.ident = "task-001"
        self.server.legacy = False
        self.server.motion = BVH
        self.server.digest = CHECKPOINT

    def test_worker_gets_credentials_only_on_stdin(self):
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(TRANSPORT), "generate", str(self.src), str(self.dst)],
            input=json.dumps(dict(service="kimodo", url=self.url, token="test-only", cancel=str(self.cancel))),
            capture_output=True, text=True, encoding="utf8", timeout=12)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("test-only", proc.stdout + proc.stderr)
        self.assertEqual(self.dst.read_bytes(), BVH)
        self.assertEqual(self.server.seen[-1][:2], ("DELETE", IDENT))

    def test_legacy(self):
        self.server.legacy = True
        self.client.generate(self.src, self.dst)
        self.assertEqual(self.dst.read_bytes(), BVH)
        self.assertEqual(self.server.seen[-1][:2], ("POST", "/generate?format=bvh"))

    def test_cloth_with_half_frames(self):
        self.src.write_bytes(NPZ)
        dst = self.dst.with_suffix(".npz")
        self.client.simulate(self.src, dst, True)
        self.assertEqual(self.server.seen[1][2]["X-NeDO-Half-Frame"], "1")
        self.assertEqual(self.server.seen[1][3], NPZ)
        self.assertEqual(dst.read_bytes(), NPZ)
        self.assertEqual(self.server.seen[-1][:2], ("DELETE", IDENT))

    def test_reject_unknown_checkpoint_before_upload(self):
        self.server.digest = "other"
        with self.assertRaises(ValueError):
            self.client.simulate(self.src, self.dst, False)
        self.assertEqual(len(self.server.seen), 1)

    def test_bad_result_preserves_files(self):
        self.server.statuses = ["done"]
        self.server.motion = b"<html>Error</html>"
        self.dst.write_bytes(b"keep")
        with self.assertRaises(ValueError):
            self.client.generate(self.src, self.dst)
        self.assertEqual(self.dst.read_bytes(), b"keep")
        self.assertFalse(self.dst.with_suffix(".part").exists())
        self.assertEqual(self.server.seen[-1][:2], ("DELETE", IDENT))

    def test_cancel(self):
        with patch("transport.time.sleep", side_effect=lambda _: self.cancel.touch()):
            with self.assertRaises(RuntimeError):
                self.client.generate(self.src, self.dst)
        self.assertEqual(self.server.seen[-1][:2], ("DELETE", IDENT))
        self.assertFalse(self.dst.exists())

    def test_redact_error(self):
        self.server.statuses = ["failed"]
        with self.assertRaises(RuntimeError) as ctx:
            self.client.generate(self.src, self.dst)
        self.assertNotIn("test-only", str(ctx.exception))
        self.assertEqual(self.server.seen[-1][:2], ("DELETE", IDENT))

    def test_no_downgrade_on_auth_failure(self):
        with self.assertRaises(ServiceError) as ctx:
            Client(self.url, "wrong", self.cancel).generate(self.src, self.dst)
        self.assertEqual(ctx.exception.code, 401)
        self.assertEqual(len(self.server.seen), 1)

    def test_invalid_task(self):
        self.server.ident = "../health"
        with self.assertRaises(ValueError):
            self.client.generate(self.src, self.dst)

    def test_credential_transport(self):
        with self.assertRaises(ValueError):
            Client("http://example.org", "test-only", self.cancel)
        for addr in ("https://example.org", "http://127.0.0.1", "http://localhost", "http://[::1]"):
            self.assertTrue(Client(addr, "test-only", self.cancel).token)

    def test_address(self):
        self.assertEqual(parse_endpoint("https://example.org/engine").path, "/engine")
        for addr in ("file:///test", "http://user:test@example.org", "http://example.org?key=1",
                     "http://example.org/a/../b", "http://example.org:123456", "http://host\nbad"):
            with self.assertRaises(ValueError):
                parse_endpoint(addr)


if __name__ == "__main__":
    unittest.main()
