"""Offline connector checks. Run python test_pixeldojo.py from the add-on root."""

from email.message import Message
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "remote_backends"), str(ROOT / "utils")]
import remote_backend
import pixeldojo_adapter as adapter
from pixeldojo_client import PixelDojo, PixelDojoError


class MockAPI(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.server.key = self.headers.get("Authorization")
        data = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/upload":
            assert b'name="file"' in data and b"clip data" in data
            return self.reply({"url": "https://cdn.test/source"})
        assert self.headers["Idempotency-Key"]
        self.server.submissions.append((self.path, json.loads(data)))
        self.reply({"jobId": "job_1", "status": "completed"}, 202)

    def do_GET(self):
        if self.path == "/jobs/job_1":
            return self.reply(
                {
                    "jobId": "job_1",
                    "status": "completed",
                    "output": {"video": "https://cdn.test/out"},
                }
            )
        self.reply({"error": {"message": "bad key"}}, 401)

    def reply(self, body, code=200):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())


def media(*args, **kwargs):
    stream = BytesIO(b"finished")
    stream.headers = Message()
    return stream


class PixelDojoConnector(unittest.TestCase):
    def setUp(self):
        def start(handler):
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            return server

        self.api = start(MockAPI)
        self.api.submissions = []
        origin = patch.object(PixelDojo, "origin", f"http://127.0.0.1:{self.api.server_port}")
        origin.start()
        self.addCleanup(origin.stop)
        self.remote = remote_backend.RemoteBackendClient(
            f"http://127.0.0.1:{start(adapter.Handler).server_port}", "test-key"
        )

    def test_blender_client(self):
        self.remote.check_compatible()
        self.assertEqual(len(self.remote.models()), 6)
        source = self.remote.upload_bytes("clip.mp4", b"clip data")
        with tempfile.TemporaryDirectory() as folder, patch.object(adapter, "urlopen", media):
            path = str(Path(folder) / "out.mp4")
            self.remote.run(
                "/v1/videos",
                dict(model="p-video-edit", prompt="rain", control_file_id=source),
                path,
            )
            self.assertEqual(Path(path).read_bytes(), b"finished")
        self.assertEqual(self.api.key, "Bearer test-key")
        self.assertEqual(
            self.api.submissions,
            [("/models/p-video-edit/run", dict(prompt="rain", video="https://cdn.test/source"))],
        )

    def test_actions(self):
        fid = adapter.remember("owner", "url")
        for name, field in [
            ("p-image", "aspect_ratio"),
            ("p-image-edit", "images"),
            ("p-video", "image"),
            ("p-video-upscale", "video"),
            ("grok-video-extend", "video_url"),
        ]:
            args = adapter.inputs(
                dict(model=name, prompt="x", control_file_id=fid, image_file_id=fid), "owner"
            )
            self.assertIn(field, args)
        with self.assertRaises(KeyError):
            adapter.inputs(dict(model="p-video-edit", prompt="x", control_file_id=fid), "other")

    def test_no_key_no_submission(self):
        self.remote.api_key = ""
        with self.assertRaisesRegex(remote_backend.RemoteBackendError, "401") as caught:
            self.remote.run("/v1/videos", {"model": "p-video", "prompt": "pan"}, "unused")
        if isinstance(caught.exception.__cause__, HTTPError):
            caught.exception.__cause__.close()
        self.assertFalse(self.api.submissions)

    def test_generation_controls(self):
        params = adapter.inputs(
            dict(
                model="p-video",
                prompt="pan",
                width=720,
                height=1280,
                fps=24,
                num_frames=72,
                generate_audio=False,
                seed=0,
            ),
            "owner",
        )
        self.assertEqual(
            params,
            dict(
                prompt="pan",
                duration=3,
                aspect_ratio="9:16",
                resolution="720p",
                save_audio=False,
                seed=0,
            ),
        )
        with self.assertRaises(ValueError):
            adapter.inputs(dict(model="p-video", prompt="pan", fps=24, num_frames=600), "owner")

    def test_client(self):
        api = PixelDojo("test")
        with self.assertRaisesRegex(PixelDojoError, "bad key"):
            api.status("bad")
        with self.assertRaisesRegex(PixelDojoError, "rejected"):
            api.wait({"status": "failed", "error": "rejected"})
        self.assertEqual(
            api.wait({"status": "pending", "jobId": "job_1"}, interval=0), "https://cdn.test/out"
        )
        self.assertEqual(
            api.wait({"status": "completed", "output": {"images": ["https://example.test/image"]}}),
            "https://example.test/image",
        )


if __name__ == "__main__":
    unittest.main()
