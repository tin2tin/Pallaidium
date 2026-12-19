"""Exercise the real Pallaidium HTTP client against a local adapter with fake vendor I/O."""

import sys, tempfile, threading, unittest
from pathlib import Path
from http.server import ThreadingHTTPServer
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "remote_backends"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "utils"))
import pixelrouter_adapter as adapter
from remote_backend import RemoteBackendClient, RemoteBackendError

KEY = "pr_test_" + "0" * 48
ID = "gen_00000000-0000-0000-0000-000000000001"
BALANCE = dict(frozen=False, available_usd=4)
QUOTE = dict(model="example/model", type="image", cost_usd=0.1)
PENDING = dict(QUOTE, id=ID, status="pending")
DONE = dict(PENDING, status="completed", output="/media/example.png")


class ClientTests(unittest.TestCase):
    def run_job(self, *responses):
        with patch.object(adapter.client, "request", side_effect=responses) as self.api:
            return adapter.client.generate(
                "image", "lake", "16:9", key=KEY, limit=0.2, pause=lambda _: None
            )

    def test_poll_by_id(self):
        job = self.run_job(QUOTE, QUOTE, BALANCE, PENDING, DONE)
        self.assertEqual(job["url"], "https://pixelrouter.ai/media/example.png")
        self.assertEqual(job["cost_usd"], 0)
        submit = self.api.call_args_list[3].args
        self.assertEqual(submit[2]["model"], QUOTE["model"])
        self.assertEqual(submit[2]["max_cost"], 0.1)
        self.assertTrue(submit[3])
        self.api.assert_called_with(KEY, "generations/" + ID)

    def test_block_before_submit(self):
        for responses in [
            [dict(QUOTE, cost_usd=1)],
            [QUOTE, dict(QUOTE, cost_usd=0.15)],
            [QUOTE, QUOTE, dict(BALANCE, key_remaining_usd=0)],
        ]:
            with self.assertRaises(ValueError):
                self.run_job(*responses)
            self.assertFalse(
                any(c.args[1] == "generations" for c in self.api.call_args_list)
            )

    def test_no_second_submission(self):
        for final in [
            RuntimeError("timeout"),
            dict(DONE, status="failed"),
            dict(DONE, output="https://example.org/image.png"),
            dict(DONE, id=ID + "0"),
        ]:
            with self.assertRaises((RuntimeError, ValueError)):
                self.run_job(QUOTE, QUOTE, BALANCE, PENDING, final)
            self.assertEqual(
                sum(c.args[1] == "generations" for c in self.api.call_args_list), 1
            )


class Contract(unittest.TestCase):
    def setUp(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), adapter.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"
        self.host = RemoteBackendClient(self.url, KEY)

    def test_media(self):
        self.host.check_compatible()
        self.assertEqual(len(self.host.models()), 2)
        for kind, path in [
            ("image", "/v1/images/generations"),
            ("video", "/v1/videos"),
        ]:
            payload = dict(
                model="pixelrouter-" + kind,
                prompt="Sky",
                width=720,
                height=1280,
                num_frames=120,
                fps=24,
            )
            with patch.object(
                adapter.client,
                "generate",
                return_value={"url": "https://example.org/media"},
            ) as run, patch.object(
                adapter.client, "download", return_value=b"asset"
            ), tempfile.TemporaryDirectory() as folder:
                job = self.host._post_json(path, payload)
                with self.assertRaises(RemoteBackendError):
                    RemoteBackendClient(self.url, "pr_test_" + "1" * 48)._get(
                        "/v1/jobs/" + job["id"]
                    )
                target = Path(folder) / kind
                self.host.poll_job(job["id"], str(target), interval=0.01, max_wait=2)
                self.assertEqual(target.read_bytes(), b"asset")
                run.assert_called_once_with(
                    kind,
                    "Sky",
                    "9:16",
                    key=KEY,
                    limit=adapter.CAP[kind],
                    seconds=5 if kind == "video" else None,
                )

    def test_invalid(self):
        with self.assertRaises(RemoteBackendError):
            self.host._post_json(
                "/v1/videos", dict(model="pixelrouter-image", prompt="Sky")
            )


if __name__ == "__main__":
    unittest.main()
