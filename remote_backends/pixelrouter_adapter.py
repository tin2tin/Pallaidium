"""Loopback-only Pixel Router text generation for Pallaidium's v0.1 contract."""

import argparse
import hashlib
import math
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

from _adapter_http import BaseAdapterHandler, serve
import pixelrouter_client as client

CAP = {"image": 0.25, "video": 2}
RATIOS = ["16:9", "9:16", "1:1"]
MODELS = [
    dict(
        id="pixelrouter-" + kind,
        type=kind,
        modes=[mode],
        display_name=f"Pixel Router • Auto {kind} (max USD {CAP[kind]})",
        aspect_ratios=RATIOS,
        supports_seed=False,
        supports_negative_prompt=False,
    )
    for kind, mode in (("image", "t2i"), ("video", "t2v"))
]
jobs = {}
lock = threading.Lock()
pool = ThreadPoolExecutor(max_workers=4)


def submit(key, kind, p):
    if p.get("model") != "pixelrouter-" + kind or not p.get("prompt", "").strip():
        raise ValueError("Choose a matching model and enter a prompt")
    if any(v and k.endswith(("_file_id", "_file_ids")) for k, v in p.items()):
        raise ValueError("Only text prompts are supported")
    ratio = (p.get("width") or 16) / (p.get("height") or 9)

    def distance(label):
        w, h = map(int, label.split(":"))
        return abs(math.log(ratio * h / w))

    seconds = None
    if kind == "video":
        seconds = (
            round(p["num_frames"] / p["fps"])
            if p.get("num_frames") and p.get("fps")
            else 5
        )
        if not 1 <= seconds <= 20:
            raise ValueError("Choose a clip length between 1 and 20 seconds")
    with lock:
        running = sum(not f.done() for _, f in jobs.values())
        if running >= 4:
            raise ValueError("Four active requests. Wait for one to finish.")
        if len(jobs) >= 256:
            oldest = next(k for k, (_, f) in jobs.items() if f.done())
            del jobs[oldest]
        ident = uuid.uuid4().hex
        jobs[hashlib.sha256(key.encode()).digest(), ident] = kind, pool.submit(
            client.generate,
            kind,
            p["prompt"],
            min(RATIOS, key=distance),
            key=key,
            limit=CAP[kind],
            seconds=seconds,
        )
    return ident


class Handler(BaseAdapterHandler):
    def log_message(self, *args):
        pass  # The host includes credentials in the query string.

    def dispatch(self):
        path = self.path.partition("?")[0]
        get = self.command == "GET"
        if get and path == "/v1/health":
            return self.send_json(dict(status="ok", contract_versions=["v0.1"]))
        if get and path == "/v1/models":
            return self.send_json(dict(data=MODELS))
        if self.headers.get("Origin"):
            return self.send_json({"error": "Use the Blender client"}, 403)
        key = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        if not key.startswith(("pr_test_", "pr_live_")):
            return self.send_json({"error": "Set a Pixel Router key"}, 401)
        if not get and path in ("/v1/images/generations", "/v1/videos"):
            kind = "video" if path == "/v1/videos" else "image"
            ident = submit(key, kind, self.read_json())
            return self.send_json(dict(id=ident, status="queued"))
        if get and path.startswith(("/v1/jobs/", "/v1/files/")):
            ident = path.rsplit("/", 1)[1]
            with lock:
                entry = jobs.get((hashlib.sha256(key.encode()).digest(), ident))
            if not entry:
                return self.send_json({"error": "Unknown or expired job"}, 404)
            kind, future = entry
            if not future.done():
                return self.send_json(
                    dict(id=ident, status="running", phase="Pixel Router")
                )
            if future.exception():
                return self.send_json(
                    dict(
                        id=ident,
                        status="failed",
                        error="Check Pixel Router key, budget and activity before retrying.",
                    )
                )
            if path.startswith("/v1/jobs/"):
                return self.send_json(
                    dict(id=ident, status="succeeded", file_id=ident, progress=1)
                )
            data = client.download(future.result()["url"], kind)
            mime = (
                "video/mp4"
                if kind == "video"
                else (
                    "image/png"
                    if data.startswith(b"\x89PNG")
                    else "image/jpeg" if data.startswith(b"\xff") else "image/webp"
                )
            )
            return self.send_bytes(data, mime)
        self.send_json({"error": "Unsupported route"}, 404)

    def do_GET(self):
        try:
            self.dispatch()
        except (
            ArithmeticError,
            AttributeError,
            TypeError,
            ValueError,
            RuntimeError,
            OSError,
        ):
            self.send_json(
                {"error": "Check the text inputs and Pixel Router activity."}, 400
            )

    do_POST = do_GET


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--host", choices=["127.0.0.1", "localhost"], default="127.0.0.1"
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serve(Handler, args.host, args.port)
