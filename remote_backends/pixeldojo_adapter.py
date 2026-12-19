"""Pallaidium v0.1 connector. Install alongside _adapter_http.py."""

import argparse
import hashlib
import math
import threading
import uuid
from urllib.request import urlopen

from _adapter_http import BaseAdapterHandler, serve
from pixeldojo_client import PixelDojo, PixelDojoError, message, result_url, tls_context

RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3"]
MODELS = [
    dict(
        id="p-image",
        type="image",
        modes=["t2i"],
        pricing={"per_run": 0.1, "currency": "credits"},
        display_name="PixelDojo • Image",
    ),
    dict(
        id="p-image-edit",
        type="image",
        modes=["i2i"],
        pricing={"per_run": 0.25, "currency": "credits"},
        display_name="PixelDojo • Edit image",
    ),
    dict(
        id="p-video",
        type="video",
        modes=["t2v", "i2v"],
        aspect_ratios=RATIOS,
        pricing={"per_second": 0.75, "currency": "credits"},
        display_name="PixelDojo • Video (1–20 s)",
        supports_audio_output=True,
    ),
    dict(
        id="p-video-edit",
        type="video",
        modes=["control"],
        display_name="PixelDojo • Edit clip (≤15 s)",
    ),
    dict(
        id="grok-video-extend",
        type="video",
        modes=["control"],
        display_name="PixelDojo • Extend clip (2–10 s)",
    ),
    dict(
        id="p-video-upscale",
        type="video",
        modes=["control"],
        display_name="PixelDojo • Upscale to 1080p",
    ),
]
for model in MODELS:
    model.update(
        supports_negative_prompt=False,
        supports_seed=model["id"].startswith("p-") and model["id"] != "p-video-upscale",
    )

# Keep only URLs, bounded across long Blender sessions.
files = {}
lock = threading.Lock()


def remember(owner, url):
    fid = uuid.uuid4().hex
    with lock:
        if len(files) >= 1024:
            files.pop(next(iter(files)))
        files[owner, fid] = url
    return fid


def inputs(p, owner):
    model = p["model"]
    args = {}
    if model != "p-video-upscale":
        args["prompt"] = p.get("prompt", "").strip()
        if not args["prompt"]:
            raise ValueError("Enter a prompt")
    if model in ("p-image", "p-image-edit", "p-video", "p-video-edit") and p.get("seed", -1) >= 0:
        args["seed"] = p["seed"]
    if model in ("p-image", "p-image-edit", "p-video"):
        ratio = (p.get("width") or 16) / (p.get("height") or 9)

        def distance(label):
            w, h = map(int, label.split(":"))
            return abs(math.log(ratio * h / w))

        args["aspect_ratio"] = min(RATIOS, key=distance)
    if model in ("p-video", "grok-video-extend"):
        duration = round(p["num_frames"] / p["fps"]) if p.get("num_frames") and p.get("fps") else 5
        if model == "p-video":
            if not 1 <= duration <= 20:
                raise ValueError("Choose 1–20 seconds of video")
            args.update(
                duration=duration, resolution="720p", save_audio=p.get("generate_audio", True)
            )
        else:
            if not 2 <= duration <= 10:
                raise ValueError("Choose 2–10 seconds of additional footage")
            args["extension_duration"] = duration
    if model == "p-image-edit" or (model == "p-video" and p.get("image_file_id")):
        image = files[owner, p.get("image_file_id")]
        args.update({"images": [image]} if model == "p-image-edit" else {"image": image})
    if model in ("p-video-edit", "p-video-upscale", "grok-video-extend"):
        args["video_url" if model == "grok-video-extend" else "video"] = files[
            owner, p.get("control_file_id") or p.get("video_file_id")
        ]
    return args


class Handler(BaseAdapterHandler):
    def log_message(self, *args):
        # Pallaidium includes its API key in the query string.
        pass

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
        if not key:
            return self.send_json({"error": "Set the PixelDojo Remote Backend Key"}, 401)
        api = PixelDojo(key)
        owner = hashlib.sha256(key.encode()).digest()
        ident = path.rsplit("/", 1)[-1]
        if get and path.startswith("/v1/jobs/"):
            job = api.status(ident)
            if job["status"] == "failed":
                return self.send_json(dict(id=ident, status="failed", error=message(job)))
            if job["status"] == "completed":
                return self.send_json(
                    dict(
                        id=ident,
                        status="succeeded",
                        phase="done",
                        progress=1,
                        file_id=remember(owner, result_url(job)),
                    )
                )
            return self.send_json(dict(id=ident, status="running", phase=job["status"]))
        if get and path.startswith("/v1/files/"):
            url = files[owner, ident]
            if not url.startswith("https://"):
                raise ValueError("Invalid media URL")
            with urlopen(url, timeout=300, context=tls_context()) as response:
                return self.send_bytes(response.read(), response.headers.get_content_type())
        if not get and path == "/v1/files":
            name, _, data = self.read_multipart()[1]["file"]
            return self.send_json(dict(file_id=remember(owner, api.upload_bytes(name, data))))
        if not get and path in ("/v1/images/generations", "/v1/videos"):
            p = self.read_json()
            kind = "video" if path == "/v1/videos" else "image"
            if not any(m["id"] == p["model"] and m["type"] == kind for m in MODELS):
                raise ValueError("Unknown PixelDojo model")
            job = api.submit(p["model"], **inputs(p, owner))
            if job["status"] == "failed":
                raise PixelDojoError(message(job))
            if job["status"] == "completed" and job.get("output"):
                return self.send_json(dict(file_id=remember(owner, result_url(job))))
            return self.send_json(dict(id=job["jobId"], status="queued"))
        self.send_json({"error": "Unknown route"}, 404)

    def do_GET(self):
        try:
            self.dispatch()
        except KeyError:
            self.send_json({"error": "Missing input or expired file. Reselect the source."}, 400)
        except (ValueError, TypeError, PixelDojoError, OSError) as exc:
            self.send_json({"error": str(exc)}, 400)

    do_POST = do_GET


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", choices=["127.0.0.1", "localhost"], default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serve(Handler, args.host, args.port)
