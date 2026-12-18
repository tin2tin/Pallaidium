"""Reference adapter: Pallaidium Backend Contract v0.1  ->  fal.ai.

A small local service that implements the contract and forwards generation to
fal.ai (so Pallaidium can drive real cloud models such as ByteDance **Seedance**
and Meta **Muse Video 2** video, FLUX image, and TTS/Whisper). Pallaidium itself stays provider-agnostic;
all fal-specific code and the API key live here.

**Stdlib only** — no fastapi / uvicorn / httpx / fal-client. It talks to fal's
documented **queue REST API** (``https://queue.fal.run``) directly over
``urllib``, so the Pallaidium add-on can launch it with Blender's own Python.

This is a *reference* implementation — adjust the MODELS table and the per-model
argument mapping to the exact fal endpoints you want. It demonstrates the 1:1
shape match between fal's queue API and the contract's job model.

Run (or let Pallaidium's "Start Backend" button do it):
    python fal_adapter.py --port 8000 --fal-key YOUR_FAL_KEY
    # or set FAL_KEY in the environment

Then in Pallaidium the backend URL is filled in automatically; if you run it by
hand, set Remote Backend URL = http://localhost:8000, switch Model Source to
Remote, and click "Refresh Remote Models".
"""

import os
import re
import uuid
import base64
import argparse

from _adapter_http import (
    BaseAdapterHandler, serve,
    get_json, get_bytes, post_json,
)

CONTRACT_VERSIONS = ["v0.1"]
FAL_QUEUE = "https://queue.fal.run"
FAL_KEY = os.environ.get("FAL_KEY", "")

# Map contract model ids -> fal endpoint + media type + capability hints.
# `pricing` (USD, fal list prices 2026-12) drives Pallaidium's "Estimated
# cost" line; token prices are converted to per second at 24 fps
# (720p = 1280x720, 480p = 854x480). `min_seconds` / `max_seconds` clamp
# the duration sent to fal. `aspect_ratios` / `resolutions` give Pallaidium an
# Aspect / Resolution dropdown (which writes X/Y) and are what is sent: the
# nearest aspect to width x height and the tier nearest the SHORT side (the
# queue rounds 720 to 704, and portrait 720x1280 is still 720p).
# `fal` is the text-to-video (or text-to-image) endpoint; `fal_i2v` is used when
# the request carries an init image. Endpoint ids verified on fal.ai — confirm
# the current ones if fal renames them.
MODELS = {
    # --- ByteDance Seedance video family ---------------------------------
    "seedance-1-pro": {
        "type": "video",
        "modes": ["t2v", "i2v"],
        "fal": "fal-ai/bytedance/seedance/v1/pro/text-to-video",
        "duration_str": True,          # schema enum is "4".."15" strings
        "fal_i2v": "fal-ai/bytedance/seedance/v1/pro/image-to-video",
        "aspect_ratios": ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"],
        "resolutions": ["480p", "720p", "1080p"],
        "min_seconds": 2, "max_seconds": 12,
        "pricing": {"per_second": {"480p": 0.024, "720p": 0.054, "1080p": 0.1215},
                    "min_seconds": 2, "max_seconds": 12},   # $2.50 / 1M tokens
        "display_name": "Seedance 1.0 Pro (fal)",
    },
    "seedance-1-pro-fast": {
        "type": "video",
        "modes": ["t2v", "i2v"],
        "fal": "fal-ai/bytedance/seedance/v1/pro/fast/text-to-video",
        "duration_str": True,          # schema enum is "4".."15" strings
        "fal_i2v": "fal-ai/bytedance/seedance/v1/pro/fast/image-to-video",
        "aspect_ratios": ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"],
        "resolutions": ["480p", "720p", "1080p"],
        "min_seconds": 2, "max_seconds": 12,
        "pricing": {"per_second": {"480p": 0.0096, "720p": 0.0216, "1080p": 0.0486},
                    "min_seconds": 2, "max_seconds": 12},   # $1 / 1M tokens
        "display_name": "Seedance 1.0 Pro Fast (fal)",
    },
    "seedance-2": {
        "type": "video",
        "modes": ["t2v", "i2v"],
        "fal": "bytedance/seedance-2.0/text-to-video",
        "duration_str": True,          # schema enum is "4".."15" strings
        "fal_i2v": "bytedance/seedance-2.0/image-to-video",
        "min_seconds": 4, "max_seconds": 15,
        "aspect_ratios": ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"],
        "resolutions": ["480p", "720p", "1080p"],
        "pricing": {"per_second": {"480p": 0.1345, "720p": 0.3034, "1080p": 0.682},
                    "min_seconds": 4, "max_seconds": 15},
        "display_name": "Seedance 2.0 (fal)",
        "supports_audio_output": True,
    },
    "seedance-2-fast": {
        "type": "video",
        "modes": ["t2v", "i2v"],
        "fal": "bytedance/seedance-2.0/fast/text-to-video",
        "duration_str": True,          # schema enum is "4".."15" strings
        "fal_i2v": "bytedance/seedance-2.0/fast/image-to-video",
        "min_seconds": 4, "max_seconds": 15,
        "aspect_ratios": ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"],
        "resolutions": ["480p", "720p"],
        "pricing": {"per_second": {"480p": 0.1076, "720p": 0.2419},
                    "min_seconds": 4, "max_seconds": 15},
        "display_name": "Seedance 2.0 Fast (fal)",
        "supports_audio_output": True,
    },
    "seedance-2-mini": {
        "type": "video",
        "modes": ["t2v", "i2v"],
        "fal": "bytedance/seedance-2.0/mini/text-to-video",
        "duration_str": True,          # schema enum is "4".."15" strings
        "fal_i2v": "bytedance/seedance-2.0/mini/image-to-video",
        "aspect_ratios": ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"],
        "resolutions": ["480p", "720p"],
        "min_seconds": 4, "max_seconds": 15,
        "pricing": {"per_second": {"480p": 0.0721, "720p": 0.1547},
                    "min_seconds": 4, "max_seconds": 15},
        "display_name": "Seedance 2.0 Mini (fal)",
        "supports_audio_output": True,
    },
    "seedance-2-mini-ref": {
        "type": "video",
        "modes": ["i2v", "control"],   # reference image(s) + optional source video
        "fal": "bytedance/seedance-2.0/mini/reference-to-video",
        "duration_str": True,          # schema enum is "4".."15" strings
        "reference": True,
        "max_ref_images": 9,           # up to 9 reference images (image_urls)
        "needs_audio_ref": True,       # optional reference audio (audio_urls)
        "supports_audio_output": True,
        # Output tokens only; a reference video adds its own input tokens.
        "aspect_ratios": ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"],
        "resolutions": ["480p", "720p"],
        "min_seconds": 4, "max_seconds": 15,
        "pricing": {"per_second": {"480p": 0.0721, "720p": 0.1547},
                    "min_seconds": 4, "max_seconds": 15},
        "display_name": "Seedance 2.0 Mini Reference-to-Video (fal)",
    },
    # --- Meta Muse Video 2 ------------------------------------------------
    # Narrow schema: prompt / duration (4-30 s) / resolution (720p only) /
    # aspect_ratio (+ image_url for i2v). No seed, no negative prompt and no
    # audio toggle — it always generates a soundtrack, which Pallaidium picks
    # up from the mp4 as a sound strip. See _to_fal_muse_args.
    "muse-video-2": {
        "type": "video",
        "modes": ["t2v", "i2v"],
        "fal": "meta/muse-video-2/text-to-video",
        "fal_i2v": "meta/muse-video-2/image-to-video",
        "muse": True,
        "supports_negative_prompt": False,
        "supports_seed": False,
        "max_width": 1280,
        "max_height": 720,
        "aspect_ratios": ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"],
        "resolutions": ["720p"],
        # fal list price 2026-12 (page shows a temporary 50%-off banner).
        "pricing": {"per_second": 0.08, "min_seconds": 4, "max_seconds": 30,
                    "currency": "USD"},
        "display_name": "Meta Muse Video 2 (fal)",
        "description": "Meta Muse Video 2: 720p video with generated audio, "
                       "4-30 s. Text-to-video, or image-to-video from the "
                       "input strip (first frame). Duration = frames / fps.",
    },
    # --- LTX video-to-video ----------------------------------------------
    "ltx-2.3-render-to-real": {
        "type": "video",
        "modes": ["control", "i2v"],   # source render video + optional first frame
        "fal": "fal-ai/ltx-2.3-quality/render-to-real",
        "video_to_video": True,
        "supports_audio_output": True,
        "resolutions_tier_only": ["480p", "720p"],
        "pricing": {"per_megapixel": 0.0024075},   # w*h*frames/1e6, rounded up
        "display_name": "LTX 2.3 Render-to-Real (fal)",
        "description": "Turn a 3D / CG / game render into photorealistic video.",
    },
    # --- Audio -----------------------------------------------------------
    "seed-audio": {
        "type": "audio",
        "modes": ["tts"],
        "fal": "bytedance/seed-audio-1.0",
        "display_name": "Seed Audio 1.0 (fal)",
    },
    # --- Image -----------------------------------------------------------
    "flux-dev": {
        "type": "image",
        "modes": ["t2i"],
        "fal": "fal-ai/flux/dev",
        "display_name": "FLUX.1 [dev] (fal)",
        "default_steps": 28,
    },
}

# In-memory stores (use a real store/CDN in production).
_FILES: dict[str, tuple[bytes, str]] = {}   # file_id -> (bytes, content_type)
_JOBS: dict[str, dict] = {}                 # job_id  -> {status_url, response_url, ...}


def _auth() -> dict:
    return {"Authorization": f"Key {FAL_KEY}"} if FAL_KEY else {}


# --------------------------------------------------------------------------
# Contract route handlers — each returns (status_code, json_obj)
# --------------------------------------------------------------------------
def route_health():
    return 200, {"status": "ok", "contract_versions": CONTRACT_VERSIONS}


def route_models():
    data = []
    for mid, spec in MODELS.items():
        entry = {"id": mid, "type": spec["type"], "modes": spec["modes"]}
        for k in ("display_name", "description", "default_steps", "max_ref_images",
                  "needs_speaker_ref", "needs_ref_text", "control_types",
                  "needs_audio_ref", "supports_audio_output",
                  "supports_negative_prompt", "supports_seed",
                  "max_width", "max_height", "pricing",
                  "aspect_ratios", "resolutions"):
            if k in spec:
                entry[k] = spec[k]
        data.append(entry)
    return 200, {"data": data}


def route_upload(files: dict):
    if not files:
        return 400, {"error": "no file part in multipart body"}
    _name, ctype, data = next(iter(files.values()))
    fid = "file-" + uuid.uuid4().hex
    _FILES[fid] = (data, ctype or "application/octet-stream")
    return 200, {"file_id": fid}


def route_job_status(job_id: str):
    job = _JOBS.get(job_id)
    if not job:
        return 404, {"error": "no such job"}
    try:
        status = get_json(job["status_url"], headers=_auth(), timeout=30)
    except Exception as e:  # noqa: BLE001
        return 200, {"id": job_id, "status": "failed", "error": str(e)}

    state = (status.get("status") or "").upper()
    if state == "COMPLETED":
        try:
            result = get_json(job["response_url"], headers=_auth(), timeout=60)
        except Exception as e:  # noqa: BLE001
            return 200, {"id": job_id, "status": "failed",
                         "error": f"result fetch failed: {e}"}
        url = _first_media_url(result)
        if not url:
            return 200, {"id": job_id, "status": "failed", "error": "no media in result"}
        try:
            data, ctype = get_bytes(url, timeout=300)
        except Exception as e:  # noqa: BLE001
            return 200, {"id": job_id, "status": "failed", "error": f"download failed: {e}"}
        fid = "out-" + job_id
        _FILES[fid] = (data, ctype or "application/octet-stream")
        return 200, {"id": job_id, "status": "succeeded", "phase": "done",
                     "progress": 1.0, "file_id": fid, "error": None}
    if state == "IN_PROGRESS":
        return 200, {"id": job_id, "status": "running", "phase": "generating",
                     "progress": 0.5, "file_id": None, "error": None}
    # IN_QUEUE (or anything else not terminal) -> still queued.
    return 200, {"id": job_id, "status": "queued", "phase": "queued",
                 "progress": 0.0, "file_id": None, "error": None}


# --------------------------------------------------------------------------
# fal mapping
# --------------------------------------------------------------------------
def _submit(payload: dict, kind: str):
    if not FAL_KEY:
        return 400, {"error": "FAL_KEY is not set (pass --fal-key or set the "
                              "Remote Backend Key in Pallaidium)"}
    mid = payload.get("model")
    spec = MODELS.get(mid)
    if not spec:
        return 400, {"error": f"unknown model {mid!r}"}

    if spec.get("muse"):
        # Meta Muse Video 2: t2v, or i2v when the input strip supplied an image.
        img = _data_url(payload)
        fal_app = spec["fal_i2v"] if img else spec["fal"]
        args = _to_fal_muse_args(payload, img)
        if isinstance(args, tuple):           # (code, error) on bad input
            return args
    elif spec.get("reference"):
        # reference-to-video: prompt + lists of reference image/video URLs.
        fal_app = spec["fal"]
        args = _to_fal_ref_args(payload)
    elif spec.get("video_to_video"):
        # video-to-video (e.g. LTX render-to-real): source video + first frame.
        fal_app = spec["fal"]
        args = _to_fal_v2v_args(payload)
    else:
        args = _to_fal_args(payload, spec, kind)
        fal_app = spec["fal"]
        # image-to-video uses a different fal endpoint when an init image is present.
        if kind == "video" and (payload.get("image_file_id") or payload.get("image_b64")) \
                and spec.get("fal_i2v"):
            fal_app = spec["fal_i2v"]
            args["image_url"] = _data_url(payload)

    try:
        code, body = post_json(f"{FAL_QUEUE}/{fal_app}", args,
                               headers=_auth(), timeout=60)
    except Exception as e:  # noqa: BLE001
        return 502, {"error": f"fal submit failed: {e}"}
    if code >= 400 or not isinstance(body, dict):
        return 502, {"error": f"fal submit rejected (HTTP {code}): {str(body)[:300]}"}

    request_id = body.get("request_id")
    # fal returns status_url / response_url directly; fall back to building them.
    status_url = body.get("status_url") or f"{FAL_QUEUE}/{fal_app}/requests/{request_id}/status"
    response_url = body.get("response_url") or f"{FAL_QUEUE}/{fal_app}/requests/{request_id}"
    if not request_id:
        return 502, {"error": f"fal submit returned no request_id: {str(body)[:300]}"}

    job_id = f"{kind}-{uuid.uuid4().hex}"
    _JOBS[job_id] = {"status_url": status_url, "response_url": response_url,
                     "fal_app": fal_app, "kind": kind, "model_id": mid}
    return 200, {"id": job_id, "status": "queued"}


_TIER_PX = {"480p": 480, "720p": 720, "1080p": 1080}


def _tier(payload: dict, spec: dict) -> str:
    """Resolution tier nearest the short side of width x height."""
    tiers = spec.get("resolutions") or spec.get("resolutions_tier_only") or ["480p", "720p"]
    w, h = payload.get("width"), payload.get("height")
    if not (w and h):
        return "720p" if "720p" in tiers else tiers[-1]
    short = min(int(w), int(h))
    return min(tiers, key=lambda t: abs(_TIER_PX[t] - short))


def _video_size_args(payload: dict, spec: dict) -> dict:
    """resolution (+ aspect_ratio when the model lists them) for a video job."""
    out = {}
    if payload.get("height"):
        out["resolution"] = _tier(payload, spec)
    if spec.get("aspect_ratios") and payload.get("width") and payload.get("height"):
        table = {k: v for k, v in _MUSE_ASPECTS.items() if k in spec["aspect_ratios"]}
        out["aspect_ratio"] = _nearest_aspect(payload["width"], payload["height"], table)
    return out


def _duration(payload: dict, spec: dict):
    """frames / fps in whole seconds, clamped to the model's min/max seconds."""
    if not (payload.get("num_frames") and payload.get("fps")):
        return None
    secs = max(1, round(payload["num_frames"] / payload["fps"]))
    lo, hi = spec.get("min_seconds"), spec.get("max_seconds")
    dur = min(hi, max(lo, secs)) if lo and hi else secs
    if dur != secs:
        print(f"[fal] {payload.get('model')}: {secs} s -> clamped to {dur} s "
              f"(supported {lo}-{hi} s)")
    return str(dur) if spec.get("duration_str") else dur


def _to_fal_args(payload: dict, spec: dict, kind: str) -> dict:
    """Translate contract fields -> fal arguments (per-model tweaks as needed)."""
    args = {"prompt": payload.get("prompt", "")}
    if payload.get("seed"):
        args["seed"] = payload["seed"]
    if kind == "image":
        # FLUX-style image args.
        if payload.get("negative_prompt"):
            args["negative_prompt"] = payload["negative_prompt"]
        if payload.get("num_inference_steps"):
            args["num_inference_steps"] = payload["num_inference_steps"]
        if payload.get("guidance_scale"):
            args["guidance_scale"] = payload["guidance_scale"]
        if payload.get("width") and payload.get("height"):
            args["image_size"] = {"width": payload["width"], "height": payload["height"]}
    if kind == "video":
        # Seedance schema = prompt / resolution / duration / seed (+ image_url
        # for i2v). It does NOT accept negative_prompt — fal rejects unknown
        # fields — so map only the supported ones from the contract.
        dur = _duration(payload, spec)
        if dur:
            args["duration"] = dur
        args.update(_video_size_args(payload, spec))
        if "generate_audio" in payload:
            args["generate_audio"] = bool(payload["generate_audio"])
    if kind == "audio":
        # Seed Audio turns a text prompt into speech; the contract sends the
        # text in `input` (TTS) or `prompt`.
        args["prompt"] = payload.get("input") or payload.get("prompt", "")
    return args


_MUSE_ASPECTS = {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0,
                 "4:3": 4 / 3, "3:4": 3 / 4, "21:9": 21 / 9}
_MUSE_MIN_S, _MUSE_MAX_S = 4, 30


def _nearest_aspect(width, height, table: dict) -> str:
    """Nearest supported aspect-ratio label for width x height (log-space)."""
    import math
    r = math.log(float(width) / float(height))
    return min(table, key=lambda k: abs(math.log(table[k]) - r))


def _to_fal_muse_args(payload: dict, image_url: str):
    """Build args for Meta Muse Video 2 (text-to-video / image-to-video).

    fal accepts only prompt / duration / resolution / aspect_ratio (+ image_url)
    and rejects unknown fields, so seed / negative_prompt / generate_audio are
    dropped. Duration = num_frames / fps rounded and clamped to 4..30 s. The
    aspect ratio is the nearest supported one to the panel's width x height
    (the input strip's image is already resized to that size, so i2v matches
    too). Returns a dict, or a (code, error) tuple on unusable input.
    """
    prompt = (payload.get("prompt") or "").strip()
    if not prompt:
        if not image_url:
            return 400, {"error": "Muse Video 2 needs a prompt"}
        prompt = "Bring this image to life with natural, subtle motion."
    args = {"prompt": prompt[:9964 if image_url else 10000],
            "resolution": "720p"}

    frames, fps = payload.get("num_frames"), payload.get("fps")
    if frames and fps:
        secs = round(float(frames) / float(fps))
        dur = max(_MUSE_MIN_S, min(_MUSE_MAX_S, secs))
        if dur != secs:
            print(f"[fal] Muse Video 2: {frames} frames @ {fps} fps = {secs} s "
                  f"-> clamped to {dur} s (supported {_MUSE_MIN_S}-{_MUSE_MAX_S} s)")
        args["duration"] = dur

    w, h = payload.get("width"), payload.get("height")
    if w and h:
        args["aspect_ratio"] = _nearest_aspect(w, h, _MUSE_ASPECTS)

    if image_url:
        args["image_url"] = image_url
    return args


_REF_TOKEN_RE = re.compile(r"@(?:image|video|audio)\s*\d+", re.IGNORECASE)


def _ensure_ref_tokens(prompt: str, n_img: int, n_vid: int, n_aud: int) -> str:
    """Anchor every supplied reference asset in the prompt.

    Seedance reference-to-video only *uses* a reference asset if the prompt
    names it with an ``@Image1`` / ``@Video1`` / ``@Audio1`` token (fal's docs:
    "reference assets as @Image1, @Video1, @Audio1"). The VSE pickers upload the
    assets, but the user's prompt rarely spells the tokens out, so the model
    silently ignores the picked image. Any supplied asset whose token is missing
    is prepended (in order) — so the picked strip leads as ``@Image1`` and acts
    as the opening/anchor reference instead of being dropped.
    """
    prompt = prompt or ""
    existing = {m.group(0).lower().replace(" ", "")
                for m in _REF_TOKEN_RE.finditer(prompt)}
    missing = []
    for kind, n in (("Image", n_img), ("Video", n_vid), ("Audio", n_aud)):
        for i in range(1, n + 1):
            tok = f"@{kind}{i}"
            if tok.lower() not in existing:
                missing.append(tok)
    if not missing:
        return prompt
    prefix = " ".join(missing)
    return f"{prefix} {prompt}".strip() if prompt else prefix


def _to_fal_ref_args(payload: dict) -> dict:
    """Build args for Seedance reference-to-video (prompt + reference URL lists).

    fal expects ``image_urls`` / ``video_urls`` / ``audio_urls`` lists; we pass
    the uploaded reference image(s), the source/control video, and reference
    audio as data: URLs, and we anchor each one in the prompt with its
    ``@Image1`` / ``@Video1`` / ``@Audio1`` token (see ``_ensure_ref_tokens``).
    """
    imgs = _all_image_data_urls(payload)
    vid = _control_video_data_url(payload)
    vids = [vid] if vid else []
    auds = _all_audio_data_urls(payload)
    args = {"prompt": _ensure_ref_tokens(
        payload.get("prompt", ""), len(imgs), len(vids), len(auds))}
    if payload.get("seed"):
        args["seed"] = payload["seed"]
    if imgs:
        args["image_urls"] = imgs
    if vids:
        args["video_urls"] = vids
    if auds:
        args["audio_urls"] = auds
    args.update(_video_size_args(payload, MODELS.get(payload.get("model"), {})))
    dur = _duration(payload, MODELS.get(payload.get("model"), {}))
    if dur:
        args["duration"] = dur
    if "generate_audio" in payload:
        args["generate_audio"] = bool(payload["generate_audio"])
    return args


def _ensure_render_trigger(prompt: str) -> str:
    """LTX render-to-real keys off a ``3DREAL`` trigger token (its default
    prompt is ``"3DREAL. "``). Prepend it when the user's prompt omits it so the
    photoreal conversion still fires."""
    prompt = (prompt or "").strip()
    if "3dreal" in prompt.lower():
        return prompt
    return f"3DREAL. {prompt}".strip()


def _to_fal_v2v_args(payload: dict) -> dict:
    """Build args for a video-to-video model (LTX 2.3 render-to-real).

    The source 3D/CG render is the required ``video_url`` (uploaded via the
    contract's control/source-video picker); an optional first-frame
    ``image_url`` anchors the look. Maps the contract's prompt / resolution /
    frame count / fps / seed and the Generate Audio toggle. Note fal uses
    ``frames_per_second`` (not ``fps``) and a raw ``num_frames`` count.
    """
    args = {"prompt": _ensure_render_trigger(payload.get("prompt", ""))}
    video = _control_video_data_url(payload)
    if video:
        args["video_url"] = video
    img = _data_url(payload)
    if img:
        args["image_url"] = img
    if payload.get("negative_prompt"):
        args["negative_prompt"] = payload["negative_prompt"]
    if payload.get("seed"):
        args["seed"] = payload["seed"]
    args.update(_video_size_args(payload, MODELS.get(payload.get("model"), {})))
    if payload.get("num_frames"):
        args["num_frames"] = int(payload["num_frames"])
    if payload.get("fps"):
        args["frames_per_second"] = payload["fps"]
    if payload.get("num_inference_steps"):
        args["num_inference_steps"] = payload["num_inference_steps"]
    if payload.get("guidance_scale"):
        args["guidance_scale"] = payload["guidance_scale"]
    if "generate_audio" in payload:
        args["generate_audio"] = bool(payload["generate_audio"])
    return args


def _all_image_data_urls(payload: dict) -> list:
    """data: URLs for every reference image (multi-ref ids, else the single one)."""
    out = []
    for fid in payload.get("reference_file_ids") or []:
        if fid in _FILES:
            data, ctype = _FILES[fid]
            out.append(f"data:{ctype};base64," + base64.b64encode(data).decode())
    if not out:
        single = _data_url(payload)
        if single:
            out.append(single)
    return out


def _control_video_data_url(payload: dict) -> str:
    """data: URL for the source/control video (control_file_id / video_file_id)."""
    for key in ("control_file_id", "video_file_id"):
        fid = payload.get(key)
        if fid and fid in _FILES:
            data, ctype = _FILES[fid]
            return f"data:{ctype or 'video/mp4'};base64," + base64.b64encode(data).decode()
    return ""


def _all_audio_data_urls(payload: dict) -> list:
    """data: URLs for reference audio (reference_audio_ids) -> fal audio_urls."""
    out = []
    for fid in payload.get("reference_audio_ids") or []:
        if fid in _FILES:
            data, ctype = _FILES[fid]
            out.append(f"data:{ctype or 'audio/mpeg'};base64," + base64.b64encode(data).decode())
    return out


def _data_url(payload: dict) -> str:
    """Return a data: URL for the init image (uploaded file or inline b64)."""
    if payload.get("image_file_id") and payload["image_file_id"] in _FILES:
        data, ctype = _FILES[payload["image_file_id"]]
        return f"data:{ctype};base64," + base64.b64encode(data).decode()
    if payload.get("image_b64"):
        return "data:image/png;base64," + payload["image_b64"]
    return ""


def _first_media_url(result: dict) -> str:
    """Find a media URL in a fal result (shapes vary by model)."""
    if not isinstance(result, dict):
        return ""
    for key in ("video", "image", "audio"):
        v = result.get(key)
        if isinstance(v, dict) and v.get("url"):
            return v["url"]
    for key in ("images", "videos"):
        v = result.get(key)
        if isinstance(v, list) and v and isinstance(v[0], dict) and v[0].get("url"):
            return v[0]["url"]
    if result.get("url"):
        return result["url"]
    return ""


# --------------------------------------------------------------------------
# HTTP handler
# --------------------------------------------------------------------------
class Handler(BaseAdapterHandler):
    log_tag = "fal"

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/v1/health":
            return self.send_json(*_swap(route_health()))
        if path == "/v1/models":
            return self.send_json(*_swap(route_models()))
        if path.startswith("/v1/jobs/"):
            return self.send_json(*_swap(route_job_status(path.rsplit("/", 1)[1])))
        if path.startswith("/v1/files/"):
            fid = path.rsplit("/", 1)[1]
            item = _FILES.get(fid)
            if not item:
                return self.send_json({"error": "no such file"}, 404)
            data, ctype = item
            return self.send_bytes(data, ctype)
        return self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/v1/files":
            _fields, files = self.read_multipart()
            return self.send_json(*_swap(route_upload(files)))
        if path in ("/v1/videos", "/v1/images/generations", "/v1/audio/speech"):
            payload = self.read_json()
            kind = {"/v1/videos": "video", "/v1/images/generations": "image",
                    "/v1/audio/speech": "audio"}[path]
            return self.send_json(*_swap(_submit(payload, kind)))
        return self.send_json({"error": "not found"}, 404)


def _swap(result):
    """Route fns return (code, obj); send_json takes (obj, code)."""
    code, obj = result
    return obj, code


def main():
    global FAL_KEY
    ap = argparse.ArgumentParser(description="Pallaidium <-> fal.ai adapter")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--fal-key", default=FAL_KEY, help="fal.ai API key (or set FAL_KEY)")
    args = ap.parse_args()
    FAL_KEY = args.fal_key or ""

    banner = "[fal] FAL_KEY set" if FAL_KEY else \
        "[fal] WARNING: no FAL_KEY — set it in Pallaidium's Remote Backend Key field"
    serve(Handler, host=args.host, port=args.port, banner=banner)


if __name__ == "__main__":
    main()
