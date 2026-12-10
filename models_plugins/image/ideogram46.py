"""Ideogram 4.6 dev: precise image editing with reference images, and text-to-image.

diffusers Ideogram46Pipeline (diffusers main, PR #15555; needs transformers
>= 5.18). One 9.3B single-stream DiT with Qwen3-VL-8B as text encoder; 12 steps,
no classifier-free guidance (guidance > 1 adds a negative-prompt pass).

Weights (scene.ideo46_weights):
  sdnq8 / sdnq4  OzzyGT's pre-quantized SDNQ repos (transformer + text encoder;
                 Hadamard rotation; need sdnq >= 0.3.0)
  bf16           the official gated repo (38 GB download incl. the magic-prompt
                 LoRA; accept the license and set an HF token)

Reference images: the active input strip (if any) comes first as "image 1",
then the shared klein_strip_N pickers as image 2, 3, ... With references the
output takes the size of image 1 by default (scene.ideo46_match_ref), which is
what lets snapback (scene.ideo46_snapback) paste back every pixel the edit did
not touch.

Layout boxes ride the prompt text: Box Editor JSON (and FLUX.3 layout prompts)
become a compositional caption for text-to-image, and an instruction caption
(boxes -> position words, source boxes -> keep / move / remove) for edits; see
utils/ideogram46_caption.py. Plain text goes to the model as typed.

Recast (scene.ideo46_recast): image 1 is a still or a contact sheet; each Ref.
with a role (scene.ideo46_role_N: "man", "woman", "location", ...) replaces that
person or the surroundings. Every still is edited on its own, in one job, and
pasted back; see utils/ideogram46_recast.py.

Not wired yet: Ideogram's magic prompt (Qwen3-VL + LoRA on the text encoder).
"""

from ...models.base import ModelPlugin, InputSpec, UISection, ParamSpec, ModelInputs
from ...utils.helpers import gfx_device, keep_cpu_weights_on_offload, low_vram
from .flux3_klein import _access_error, _access_status, _in_cache, _total_vram_gib


_OFFICIAL = "ideogram-ai/Ideogram-4.6-dev"
_REPOS = {
    "sdnq8": "OzzyGT/ideogram_4_6_dev_sdnq_dynamic_8bit",
    "sdnq4": "OzzyGT/ideogram_4_6_dev_sdnq_dynamic_4bit",
    "bf16":  _OFFICIAL,
}
_SDNQ_MIN = (0, 3, 0)   # the OzzyGT model cards ask for sdnq >= 0.3.0
_CHECK_FILES = {
    "sdnq8": ("model_index.json", "transformer/diffusion_pytorch_model.safetensors",
              "text_encoder/model.safetensors"),
    "sdnq4": ("model_index.json", "transformer/diffusion_pytorch_model.safetensors",
              "text_encoder/model.safetensors"),
    "bf16":  ("model_index.json",),
}
_DOWNLOAD_GB = {"sdnq8": 19, "sdnq4": 12, "bf16": 38}
# Weights (+ headroom for ~40k tokens at 4K with references) to stay resident.
_RESIDENT_GIB = {"sdnq8": 26, "sdnq4": 18, "bf16": 48}

_MAX_REFS = 10                  # the input strip + 9 Ref. pickers
_MAX_REF_TOKENS = 20480         # pipeline limit per prompt, one token per 32x32 px
_MIN_SIDE, _MAX_SIDE = 256, 8192
_MAX_PIXELS = 4096 * 4096
_MAX_ASPECT = 6.0
_STILL_SIDE = 1536              # Recast: long side each still is edited at
_SHEET_SIDE = 4096              # Recast: largest side of the reassembled sheet


def _sdnq_version_ok() -> None:
    import re
    try:
        from importlib.metadata import version as _dist_version
        version = _dist_version("sdnq")
    except Exception:
        return
    parts = tuple(int(p) for p in re.findall(r"\d+", version)[:3])
    if parts and parts < _SDNQ_MIN:
        raise RuntimeError(
            f"Ideogram 4.6 SDNQ weights need sdnq {'.'.join(map(str, _SDNQ_MIN))} or newer "
            f"(found {version}). Run Install Dependencies in the add-on Preferences, then restart Blender."
        )


def _gated_message(repo: str) -> str:
    return (
        f"No access to {repo}: the model is gated and this Hugging Face account has not accepted "
        f"its license. Open huggingface.co/{repo}, log in with the account of the token set in the "
        "add-on Preferences, and accept the Ideogram 4.6 license. Then run again."
    )


def _weights_of(scene) -> str:
    weights = getattr(scene, "ideo46_weights", "sdnq8")
    return weights if weights in _REPOS else "sdnq8"


def _fit_size(width: int, height: int, grid: int = 16):
    """Panel size -> a size the pipeline accepts (grid multiple, 256-8192, <= 16 MP, <= 6:1)."""
    w, h = max(1, int(width)), max(1, int(height))
    if w * h > _MAX_PIXELS:
        s = (_MAX_PIXELS / (w * h)) ** 0.5
        w, h = w * s, h * s
    if max(w, h) / min(w, h) > _MAX_ASPECT:
        raise RuntimeError(f"Ideogram 4.6: {int(w)}x{int(h)} is wider than 6:1, which the model does not support.")
    if min(w, h) < _MIN_SIDE:
        s = _MIN_SIDE / min(w, h)
        w, h = w * s, h * s
    w = min(_MAX_SIDE, max(_MIN_SIDE, round(w / grid) * grid))
    h = min(_MAX_SIDE, max(_MIN_SIDE, round(h / grid) * grid))
    while w * h > _MAX_PIXELS:   # rounding up can step just past 16 MP
        w, h = (w - grid, h) if w >= h else (w, h - grid)
    return w, h


def _valid_size(width: int, height: int) -> bool:
    """True when the pipeline could output *width* x *height* (bar the 16 px grid)."""
    w, h = int(width), int(height)
    return (min(w, h) >= _MIN_SIDE and max(w, h) <= _MAX_SIDE and w * h <= _MAX_PIXELS
            and max(w, h) / min(w, h) <= _MAX_ASPECT)


class Ideogram46Plugin(ModelPlugin):
    MODEL_ID     = _OFFICIAL
    DISPLAY_NAME = "Ideogram 4.6 dev"
    DESCRIPTION  = (
        "Ideogram 4.6 dev (12 steps): precise edits from up to 10 reference images, and "
        "text-to-image up to 4K. Box Editor layouts become Ideogram captions. SDNQ 8/4-bit by default. "
        "Non-commercial license (free commercial use under US$1M revenue)"
    )
    MODEL_TYPE   = "image"
    INPUTS       = (InputSpec.PROMPT | InputSpec.NEG_PROMPT | InputSpec.IMAGE
                    | InputSpec.LORA | InputSpec.HF_TOKEN)
    UI_SECTIONS  = [
        UISection.PROMPT, UISection.NEG_PROMPT, UISection.IMAGE_STRIP,
        UISection.RESOLUTION, UISection.FRAMES, UISection.STEPS, UISection.GUIDANCE,
        UISection.SEED, UISection.LORA,
    ]
    # The only preset is V4_6_TURBO_12: 12 steps, no guidance.
    PARAMS            = ParamSpec(steps=12, guidance=1.0)
    REQUIRED_PACKAGES = ["torch", "diffusers", "transformers", "sdnq"]
    supports_inpaint  = False  # region edits go through the prompt (and snapback)
    supports_img2img  = False  # the input strip is a reference, not an init image
    uses_strip_power  = False
    uses_box_editor   = True
    LOAD_VARIANT_KEYS = ("ideo46_weights",)

    # ------------------------------------------------------------------ load

    def load(self, prefs, scene, **kw):
        import torch

        weights = _weights_of(scene)
        repo = _REPOS[weights]
        gated = repo == _OFFICIAL
        cache_dir = prefs.hf_cache_dir or None
        cached = _in_cache(repo, _CHECK_FILES[weights], cache_dir)
        if prefs.local_files_only and not cached:
            raise RuntimeError(
                f"{self.DISPLAY_NAME} ({weights}) is not downloaded yet and 'Use Local Files Only' is on. "
                f"Uncheck it in the add-on Preferences to download (~{_DOWNLOAD_GB[weights]} GB, once)."
            )
        try:
            from diffusers import Ideogram46Pipeline
        except ImportError as exc:
            raise RuntimeError(
                "Ideogram 4.6 needs diffusers from git main (Ideogram46Pipeline, PR #15555) and "
                f"transformers >= 5.18. Run Install Dependencies, then restart Blender. ({exc})"
            ) from exc
        if weights.startswith("sdnq"):
            _sdnq_version_ok()
            import sdnq  # noqa: F401  (registers the SDNQ quantizer)

        hub = dict(cache_dir=cache_dir, local_files_only=prefs.local_files_only)
        print(f"Loading {repo} (weights={weights})…")
        try:
            pipe = Ideogram46Pipeline.from_pretrained(repo, dtype=torch.bfloat16, **hub)
        except Exception as exc:
            if _access_error(exc):
                raise RuntimeError(_gated_message(repo)) from exc
            raise

        # Decode in tiles only past 2048 px a side: a 4K decode in one piece runs out of memory.
        vae = pipe.vae
        if hasattr(vae, "use_tiling") and hasattr(vae, "tile_sample_min_size"):
            vae.use_tiling = True
            vae.tile_sample_min_size = 2048
            if hasattr(vae, "tile_latent_min_size"):
                vae.tile_latent_min_size = 2048 // (2 ** (len(vae.config.block_out_channels) - 1))

        self._load_loras(pipe, scene, kw.get("enabled_items") or [], weights)

        on_gpu = gfx_device == "cuda" and not low_vram() and _total_vram_gib() >= _RESIDENT_GIB[weights]
        if gfx_device == "mps":
            pipe.to("mps")
            placement = "on Apple GPU (MPS)"
        elif on_gpu:
            pipe.to("cuda")
            placement = "resident on GPU"
        elif gfx_device == "cuda":
            # Whole-component moves only: group offload can strand SDNQ scale and
            # zero-point buffers on the CPU (see the Qwen-Image 2.1 plugin).
            # Without this every move back to the CPU keeps ~20 GB of RAM for good.
            for part in (pipe.text_encoder, pipe.transformer, pipe.vae):
                keep_cpu_weights_on_offload(part)
            pipe.enable_model_cpu_offload()
            placement = f"component CPU offload ({_total_vram_gib():.0f} GB VRAM)"
        else:
            placement = "on CPU (no CUDA GPU found) — expect very slow generation"
        print(f"Ideogram 4.6: {placement}")
        return {"pipe": pipe, "converter": None, "refiner": None, "preprocessor": None}

    @staticmethod
    def _load_loras(pipe, scene, enabled_items, weights):
        if not enabled_items:
            return
        from ...utils.helpers import clean_filename, bpy
        folder = bpy.path.abspath(getattr(scene, "lora_folder", "") or "")
        names, strengths = [], []
        try:
            for item in enabled_items:
                name = clean_filename(item.name).replace(".", "")
                pipe.load_lora_weights(folder, weight_name=item.name + ".safetensors", adapter_name=name)
                names.append(name)
                strengths.append(item.weight_value)
                print(f"Ideogram 4.6: LoRA '{item.name}' loaded (adapter='{name}', weight={item.weight_value:.2f})")
            pipe.set_adapters(names, adapter_weights=strengths)
        except Exception as exc:
            hint = "" if weights == "bf16" else " LoRAs may not attach to quantized weights: set Weights to BF16."
            raise RuntimeError(f"Ideogram 4.6: LoRA loading failed ({exc}).{hint}") from exc

    # ------------------------------------------------------------------ UI

    def draw_custom_ui(self, col, context) -> bool:
        scene = context.scene
        # Strip refs live in the scene shown in the VSE (context.sequencer_scene
        # in Blender 5.x), which can differ from the active scene.
        vse_scene = getattr(context, "sequencer_scene", None) or scene
        try:
            col.prop(scene, "input_strips", text="Input")
        except Exception:
            pass
        col.prop(scene, "ideo46_recast")
        recast = scene.ideo46_recast
        if recast:
            hint = col.box().column(align=True)
            hint.label(text="Input strip (or a Ref. without role): the source")
            hint.label(text="Roles: man, woman, location: describe the place")
            hint.label(text="Prompt, one number per still, left to right:")
            hint.label(text="1: the woman looks left; the man is seen from behind")
            hint.label(text="2: keep")
            hint.label(text="Batch: one META per shot: video + text note")
            hint.label(text="+ image for that shot's own background")
        if vse_scene.sequence_editor is None:
            return True
        for i in range(1, scene.klein_visible_strips + 1):
            row = col.row(align=True)
            row.prop_search(
                vse_scene, f"klein_strip_{i}", vse_scene.sequence_editor, "strips",
                text="Ref.", icon="FILE_IMAGE",
            )
            row.operator("sequencer.strip_picker", text="", icon="EYEDROPPER").action = f"klein_select{i}"
            if i == scene.klein_visible_strips and scene.klein_visible_strips < 9:
                if scene.klein_visible_strips > 3:
                    row.operator("object.klein_hide_strip", text="", icon="REMOVE").strip_index = i
                row.operator("object.klein_add_strip", text="", icon="ADD")
            if recast:
                col.prop(scene, f"ideo46_role_{i}", text="Role")
        return True

    def needs_hf_token(self, context) -> bool:
        return _REPOS[_weights_of(context.scene)] == _OFFICIAL

    def draw_model_options_ui(self, col, context):
        scene = context.scene
        sub = col.column(align=True)
        sub.prop(scene, "ideo46_weights", text="Weights")
        size = sub.row()
        size.active = not scene.ideo46_recast  # Recast keeps the source layout
        size.prop(scene, "ideo46_match_ref", text="Output Size of Image 1")
        snap = sub.row()
        snap.active = scene.ideo46_match_ref or scene.ideo46_recast
        snap.prop(scene, "ideo46_snapback", text="Snapback")
        self._draw_download_info(col, context)

    def _draw_download_info(self, col, context):
        try:
            from ...utils.helpers import ADDON_ID
            prefs = context.preferences.addons[ADDON_ID].preferences
        except Exception:
            return
        weights = _weights_of(context.scene)
        repo = _REPOS[weights]
        if _in_cache(repo, _CHECK_FILES[weights], getattr(prefs, "hf_cache_dir", "") or None):
            return
        box = col.box().column(align=True)
        box.label(text=f"Not downloaded yet: ~{_DOWNLOAD_GB[weights]} GB on first run", icon="IMPORT")
        if repo == _OFFICIAL:
            local_only = getattr(prefs, "local_files_only", False)
            access = "unknown" if local_only else _access_status(repo)
            if access == "denied":
                box.label(text="License not accepted: downloads are refused", icon="ERROR")
                box.operator("wm.url_open", text="Accept License", icon="URL").url = f"https://huggingface.co/{repo}"
            elif access == "ok":
                box.label(text="License accepted", icon="CHECKMARK")
            else:
                box.label(text="Gated: accept the Ideogram license on the model page", icon="LOCKED")
                box.operator("wm.url_open", text="Open Model Page", icon="URL").url = f"https://huggingface.co/{repo}"
        if getattr(prefs, "local_files_only", False):
            box.label(text="'Use Local Files Only' is on: downloads are blocked", icon="ERROR")

    # ------------------------------------------------------------------ generate

    @classmethod
    def _reference_images(cls, inputs: ModelInputs, scene) -> list:
        from PIL import Image as _PILImage
        refs = [inputs.image.convert("RGB")] if inputs.image is not None else []
        for n in range(1, 10):
            path = getattr(scene, f"klein_strip_{n}_path", "")
            if not path:
                continue
            try:
                refs.append(_PILImage.open(path).convert("RGB"))
            except Exception as exc:
                print(f"Ideogram 4.6: reference '{path}' could not be opened: {exc}")
        if len(refs) > _MAX_REFS:
            print(f"Ideogram 4.6: {len(refs)} references, keeping the first {_MAX_REFS}")
            refs = refs[:_MAX_REFS]
        return cls._fit_refs(refs)

    @staticmethod
    def _fit_refs(refs: list) -> list:
        """Resize references to what the pipeline accepts."""
        from PIL import Image as _PILImage
        refs = list(refs)
        for i, img in enumerate(refs):
            w, h = img.size
            if max(w, h) / min(w, h) > _MAX_ASPECT:
                raise RuntimeError(f"Ideogram 4.6: reference image {i + 1} ({w}x{h}) is wider than 6:1.")
            # The pipeline refuses sides under 256 px and never upscales.
            if min(w, h) < _MIN_SIDE:
                s = _MIN_SIDE / min(w, h)
                refs[i] = img.resize((round(w * s), round(h * s)), _PILImage.Resampling.LANCZOS)

        # All references share 20480 tokens of 32x32 px; shrink them evenly past that.
        tokens = sum((r.width // 32) * (r.height // 32) for r in refs)
        if tokens > _MAX_REF_TOKENS:
            s = (_MAX_REF_TOKENS / tokens) ** 0.5 * 0.98
            print(f"Ideogram 4.6: references use {tokens} tokens (limit {_MAX_REF_TOKENS}) — scaling by {s:.2f}")
            refs = [r.resize((max(_MIN_SIDE, round(r.width * s)), max(_MIN_SIDE, round(r.height * s))),
                             _PILImage.Resampling.LANCZOS) for r in refs]
        return refs

    def generate(self, pipe_obj, inputs: ModelInputs, scene, prefs):
        import torch
        from ...utils.ideogram46_caption import to_ideogram46_prompt

        pipe = pipe_obj["pipe"]
        if getattr(scene, "ideo46_recast", False):
            return self._recast(pipe, inputs, scene)
        refs = self._reference_images(inputs, scene)
        prompt = to_ideogram46_prompt(inputs.prompt, len(refs))
        if prompt != inputs.prompt:
            print(f"Ideogram 4.6 caption: {prompt}")

        guidance = float(inputs.guidance)
        kwargs = dict(
            prompt=prompt,
            num_inference_steps=max(1, int(inputs.steps)),
            guidance_scale=guidance if guidance > 1.0 else 1.0,
            callback_on_step_end=self.step_callback(inputs),
        )
        if guidance > 1.0 and inputs.neg_prompt:
            kwargs["negative_prompt"] = inputs.neg_prompt
        if inputs.seed != 0:
            kwargs["generator"] = torch.Generator().manual_seed(inputs.seed)

        match_ref = bool(refs) and getattr(scene, "ideo46_match_ref", True)
        if refs:
            kwargs["reference_images"] = [refs]
            # Snapback only acts when the output has image 1's size.
            kwargs["snapback"] = bool(match_ref and getattr(scene, "ideo46_snapback", True))
        final_size = None
        if match_ref:
            size = f"{refs[0].width}x{refs[0].height} (image 1)"
        else:
            kwargs["width"], kwargs["height"] = _fit_size(inputs.width, inputs.height)
            size = f"{kwargs['width']}x{kwargs['height']}"
            # Off the 16 px grid (e.g. 1080): generate at the nearest grid size,
            # then resize to the exact panel size, as the pipeline does for edits.
            if (kwargs["width"], kwargs["height"]) != (inputs.width, inputs.height) \
                    and _valid_size(inputs.width, inputs.height):
                final_size = (int(inputs.width), int(inputs.height))
                size += f" -> {final_size[0]}x{final_size[1]}"
        print(f"Ideogram 4.6: {len(refs)} reference(s), {size}, {kwargs['num_inference_steps']} steps, "
              f"guidance {kwargs['guidance_scale']:.1f}")

        self.set_phase(inputs, "Generating")
        try:
            image = pipe(**kwargs).images[0]
        except ImportError as exc:
            if "opencv" in str(exc).lower():
                raise RuntimeError("Ideogram 4.6: snapback needs opencv-python — turn Snapback off "
                                   "or run Install Dependencies.") from exc
            raise
        image = image.convert("RGB")
        if final_size is not None and image.size != final_size:
            from PIL import Image as _PILImage
            image = image.resize(final_size, _PILImage.Resampling.BICUBIC)
        return image

    # ------------------------------------------------------------------ recast

    @staticmethod
    def _recast_inputs(inputs: ModelInputs, scene):
        """(source, people, location): people = [(name, look, image)], location = (look, image)."""
        from PIL import Image as _PILImage
        from ...utils.ideogram46_recast import parse_role, is_location, take_background

        source = inputs.image.convert("RGB") if inputs.image is not None else None
        people, location = [], None
        for n in range(1, 10):
            path = getattr(scene, f"klein_strip_{n}_path", "")
            name, look = parse_role(getattr(scene, f"ideo46_role_{n}", ""))
            if not path:
                if name:
                    raise RuntimeError(
                        f"Ideogram 4.6 Recast: Ref. {n} has the role '{name}' but no image. Pick the strip "
                        f"again (its name may no longer exist in this scene), or clear the role."
                    )
                continue
            try:
                img = _PILImage.open(path).convert("RGB")
            except Exception as exc:
                raise RuntimeError(f"Ideogram 4.6 Recast: Ref. {n} could not be opened ({exc})") from exc
            if not name:
                if source is None:
                    source = img
                else:
                    print(f"Ideogram 4.6 Recast: Ref. {n} has no role, ignored")
            elif is_location(name):
                location = (look, img)
            else:
                people.append((name, look, img))
        if source is None:
            raise RuntimeError("Ideogram 4.6 Recast needs a source: an input strip, or a Ref. with an empty Role.")
        # A shot's own background (an image inside its META) replaces the location
        # Ref. Its description is the "background: ..." part of the shot's text,
        # else the location Ref.'s (right only if both show the same things).
        own = getattr(scene, "ideo46_location_path", "")
        _prompt, look = take_background(inputs.prompt)
        if look and not own and location:
            location = (look, location[1])
        if own:
            try:
                location = (look or (location[0] if location else ""), _PILImage.open(own).convert("RGB"))
            except Exception as exc:
                raise RuntimeError(f"Ideogram 4.6 Recast: the shot's background could not be opened ({exc})") from exc
            print(f"Ideogram 4.6 Recast: this shot has its own background: {own}")
        if not people and location is None:
            raise RuntimeError("Ideogram 4.6 Recast: give at least one Ref. a Role (e.g. man, woman or location).")
        return source, people, location

    def _recast(self, pipe, inputs: ModelInputs, scene):
        import torch
        from PIL import Image as _PILImage
        from ...utils import ideogram46_recast as rc

        source, people, location = self._recast_inputs(inputs, scene)
        if location and not location[0]:
            print("Ideogram 4.6 Recast: the location has no description, so the model may keep the old "
                  "background. Write it in the Role, e.g. 'location: white columns, glass dome, ferns'")

        text = rc.take_background(inputs.prompt)[0]   # used by _recast_inputs
        # How the new location is lit: "light: ..." in the shot's text, else in the Role.
        text, light = rc.take_light(text)
        if location:
            look, role_light = rc.take_light(location[0])
            location, light = (look, location[1]), light or role_light
        layout = rc.boxes_from_layout(text, source.width, source.height)
        if layout:
            stills = layout
        else:
            common, notes = rc.parse_notes(text)
            boxes = rc.find_stills(source)
            stills = [(box, ". ".join(t for t in (common, notes.get(i, "")) if t) if not rc.is_keep(notes.get(i, ""))
                       else notes[i]) for i, box in enumerate(boxes, 1)]
            extra = sorted(n for n in notes if not 1 <= n <= len(boxes))
            if extra:
                print(f"Ideogram 4.6 Recast: found {len(boxes)} still(s), ignoring note(s) for {extra}")

        # Size each still is edited at, and the scale of the reassembled sheet.
        sizes = []
        for (x0, y0, x1, y1), _note in stills:
            s = max(1.0, _STILL_SIDE / max(x1 - x0, y1 - y0))
            sizes.append(_fit_size((x1 - x0) * s, (y1 - y0) * s))
        scales = sorted(w / (box[2] - box[0]) for (w, _h), (box, _n) in zip(sizes, stills))
        scale = max(1.0, min(scales[len(scales) // 2], _SHEET_SIDE / max(source.size)))
        sheet = source.resize((round(source.width * scale), round(source.height * scale)),
                              _PILImage.Resampling.LANCZOS)

        steps = max(1, int(inputs.steps))
        guidance = float(inputs.guidance)
        todo = [i for i, (_box, note) in enumerate(stills) if not rc.is_keep(note)]
        print(f"Ideogram 4.6 Recast: {len(stills)} still(s), editing {len(todo)}; cast: "
              f"{', '.join(p[0] for p in people) or 'unchanged'}; location: {'yes' if location else 'unchanged'}")

        for done, i in enumerate(todo):
            if inputs.should_cancel is not None and inputs.should_cancel():
                break
            box, note = stills[i]
            cast = rc.present_roles(people, note)
            # build_caption only orders the third field, so it can carry images.
            prompt, images = rc.build_caption(cast, location, note, light)
            still = source.crop(box).resize(sizes[i], _PILImage.Resampling.LANCZOS)
            self.set_phase(inputs, f"Still {done + 1}/{len(todo)}")
            print(f"Ideogram 4.6 Recast: still {i + 1} at {sizes[i][0]}x{sizes[i][1]}: {prompt}")

            def _step(_pipe, step, _timestep, callback_kwargs, _done=done):
                if inputs.progress_fn is not None:
                    inputs.progress_fn(_done * steps + step + 1, len(todo) * steps)
                return callback_kwargs

            kwargs = dict(
                prompt=prompt,
                reference_images=[self._fit_refs([still] + images)],
                num_inference_steps=steps,
                guidance_scale=guidance if guidance > 1.0 else 1.0,
                snapback=bool(getattr(scene, "ideo46_snapback", True)),
                callback_on_step_end=_step,
            )
            if guidance > 1.0 and inputs.neg_prompt:
                kwargs["negative_prompt"] = inputs.neg_prompt
            if inputs.seed != 0:
                kwargs["generator"] = torch.Generator().manual_seed(inputs.seed)
            try:
                result = pipe(**kwargs).images[0].convert("RGB")
            except ImportError as exc:
                if "opencv" in str(exc).lower():
                    raise RuntimeError("Ideogram 4.6: snapback needs opencv-python — turn Snapback off "
                                       "or run Install Dependencies.") from exc
                raise

            x0, y0, x1, y1 = (round(v * scale) for v in box)
            sheet.paste(result.resize((x1 - x0, y1 - y0), _PILImage.Resampling.LANCZOS), (x0, y0))
        return sheet
