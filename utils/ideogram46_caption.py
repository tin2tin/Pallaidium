"""Prompts for Ideogram 4.6 dev: Box Editor JSON -> the model's two caption formats.

Ideogram 4.6 was trained on two structured captions (ideogram-oss/ideogram4.6,
docs/prompting.md and src/ideogram4/caption_verifier.py):

* Text-to-image: a compositional caption, the same structure the Box Editor
  writes (``high_level_description`` / ``style_description`` /
  ``compositional_deconstruction`` with ``[top, left, bottom, right]`` boxes on a
  0-1000 grid). It only needs cleaning: the Box Editor's FLUX.3 keys (``id``,
  ``src_bbox``, ``from_ref``, ``remove``, ``edit``, ``background_id``) go, keys
  are put in the order the model was trained on, palettes are upper-cased.

* Edits (one or more reference images): an ``instruction_caption`` with no
  bounding boxes at all. Box Editor boxes become the cardinal position words
  Ideogram's own image-to-image system prompt uses ("top-left" ... "bottom-right"),
  and FLUX.3-style source boxes (keep / move / remove from ``ref_image_N``)
  become the matching ``*_same`` / ``*_move`` / ``*_remove`` instruction types.

FLUX.3 layout prompts (caption + region table) are converted through
flux3_layout.flux3_to_ideogram first. A caption already in a 4.6 format is
re-serialized compactly; plain text passes through unchanged (the model reads
natural language too). Pure Python (no bpy) so the queue worker can call it.
"""

import json
import re

from .flux3_layout import flux3_to_ideogram, parse_ideogram_json, split_flux3_layout

_HEX_RE = re.compile(r"^#[0-9A-F]{6}$")
_TAG_RE = re.compile(r"\s*<[A-Za-z][A-Za-z0-9_]*>")   # FLUX.3 region tags: <obj_1>

_STYLE_ORDER_PHOTO = ("aesthetics", "lighting", "photo", "medium", "color_palette")
_STYLE_ORDER_ART = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
_INSTRUCTION_KEYS = (
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
)


def _dumps(obj) -> str:
    # The serialization the model card and caption verifier use.
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _palette(colors, limit: int) -> list:
    out = []
    for c in colors or []:
        c = str(c).strip().upper()
        if not c.startswith("#"):
            c = "#" + c
        if _HEX_RE.match(c) and c not in out:
            out.append(c)
    return out[:limit]


def _box(box):
    """[top, left, bottom, right] as ints clamped to 0-1000, or None."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        y0, x0, y1, x1 = (int(round(float(v))) for v in box)
    except (TypeError, ValueError):
        return None
    y0, y1 = sorted((max(0, min(1000, y0)), max(0, min(1000, y1))))
    x0, x1 = sorted((max(0, min(1000, x0)), max(0, min(1000, x1))))
    return [y0, x0, y1, x1]


def _clean(text) -> str:
    return _TAG_RE.sub("", str(text or "")).strip()


# ---------------------------------------------------------------------------
# Text-to-image: compositional caption
# ---------------------------------------------------------------------------

def _style(style: dict) -> dict:
    if not isinstance(style, dict):
        return {}
    order = _STYLE_ORDER_PHOTO if (style.get("photo") or "").strip() else _STYLE_ORDER_ART
    out = {}
    for key in order:
        if key == "color_palette":
            pal = _palette(style.get(key), 16)
            if pal:
                out[key] = pal
        else:
            val = str(style.get(key) or "").strip()
            if val:
                out[key] = val
    return out


def to_compositional(data: dict) -> dict:
    """Box Editor / Ideogram dict -> a clean Ideogram 4.6 text-to-image caption."""
    comp = data.get("compositional_deconstruction") or {}
    elements = []
    for elem in comp.get("elements") or []:
        if not isinstance(elem, dict) or elem.get("remove"):
            continue   # a removal has no meaning without a reference image
        is_text = elem.get("type") == "text"
        out = {"type": "text" if is_text else "obj"}
        box = _box(elem.get("bbox"))
        if box is not None:
            out["bbox"] = box
        if is_text:
            out["text"] = str(elem.get("text") or "")
        desc = _clean(elem.get("desc"))
        if desc or not is_text:
            out["desc"] = desc
        pal = _palette(elem.get("color_palette"), 5)
        if pal:
            out["color_palette"] = pal
        elements.append(out)

    caption = {}
    hld = _clean(data.get("high_level_description"))
    if hld:
        caption["high_level_description"] = hld
    style = _style(data.get("style_description") or {})
    if style:
        caption["style_description"] = style
    caption["compositional_deconstruction"] = {
        "background": _clean(comp.get("background")),
        "elements": elements,
    }
    return caption


# ---------------------------------------------------------------------------
# Edits: instruction caption
# ---------------------------------------------------------------------------

def position_words(box) -> str:
    """Ideogram's cardinal position for a 0-1000 box (viewer's left/right)."""
    y0, x0, y1, x1 = box
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    row = "top" if cy < 1000 / 3 else ("bottom" if cy > 2000 / 3 else "center")
    col = "left" if cx < 1000 / 3 else ("right" if cx > 2000 / 3 else "center")
    if row == col == "center":
        return "center"
    if row == "center":
        return f"center-{col}"
    return f"{row}-{col}"


def _placement(box) -> str:
    """Position plus a rough size, e.g. 'at the top-left, small'."""
    pos = position_words(box)
    where = "in the center" if pos == "center" else f"at the {pos}"
    area = (box[2] - box[0]) * (box[3] - box[1]) / 1e6
    if area >= 0.6:
        return f"{where}, filling most of the frame"
    if area >= 0.25:
        return f"{where}, large"
    if area <= 0.03:
        return f"{where}, small"
    return where


def _subject(elem: dict) -> str:
    """How an element is named in an instruction: its desc, or its quoted text."""
    desc = _clean(elem.get("desc")).rstrip(".")
    if elem.get("type") == "text":
        text = str(elem.get("text") or "").strip()
        quoted = f'the text "{text}"' if text else "the text"
        return f"{quoted} ({desc})" if desc else quoted
    if not desc:
        return "the element"
    # Lower-case a leading capital so it reads mid-sentence; keep acronyms.
    first = desc.split()[0]
    if first[0].isupper() and (len(first) == 1 or first[1:].islower()):
        desc = desc[0].lower() + desc[1:]
    return desc


def _colors(elem: dict) -> str:
    pal = _palette(elem.get("color_palette"), 5)
    return f", in the colours {', '.join(pal)}" if pal else ""


def to_instruction(data: dict, n_refs: int) -> dict:
    """Box Editor / Ideogram dict -> an Ideogram 4.6 instruction caption.

    *n_refs* reference images are passed with the prompt; Box Editor elements
    with a source box come from ref_image_N (0-based ``from_ref``), which the
    caption calls "image N+1".
    """
    comp = data.get("compositional_deconstruction") or {}
    changes, same, style_changes, style_same = [], [], [], []
    # An edit layout (FLUX.3 source boxes, or the layout's edit flag) describes
    # the reference: its background and style are what stays. A plain layout
    # with references describes the target: its background and style are changes.
    edit_layout = bool(comp.get("edit")) or any(
        isinstance(e, dict) and e.get("src_bbox") for e in comp.get("elements") or [])

    def _img(elem) -> str:
        idx = int(elem.get("from_ref", 0) or 0)
        return f"image {min(max(idx, 0), max(n_refs - 1, 0)) + 1}"

    background = _clean(comp.get("background"))
    if background and edit_layout:
        same.append({
            "type": "background_reference",
            "desc": f"The background of image 1, {background[0].lower() + background[1:]}",
        })
    elif background:
        changes.append({
            "type": "background_variation",
            "desc": f"Replace the background of image 1 with {background[0].lower() + background[1:]}",
        })

    for elem in comp.get("elements") or []:
        if not isinstance(elem, dict):
            continue
        kind = "text" if elem.get("type") == "text" else "object"
        name = _subject(elem)
        src = _box(elem.get("src_bbox"))
        tgt = _box(elem.get("bbox"))
        if src is not None:
            img = _img(elem)
            if elem.get("remove"):
                changes.append({
                    "type": f"{kind}_remove",
                    "desc": f"Remove {name} {_placement(src)} of {img}",
                })
            elif tgt is None or tgt == src:
                same.append({
                    "type": f"{kind}_reference:{kind}_same",
                    "desc": f"{name[0].upper() + name[1:]} from {img}, {_placement(src)}, unchanged",
                })
            else:
                changes.append({
                    "type": f"{kind}_reference:{kind}_move",
                    "desc": (f"Move {name} from {img} from the {position_words(src)} "
                             f"to the {position_words(tgt)}{_colors(elem)}"),
                })
        else:
            where = _placement(tgt) if tgt is not None else ""
            if kind == "text":
                text = str(elem.get("text") or "").strip()
                desc = _clean(elem.get("desc")).rstrip(".")
                line = f'Add the text "{text}"' + (f" {where}" if where else "")
                if desc:
                    line += f"; {desc}"
                changes.append({"type": "text_add", "desc": line + _colors(elem)})
            else:
                line = f"Add {name}" + (f" {where}" if where else "")
                changes.append({"type": "object_add", "desc": line + _colors(elem)})

    style = _style(data.get("style_description") or {})
    look = "; ".join(style[k] for k in ("aesthetics", "lighting", "photo", "medium", "art_style") if k in style)
    palette = ", ".join(style.get("color_palette") or [])
    if edit_layout:
        if look:
            style_same.append({"type": "style_reference", "desc": f"The style of image 1: {look}"})
        if palette:
            style_same.append({"type": "color_palette", "desc": f"The colours of image 1, {palette}"})
    else:
        if look:
            style_changes.append({"type": "style_transfer", "desc": f"From the style of image 1 to {look}"})
        if palette:
            style_changes.append({"type": "color_palette",
                                  "desc": f"From the colours of image 1 to a palette of {palette}"})

    hli = _clean(data.get("high_level_description")).rstrip(".")
    if not hli:
        hli = changes[0]["desc"] if changes else "The same image as image 1"
    return {"instruction_caption": {
        "high_level_instruction": hli,
        "content_change_instructions": changes,
        "content_that_stay_the_same": same,
        "style_change_instructions": style_changes,
        "style_that_stay_the_same": style_same,
    }}


def _clean_instruction(data: dict) -> dict:
    """A user-written instruction caption, in the verifier's key order."""
    ic = data.get("instruction_caption") or {}
    out = {}
    for key in _INSTRUCTION_KEYS:
        if key == "high_level_instruction":
            out[key] = str(ic.get(key) or "")
        else:
            out[key] = [
                {"type": str(e.get("type", "")), "desc": str(e.get("desc", ""))}
                for e in ic.get(key) or [] if isinstance(e, dict)
            ]
    return {"instruction_caption": out}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_json(text: str):
    body = "\n".join(l for l in (text or "").splitlines() if not l.strip().startswith("//")).strip()
    if not body.startswith("{"):
        return None
    try:
        data = json.loads(body)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def to_ideogram46_prompt(prompt: str, n_refs: int = 0) -> str:
    """The prompt as Ideogram 4.6 should receive it.

    With reference images (*n_refs* > 0) a layout becomes an instruction
    caption; without, a compositional caption. Plain text passes through.
    """
    prompt = prompt or ""
    data = _parse_json(prompt)
    if data is not None and isinstance(data.get("instruction_caption"), dict):
        return _dumps(_clean_instruction(data))   # drops a magic-prompt "target_canvas"
    if data is None:
        data = parse_ideogram_json(prompt)
    if data is None or not isinstance(data.get("compositional_deconstruction"), dict):
        _caption, regions = split_flux3_layout(prompt)
        data = flux3_to_ideogram(prompt) if regions else None
    if data is None:
        return prompt
    return _dumps(to_instruction(data, n_refs) if n_refs else to_compositional(data))
