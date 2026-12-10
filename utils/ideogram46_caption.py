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

* Tracked edits: when the Box Editor recorded a baseline (the layout as it was
  extracted from the image; key ``original``, elements matched by ``uid``), only
  the differences become instructions: moved -> ``*_move``, new text or
  description -> ``*_modify``, deleted or Remove -> ``*_remove``, new box ->
  ``*_add``. Untouched elements are listed under ``content_that_stay_the_same``,
  as docs/prompting.md asks.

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


def _add_entry(elem: dict) -> dict:
    """The ``*_add`` instruction for a box that is not in any reference."""
    tgt = _box(elem.get("bbox"))
    where = _placement(tgt) if tgt is not None else ""
    if elem.get("type") == "text":
        text = str(elem.get("text") or "").strip()
        desc = _clean(elem.get("desc")).rstrip(".")
        line = f'Add the text "{text}"' + (f" {where}" if where else "")
        if desc:
            line += f"; {desc}"
        return {"type": "text_add", "desc": line + _colors(elem)}
    kind = _kind(elem)
    line = f"Add {_subject(elem)}" + (f" {where}" if where else "")
    return {"type": f"{kind}_add", "desc": line + _colors(elem)}


# ---------------------------------------------------------------------------
# Tracked edits: diff against the Box Editor's baseline
# ---------------------------------------------------------------------------

_PERSON_RE = re.compile(r"\b(person|man|woman|boy|girl|child|baby|human|people|lady|guy)\b", re.I)
_MOVE_TOLERANCE = 15     # of 1000: smaller shifts are hand jitter, not a move
_RESIZE_FACTOR = 1.25    # area ratio that counts as "make it larger / smaller"
_MAX_KEPT = 12           # unchanged elements listed (the prompt has a 2048 token limit)


def _kind(elem: dict) -> str:
    if elem.get("type") == "text":
        return "text"
    # Only the head of the description: "a bench next to a man" is not a person.
    head = " ".join(_clean(elem.get("desc")).split()[:6])
    return "character" if _PERSON_RE.search(head) else "object"


def _brief(text, words: int = 25) -> str:
    """First sentence of *text*, at most *words* words, without the final period."""
    first = re.split(r"(?<=[.!?])\s", _clean(text), maxsplit=1)[0]
    return " ".join(first.split()[:words]).rstrip(".,;:")


def _lower_first(text: str) -> str:
    parts = text.split()
    if parts and parts[0][0].isupper() and (len(parts[0]) == 1 or parts[0][1:].islower()):
        return text[0].lower() + text[1:]
    return text


def _upper_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def _name(elem: dict) -> str:
    """Short way to point at an element that is already in the image."""
    if elem.get("type") == "text":
        text = str(elem.get("text") or "").strip()
        if text:
            return f'the text "{text}"'
        return _lower_first(_brief(elem.get("desc"))) or "the lettering"
    return _lower_first(_brief(elem.get("desc"))) or "the element"


def _at(box) -> str:
    if box is None:
        return ""
    pos = position_words(box)
    return " in the center" if pos == "center" else f" at the {pos}"


def _area(box) -> float:
    return max(1, box[2] - box[0]) * max(1, box[3] - box[1])


def _move_phrase(src, tgt) -> str:
    a, b = position_words(src), position_words(tgt)
    if a != b:
        return f"from the {a} to the {b}"
    dy = (tgt[0] + tgt[2] - src[0] - src[2]) / 2
    dx = (tgt[1] + tgt[3] - src[1] - src[3]) / 2
    ways = []
    if abs(dx) > _MOVE_TOLERANCE:
        ways.append("to the right" if dx > 0 else "to the left")
    if abs(dy) > _MOVE_TOLERANCE:
        ways.append("down" if dy > 0 else "up")
    far = max(abs(dx), abs(dy)) > 120
    return f"{'' if far else 'slightly '}{' and '.join(ways)}, staying in the {a} area"


def _element_changes(old: dict, new: dict):
    """(content instructions, style instructions) turning *old* into *new*."""
    changes, style = [], []
    kind = _kind(old)
    modify = f"{kind}_reference:{kind}_modify"
    src, tgt = _box(old.get("bbox")), _box(new.get("bbox"))
    here = f"{_at(src)} of image 1"
    name = _name(old)

    old_text, new_text = str(old.get("text") or "").strip(), str(new.get("text") or "").strip()
    old_desc, new_desc = _clean(old.get("desc")), _clean(new.get("desc"))
    if new.get("type") == "text" and old_text != new_text and new_text:
        was = f'from "{old_text}" to' if old_text else "to read"
        changes.append({
            "type": "text_reference:text_modify",
            "desc": f'Change the text{here} {was} "{new_text}", keeping the same font, colour and size',
        })
    if new_desc and new_desc != old_desc:
        changes.append({"type": modify, "desc": f"Change {name}{here} into {_lower_first(new_desc)}"})
    elif old.get("type") != new.get("type"):
        changes.append({"type": modify, "desc": f"Change {name}{here} into {_name(new)}"})

    old_pal, new_pal = _palette(old.get("color_palette"), 5), _palette(new.get("color_palette"), 5)
    if new_pal and new_pal != old_pal:
        was = f"from {', '.join(old_pal)} " if old_pal else ""
        line = f"Recolor {name}{here} {was}to {', '.join(new_pal)}"
        changes.append({"type": modify, "desc": line})
        style.append({"type": "color_palette", "desc": line})

    if src is not None and tgt is not None:
        ratio = _area(tgt) / _area(src)
        if ratio >= _RESIZE_FACTOR or ratio <= 1 / _RESIZE_FACTOR:
            much = "much" if ratio >= 2 or ratio <= 0.5 else "somewhat"
            size = "larger" if ratio > 1 else "smaller"
            changes.append({"type": modify, "desc": f"Make {name}{here} {much} {size}"})
        shift = max(abs((tgt[0] + tgt[2]) - (src[0] + src[2])), abs((tgt[1] + tgt[3]) - (src[1] + src[3]))) / 2
        if shift > _MOVE_TOLERANCE:
            changes.append({
                "type": f"{kind}_reference:{kind}_move",
                "desc": f"Move {name} from image 1 {_move_phrase(src, tgt)}",
            })
    return changes, style


def _look(style: dict) -> str:
    return "; ".join(style[k] for k in ("aesthetics", "lighting", "photo", "medium", "art_style") if k in style)


def tracked_instruction(data: dict, n_refs: int = 1) -> dict:
    """Instruction caption holding only what changed since the baseline.

    The baseline (``data["original"]``) describes image 1.
    """
    base = data.get("original") or {}
    base_comp = base.get("compositional_deconstruction") or {}
    comp = data.get("compositional_deconstruction") or {}
    before = {e["uid"]: e for e in base_comp.get("elements") or [] if isinstance(e, dict) and e.get("uid")}
    now = [e for e in comp.get("elements") or [] if isinstance(e, dict)]
    now_by_uid = {e["uid"]: e for e in now if e.get("uid") in before}

    changes, kept, style_changes, style_same = [], [], [], []

    # Removals and edits of what was there, then additions.
    for uid, old in before.items():
        new = now_by_uid.get(uid)
        src = _box(old.get("bbox"))
        if new is None or new.get("remove"):
            # The model only knows *_remove with a single reference.
            kind = f"{_kind(old)}_remove" if n_refs <= 1 else "general_edits"
            changes.append({"type": kind, "desc": f"Remove {_name(old)}{_at(src)} of image 1"})
            continue
        content, style = _element_changes(old, new)
        if content:
            changes.extend(content)
            style_changes.extend(style)
        else:
            kept.append(old)
    for elem in now:
        if elem.get("uid") not in before and not elem.get("remove"):
            changes.append(_add_entry(elem))

    # Background
    same = []
    old_bg, new_bg = _clean(base_comp.get("background")), _clean(comp.get("background"))
    if new_bg and new_bg != old_bg:
        was = f", {_lower_first(_brief(old_bg))}," if old_bg else ""
        changes.insert(0, {
            "type": "background_variation",
            "desc": f"Replace the background of image 1{was} with {_lower_first(new_bg)}",
        })
    elif old_bg:
        same.append({"type": "background_reference",
                     "desc": f"The background of image 1: {_lower_first(_brief(old_bg))}"})

    # The largest untouched elements, in their original order.
    largest = sorted(kept, key=lambda e: -_area(_box(e.get("bbox")) or [0, 0, 1, 1]))[:_MAX_KEPT]
    for old in kept:
        if old not in largest:
            continue
        kind = _kind(old)
        same.append({
            "type": f"{kind}_reference:{kind}_same",
            "desc": f"{_upper_first(_name(old))} from image 1,{_at(_box(old.get('bbox')))}",
        })

    # Image-wide style
    old_style, new_style = _style(base.get("style_description") or {}), _style(data.get("style_description") or {})
    old_look, new_look = _look(old_style), _look(new_style)
    if new_look and new_look != old_look:
        was = f"From {old_look}" if old_look else "From the style of image 1"
        style_changes.append({"type": "style_transfer", "desc": f"{was} to {new_look}"})
    elif old_look:
        style_same.append({"type": "style_reference", "desc": f"The look of image 1: {old_look}"})
    old_pal = ", ".join(old_style.get("color_palette") or [])
    new_pal = ", ".join(new_style.get("color_palette") or [])
    if new_pal and new_pal != old_pal:
        was = f"From a palette of {old_pal}" if old_pal else "From the colours of image 1"
        style_changes.append({"type": "color_palette", "desc": f"{was} to a palette of {new_pal}"})
    elif old_pal:
        style_same.append({"type": "color_palette", "desc": f"The colours of image 1, {old_pal}"})

    # A rewritten scene description is the user's own instruction.
    old_hld = _clean(base.get("high_level_description"))
    new_hld = _clean(data.get("high_level_description")).rstrip(".")
    if new_hld and new_hld != old_hld.rstrip("."):
        instruction = new_hld
        if not changes and not style_changes:
            changes.append({"type": "general_edits", "desc": new_hld})
    elif changes:
        first = "; ".join(_lower_first(c["desc"]) for c in changes[:3])
        more = "; and the other listed changes" if len(changes) > 3 else ""
        instruction = f"The same image as image 1, except: {first}{more}"
    elif style_changes:
        instruction = "The same image as image 1 in a different style"
    else:
        instruction = "The same image as image 1"

    return {"instruction_caption": {
        "high_level_instruction": instruction,
        "content_change_instructions": changes,
        "content_that_stay_the_same": same,
        "style_change_instructions": style_changes,
        "style_that_stay_the_same": style_same,
    }}


def change_list(data: dict) -> list:
    """The changes a tracked layout would send, one line each (for the Box Editor panel)."""
    if not isinstance(data.get("original"), dict):
        return []
    caption = tracked_instruction(data)["instruction_caption"]
    lines = [c["desc"] for c in caption["content_change_instructions"]]
    # Palette entries of single elements are already among the content changes.
    lines += [c["desc"] for c in caption["style_change_instructions"] if c["desc"] not in lines]
    return lines


def strip_tracking(prompt: str) -> str:
    """Drop the baseline and uids, for models that receive the layout JSON as is."""
    data = _parse_json(prompt)
    if data is None or "original" not in data:
        return prompt
    data.pop("original")
    comp = data.get("compositional_deconstruction") or {}
    elements = []
    for elem in comp.get("elements") or []:
        if isinstance(elem, dict):
            if elem.get("remove"):
                continue
            elem.pop("uid", None)
        elements.append(elem)
    comp["elements"] = elements
    return json.dumps(data, ensure_ascii=False)


def to_instruction(data: dict, n_refs: int) -> dict:
    """Box Editor / Ideogram dict -> an Ideogram 4.6 instruction caption.

    *n_refs* reference images are passed with the prompt; Box Editor elements
    with a source box come from ref_image_N (0-based ``from_ref``), which the
    caption calls "image N+1".
    """
    if isinstance(data.get("original"), dict):
        return tracked_instruction(data, n_refs)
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
            changes.append(_add_entry(elem))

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
