"""Recast for Ideogram 4.6: same composition, new cast and location.

A source image (one film still, or a contact sheet of several) is split into its
stills, each still is edited on its own with the character / location references,
and the results are pasted back in place. One still at a time matters: on a whole
sheet the faces are tiny and the eyes drift to the camera of the portrait
references.

Stills are found automatically (black gaps, thin one-colour divider lines, then
evenly spaced seams between stills that touch). A Box Editor layout as the prompt overrides that: one box per
still, the box description being its note.

Per-still notes are written in the prompt, numbered in reading order:
    1: the woman looks left at the man  2: the man looks off-camera right  3: keep
Text before the first number applies to every still.

A shot can also be a META strip: its video, a TEXT child with the note and an
IMAGE child with that shot's own background (a reverse angle, say). Describe
that background in the text as "background: ...;".

No bpy imports: this module is plain PIL / numpy.
"""

import json
import re

_LOCATION_WORDS = ("location", "room", "background", "set", "place", "setting")
_KEEP_WORDS = ("keep", "skip", "unchanged")

_BLACK = 12          # a pixel brighter than this (0-255) is picture, not gutter
_SEAM_SCORE = 0.75   # share of a seam's length that must show a hard edge
_MAX_SPLIT = 6       # most stills side by side that touch each other


# ---------------------------------------------------------------------- splitting

def _runs(flags):
    """(start, end) of every run of True in a 1-D bool array."""
    runs, start = [], None
    for i, on in enumerate(flags):
        if on and start is None:
            start = i
        elif not on and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(flags)))
    return runs


def _split_seams(gray, min_len):
    """Cut positions along axis 1 for stills that touch with no gutter between them.

    Tries 6 down to 2 equal parts and accepts the first division whose every
    seam is a hard edge over most of its length.
    """
    import numpy as np

    length = gray.shape[1]
    if length < 2 * min_len or gray.shape[0] < 8:
        return []
    inner = gray[2:-2]
    score = (np.abs(inner[:, 3:] - inner[:, :-3]) > 10).mean(0)   # score[i]: step between i and i+3
    slack = max(4, length // 250)
    for n in range(_MAX_SPLIT, 1, -1):
        if length / n < min_len:
            continue
        cuts = []
        for k in range(1, n):
            centre = int(length * k / n)
            lo, hi = max(0, centre - slack), min(len(score), centre + slack)
            if hi <= lo or score[lo:hi].max() < _SEAM_SCORE:
                break
            cuts.append(lo + int(score[lo:hi].argmax()) + 2)
        if len(cuts) == n - 1:
            return cuts
    return []


def _split_dividers(gray, min_len):
    """(start, end) of the parts along axis 0 between thin divider lines.

    A divider is a few lines of one shade (not black: black gaps are handled
    separately) across the whole sheet that stands out against both neighbours.
    """
    import numpy as np

    length = gray.shape[0]
    runs = []
    for top, bottom in _runs(gray.std(1) < 7):
        if runs and top - runs[-1][1] <= 2:
            runs[-1][1] = bottom
        else:
            runs.append([top, bottom])
    parts, start = [], 0
    for top, bottom in runs:
        if bottom - top > max(12, length // 50) or top - start < min_len or length - bottom < min_len:
            continue
        shade = float(gray[top:bottom].mean())
        sides = (gray[max(0, top - 4)], gray[min(length - 1, bottom + 3)])
        if shade <= _BLACK or any(np.abs(side - shade).mean() < 8 for side in sides):
            continue
        parts.append((start, top))
        start = bottom
    parts.append((start, length))
    # Grid cells are about the same size; a door frame inside one picture is not.
    sizes = [b - a for a, b in parts]
    return parts if max(sizes) <= 1.25 * min(sizes) else [(0, length)]


def find_stills(image):
    """Boxes (x0, y0, x1, y1) of the stills in *image*, in reading order.

    A picture with no gutters or seams comes back as one box.
    """
    import numpy as np

    gray = np.asarray(image.convert("RGB"), dtype=np.float32).mean(2)
    h, w = gray.shape
    lit = gray > _BLACK
    min_h, min_w = max(48, h // 12), max(48, w // 12)   # drops captions and watermarks

    # A grid with drawn divider lines: the lines are the layout.
    rows, cols = _split_dividers(gray, min_h), _split_dividers(gray.T, min_w)
    if len(rows) > 1 or len(cols) > 1:
        return [(x0, y0, x1, y1) for y0, y1 in rows for x0, x1 in cols
                if lit[y0:y1, x0:x1].mean() >= 0.01]

    boxes = []
    for top, bottom in _runs(lit.mean(1) >= 0.01):
        if bottom - top < min_h:
            continue
        rows = [top] + [top + c for c in _split_seams(gray[top:bottom].T, min_h)] + [bottom]
        for y0, y1 in zip(rows, rows[1:]):
            for left, right in _runs(lit[y0:y1].mean(0) >= 0.01):
                if right - left < min_w:
                    continue
                cuts = [left] + [left + c for c in _split_seams(gray[y0:y1, left:right], min_w)] + [right]
                boxes.extend((x0, y0, x1, y1) for x0, x1 in zip(cuts, cuts[1:]))
    return boxes or [(0, 0, w, h)]


def boxes_from_layout(prompt, width, height):
    """[(box, note)] from a Box Editor layout prompt, or None if it is not one."""
    text = (prompt or "").strip()
    if not text.startswith("{"):
        return None
    try:
        data = json.JSONDecoder().raw_decode(text)[0]
        elements = data["compositional_deconstruction"]["elements"]
    except (ValueError, KeyError, TypeError):
        return None
    stills = []
    for elem in elements:
        box = elem.get("bbox") if isinstance(elem, dict) else None
        if not box or len(box) != 4:
            continue
        y0, x0, y1, x1 = (min(1000.0, max(0.0, float(v))) for v in box)
        px = (round(x0 * width / 1000), round(y0 * height / 1000),
              round(x1 * width / 1000), round(y1 * height / 1000))
        if px[2] - px[0] >= 32 and px[3] - px[1] >= 32:
            stills.append((px, str(elem.get("desc", "")).strip()))
    if not stills:
        return None
    # Reading order: group boxes whose centres share a row, then left to right.
    stills.sort(key=lambda s: s[0][1] + s[0][3])
    rows = []
    for s in stills:
        centre = (s[0][1] + s[0][3]) / 2
        if rows and centre < rows[-1][0][0][3]:
            rows[-1].append(s)
        else:
            rows.append([s])
    return [s for row in rows for s in sorted(row, key=lambda s: s[0][0])]


# ---------------------------------------------------------------------- notes + roles

def parse_notes(prompt):
    """'all stills text 1: a 2: b' -> ('all stills text', {1: 'a', 2: 'b'})."""
    parts = re.split(r"(?<![\w.:])(\d{1,2})\s*:(?!\d)", prompt or "")
    common = parts[0].strip(" \t\r\n;,|")
    notes = {}
    for number, note in zip(parts[1::2], parts[2::2]):
        notes[int(number)] = note.strip(" \t\r\n;,|")
    return common, notes


def _take(prompt, key):
    """('text without it', value) of a 'key: ...' part (up to ; or a new line)."""
    found = re.search(rf"\b{key}\s*:\s*([^;\n]*)", prompt or "", flags=re.I)
    if not found:
        return prompt, ""
    rest = prompt[:found.start()] + prompt[found.end():]
    return rest.strip(" \t\r\n;,"), found.group(1).strip(" .,")


def take_background(prompt):
    """('note without it', description) of a 'background: ...' part."""
    return _take(prompt, "background")


def take_light(prompt):
    """('note without it', description) of a 'light: ...' part."""
    return _take(prompt, "light")


def is_keep(note):
    return note.strip(" .!").lower() in _KEEP_WORDS


def parse_role(text):
    """'man: black hair, white fringe' -> ('man', 'black hair, white fringe')."""
    name, _, look = (text or "").partition(":")
    if not _:
        name, _, look = name.partition(",")
    name = re.sub(r"^the\s+", "", name.strip(), flags=re.I).lower()
    return name, look.strip(" .")


def is_location(name):
    return name in _LOCATION_WORDS


def _mention(note, name):
    """Position of *name* as a whole word in *note*, or -1."""
    found = re.search(rf"\b{re.escape(name)}\b", note, flags=re.I)
    return found.start() if found else -1


def present_roles(cast, note):
    """The people a still's note names; everyone when it names nobody."""
    named = [c for c in cast if _mention(note, c[0]) >= 0]
    return named or list(cast)


# ---------------------------------------------------------------------- caption

_BEHIND = re.compile(r"\bfrom behind\b|\bback view\b|\bback to (the )?(camera|viewer)\b|\bhis back\b|\bher back\b", re.I)


def split_note(note, names):
    """({name: its clauses}, other clauses). A clause belongs to the person it names first.

    'the woman looks left at the man; the man is seen from behind' gives each
    person their own sentence.
    """
    own, other = {}, []
    for clause in re.split(r";|\.(?:\s+|$)", note or ""):
        clause = clause.strip(" ,")
        if not clause:
            continue
        named = sorted((_mention(clause, n), n) for n in names if _mention(clause, n) >= 0)
        if named:
            own.setdefault(named[0][1], []).append(clause)
        else:
            other.append(clause)
    return own, other


def build_caption(people, location, note, light=""):
    """Instruction caption for one still.

    *people* is [(name, look, ref)], *location* is (look, ref) or None. With a
    location everyone is relit to match it; *light* describes that light.
    Returns (caption_json, refs); the still itself is image 1 and is not in the
    returned refs.
    """
    refs = [p[2] for p in people]
    if location:
        refs.append(location[1])
    own, other = split_note(note, [p[0] for p in people])

    changes, cast_names = [], []
    for i, (name, look, _ref) in enumerate(people):
        number = i + 2
        said = "; ".join(own.get(name, []))
        cast_names.append(f"the {name} from image {number}")
        hair = f" ({look})" if look else ""
        if _BEHIND.search(said):
            desc = (f"Replace the hair of the {name} who is seen from behind in image 1 with the hair of the "
                    f"{name} from image {number}{hair}, seen from behind. The old hair colour and hairstyle are "
                    f"gone. The face stays hidden; the body, clothes, place, size and blur stay as in image 1.")
        else:
            desc = (f"Head swap: give the {name} in image 1 the face and hair of the {name} from image "
                    f"{number}{hair}. Only the head is swapped. From the neck down the {name} keeps the pose, "
                    f"shirt, collar, neckwear and jacket of image 1; nothing worn in image {number} "
                    f"appears. Head angle, expression and gaze direction are those of image 1.")
        if said:
            desc += f" In this shot {said}."
        changes.append({"type": "character_reference:character_modify", "desc": desc})

    same = [{"type": "layout_reference",
             "desc": "The framing and camera angle of image 1, with exactly the same number of people, each in "
                     "the same place. Nobody is added."},
            {"type": "object_reference:object_same",
             "desc": "Every garment, the hand positions and the foreground objects of image 1."}]
    style_changes = []
    if location:
        number = len(people) + 2
        look = f": {location[0]}" if location[0] else ""
        changes.insert(0, {"type": "background_variation",
                           "desc": f"Replace the entire background of image 1 with the place shown in image "
                                   f"{number}{look}. No wall, window, furniture or decoration from the background "
                                   f"of image 1 remains. Show it from this camera angle, out of focus wherever "
                                   f"image 1 is out of focus."})
        source_light = f": {light}" if light else ""
        changes.append({"type": "general_edits",
                        "desc": f"Relight every person and foreground object so they are really standing in the "
                                f"place from image {number}{source_light}. Faces, hair, hands and clothes are lit by "
                                f"the light sources of image {number}, with their colour, direction and softness: "
                                f"coloured fill light on the shadow side, rim light on hair and shoulders from the "
                                f"lamps behind, shadows and exposure matching the background. None of the light of "
                                f"image 1 remains on them."})
        style_changes.append({"type": "style_transfer",
                              "desc": f"From the lighting of image 1 to the lighting of image {number}{source_light}, "
                                      f"on the people as much as on the background."})
        style_changes.append({"type": "color_palette",
                              "desc": f"From the colour grade of image 1 to the colours of image {number}, including "
                                      f"skin and clothes."})
    else:
        same.append({"type": "background_reference", "desc": "The background of image 1."})
    if other:
        changes.append({"type": "general_edits", "desc": f"In image 1: {'; '.join(other)}."})

    goal = "Recast the film still in image 1"
    if cast_names:
        goal += " with " + " and ".join(cast_names)
    if location:
        goal += f", moved to the place shown in image {len(people) + 2}"
    goal += ", keeping the composition, poses and gaze directions of image 1."

    caption = {"instruction_caption": {
        "high_level_instruction": goal,
        "content_change_instructions": changes,
        "content_that_stay_the_same": same,
        "style_change_instructions": style_changes,
        "style_that_stay_the_same": [
            {"type": "style_reference", "desc": "The cinematic film look and depth of field of image 1."}],
    }}
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":")), refs
