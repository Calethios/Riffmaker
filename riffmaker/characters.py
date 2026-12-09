"""Character sheets: before the storyboard, each character gets a set of pictures (18 poses and angles) with
one fixed outfit. The band ticks the pictures that look right; the storyboard then uses those approved
pictures (and the outfit text) for every shot with that character. With 8+ approved pictures a character
LoRA can be trained (riffmaker/lora.py), which makes the face and outfit stick much better.

Saved in <project>/characters.json  {"1": {"name", "looks", "outfit", "performs", "sheet": [...],
"approved": [...], "lora": {...}}, ...} and pictures in <project>/characters/<slot>/.
Picture names: sheet_<seed>_<pose number>_<full|medium|face|wide>.png
"""
import json
import random
from pathlib import Path

from PIL import Image

from . import forge, stopper

ROOT = Path(__file__).resolve().parent.parent
LORA_DIR = ROOT / "loras"

STUDIO = "plain dark grey studio background, even soft light, character design reference"
MISTY = "simple dark misty background, moody rim light"
# (pose words, size, use the face picture?, kind, background)
POSES = [
    ("full body shot, standing, facing the camera, arms at the sides", (832, 1216), False, "full", STUDIO),
    ("full body shot, three-quarter view, walking", (832, 1216), False, "full", STUDIO),
    ("full body shot, seen from behind, looking back over the shoulder", (832, 1216), False, "full", MISTY),
    ("full body shot, dramatic powerful pose", (832, 1216), False, "full", MISTY),
    ("full body shot, side view, standing", (832, 1216), False, "full", STUDIO),
    ("full body shot, kneeling on one knee", (832, 1216), False, "full", MISTY),
    ("medium shot, upper body, looking at the camera", (896, 1152), True, "medium", STUDIO),
    ("medium shot, upper body, side profile", (896, 1152), True, "medium", MISTY),
    ("medium shot, upper body, three-quarter view, dramatic side light", (896, 1152), True, "medium", MISTY),
    ("medium shot, arms raised, shouting", (896, 1152), True, "medium", STUDIO),
    ("medium shot, sitting, resting", (896, 1152), True, "medium", MISTY),
    ("close-up portrait of the face, looking at the camera", (1024, 1024), True, "face", STUDIO),
    ("close-up portrait, three-quarter view facing left", (1024, 1024), True, "face", STUDIO),
    ("close-up portrait, side profile facing right", (1024, 1024), True, "face", MISTY),
    ("close-up portrait, low angle, looking up", (1024, 1024), True, "face", MISTY),
    ("close-up portrait, angry expression", (1024, 1024), True, "face", STUDIO),
    ("close-up portrait, high angle, looking down, calm", (1024, 1024), True, "face", MISTY),
    ("wide shot, the whole figure standing in a dark desolate landscape", (1216, 832), False, "wide",
     "dark desolate landscape, dramatic sky"),
]
SHEET_BG = STUDIO


def _file(project):
    return Path(project) / "characters.json"


def load(project):
    p = _file(project)
    return json.loads(p.read_text()) if p.exists() else {}


def save(project, data):
    _file(project).write_text(json.dumps(data, indent=1))


def get(project, slot):
    return load(project).get(str(slot), {})


def update(project, slot, **fields):
    data = load(project)
    c = data.setdefault(str(slot), {"sheet": [], "approved": []})
    c.update(fields)
    save(project, data)
    return c


def label(c):
    """Short words the picture AI understands instead of the name."""
    looks = (c.get("looks") or "").strip()
    return looks or "a figure"


IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
OWN_WORDS = {"face": "close-up portrait of the face", "medium": "medium shot, upper body", "full": "full body shot"}
_kind_cache = {}


def is_own(picture):
    """A picture the band added themselves (kept in <project>/refs/character_N/), not one from the sheet."""
    p = Path(picture)
    return p.parent.parent.name == "refs" and p.parent.name.startswith("character_")


def own_pictures(project, slot):
    """The band's own pictures of this character: the ones in the picture strip (or, for projects from before
    this was remembered, every picture in the character's refs folder)."""
    c = get(project, slot)
    if "own" in c:
        return [p for p in c["own"] if Path(p).exists()]
    d = Path(project) / "refs" / f"character_{slot}"
    return sorted(str(p) for p in d.iterdir() if p.suffix.lower() in IMG_EXT) if d.is_dir() else []


def own_kind(picture):
    """face / medium / full for one of the band's own pictures, from how big the face is."""
    try:
        key = (str(Path(picture).resolve()), Path(picture).stat().st_mtime)
    except OSError:
        return "full"
    if key not in _kind_cache:
        share = _face_share(picture)
        _kind_cache[key] = "face" if share >= 0.3 else "medium" if share >= 0.17 else "full"
    return _kind_cache[key]


def pose_of(picture):
    """(pose number or None, kind) from a sheet picture's file name (old 6-picture sheets too)."""
    if is_own(picture):
        return None, own_kind(picture)
    parts = Path(picture).stem.replace("approved_", "").split("_")
    if parts[-1] in ("full", "medium", "face", "wide"):
        return int(parts[-2]), parts[-1]
    try:
        n = int(parts[-1])
    except ValueError:
        return None, "full"
    return None, ("full" if n in (0, 1, 5) else "face")  # the old 6-pose sheet


def pose_words(picture):
    n, kind = pose_of(picture)
    if is_own(picture):
        return OWN_WORDS.get(kind, "")
    return POSES[n][0] if n is not None and n < len(POSES) else ""


def sheet_prompt(c, pose, art_style_words, background=SHEET_BG):
    parts = [pose, label(c)]
    if (c.get("outfit") or "").strip():
        parts.append(f"({c['outfit'].strip()}:1.2)")
    if "powerful pose" in pose and (c.get("performs") or "").strip():
        parts[0] = f"full body shot, ({c['performs'].strip()}:1.3)"
    parts += [background, art_style_words or "highly detailed", "highly detailed, sharp focus"]
    return ", ".join(p for p in parts if p)


def _face_share(picture):
    """How much of the picture's height the biggest face takes (0 = no face found). A face close-up is ~0.4+,
    a full-body picture ~0.1."""
    from . import facefix
    try:
        im = Image.open(picture).convert("RGB")
        im.thumbnail((1024, 1024))
        boxes = facefix.detect(im, min_size=12) if facefix.available() else []
        if boxes:
            return (boxes[0][3] - boxes[0][1]) / im.height
        return 0.5 if im.height < 1.3 * im.width else 0.0  # no face found: guess from the shape
    except Exception:
        return 0.5


def pick_face_and_body(pictures):
    """The band's pictures of a character: the one that shows the face best (for close poses) and the one that
    shows the most of the body and outfit (for all other poses), whatever order they were added in."""
    pics = [p for p in pictures or [] if p and Path(p).exists()]
    if len(pics) < 2:
        return (pics[0], pics[0]) if pics else (None, None)
    shares = {p: _face_share(p) for p in pics}
    # among pictures that are about as good, the one added first (the band's own order: usually the front view)
    top = max(shares.values())
    face = next(p for p in pics if shares[p] >= top - 0.15)
    low = min(shares.values())
    body = next(p for p in pics if shares[p] <= low + 0.03)  # smallest face = most of the body (outfit) in view
    return face, body


def make_sheet(project, slot, c, art_style_words=None, progress=None, art_style=None):
    """Draws one picture per pose. c = {"name","looks","outfit","performs","images":[the user's pictures]}.
    Keeps earlier approved pictures (they stay first in the sheet); replaces the unapproved ones."""
    from .storyboard import GPU_LOCK, _ensure_forge, is_mono, colour_words
    from . import pictureai
    project = Path(project)
    d = project / "characters" / str(slot)
    d.mkdir(parents=True, exist_ok=True)
    seed = random.randint(1, 2**31 - 1)
    user_pics = c.get("images") or []
    face_pic, body_pic = pick_face_and_body(user_pics)
    old = get(project, slot)
    keep = [p for p in old.get("approved", []) if Path(p).exists()]
    out = []
    with GPU_LOCK:
        model = _ensure_forge(progress, project, art_style)
        model_key = pictureai.for_project(project, art_style)
        # a 'keep in colour' character is drawn in colour, also in a black & white art style
        mono = is_mono(art_style) and not old.get("keep_colour")
        if not mono and is_mono(art_style):
            art_style_words = colour_words(art_style_words)
        for n, (pose, size, face, kind, bg) in enumerate(POSES):
            stopper.check()
            if progress:
                progress(n / len(POSES), desc=f"{c.get('name') or 'Character'}: picture {n + 1}/{len(POSES)}")
            refs = []
            if user_pics:
                # the user's face picture on close poses; their full-body picture (outfit, colours) on the others
                refs.append((face_pic, "face", 0.6) if face else (body_pic, "look", 0.45, 0.2))
            elif keep:  # no own pictures: the approved pictures keep a new sheet on the same person
                ref = best_face(keep) if face else best_full_body(keep)
                refs.append((ref, "face", 0.55) if face else (ref, "look", 0.4, 0.2))
            img, _ = forge.txt2img(sheet_prompt(c, pose, art_style_words, bg), *size, seed=seed, refs=refs,
                                   model_title=model, mono=mono)
            p = d / f"sheet_{seed}_{n}_{kind}.png"
            img.save(p)
            out.append(str(p))
    for f in old.get("sheet", []):  # old unapproved pictures are no longer needed
        if f not in keep:
            Path(f).unlink(missing_ok=True)
    update(project, slot, name=c.get("name", ""), looks=c.get("looks", ""), outfit=c.get("outfit", ""),
           performs=c.get("performs", ""), sheet=keep + out, approved=keep,
           sheet_model=model_key, sheet_style=art_style)
    return keep + out


def set_approved(project, slot, pictures):
    """The ticked pictures of the sheet. A new choice makes an earlier LoRA outdated."""
    c = get(project, slot)
    pics = [p for p in pictures if Path(p).exists()]
    lora = c.get("lora")
    if lora and sorted(lora.get("trained_on", [])) != sorted(pics):
        lora = dict(lora, outdated=True)
    elif lora:
        lora = dict(lora, outdated=False)
    return update(project, slot, approved=pics, lora=lora)


def best_full_body(approved):
    """The approved picture that shows the whole outfit."""
    for want in ("full", "wide", "medium"):
        for p in approved:
            if pose_of(p)[1] == want:
                return p
    return approved[0] if approved else None


def best_face(approved):
    for want in ("face", "medium"):
        for p in approved:
            if pose_of(p)[1] == want:
                return p
    return approved[0] if approved else None


def lora_ready(lora):
    return bool(lora) and (LORA_DIR / f"{lora['name']}.safetensors").exists()


# ---------------- "looks like the character" check ----------------
LIKE_SCHEMA = {"type": "object",
               "properties": {"character_visible": {"type": "boolean"}, "score": {"type": "integer"},
                              "differences": {"type": "string"}},
               "required": ["character_visible", "score", "differences"]}


def card_text(c):
    """The character's fixed description (Looks + Outfit), word for word as the band wrote it."""
    looks = (c.get("looks") or c.get("notes") or "").strip()
    outfit = (c.get("outfit") or "").strip()
    return ", ".join(x for x in [looks, f"wearing {outfit}" if outfit else ""] if x)


def ref_picture(c):
    """One picture that shows what the character must look like: the best approved face and full-body
    pictures side by side (made once), else the band's own first picture. None if there is nothing."""
    import hashlib
    from PIL import Image
    appr = [p for p in c.get("approved") or [] if Path(p).exists()]
    if not appr:
        own = [p for p in c.get("images") or [] if Path(p).exists()]
        return own[0] if own else None
    pics = [p for p in dict.fromkeys([best_face(appr), best_full_body(appr)]) if p]
    h = hashlib.md5("|".join(pics).encode()).hexdigest()[:8]
    out = Path(pics[0]).parent / f"likeness_ref_{h}.jpg"
    if not out.exists():
        ims = [Image.open(p).convert("RGB") for p in pics]
        H = 768
        ims = [im.resize((int(im.width * H / im.height), H)) for im in ims]
        card = Image.new("RGB", (sum(im.width for im in ims), H), (40, 40, 40))
        x = 0
        for im in ims:
            card.paste(im, (x, 0))
            x += im.width
        for old in out.parent.glob("likeness_ref_*.jpg"):
            try:
                old.unlink(missing_ok=True)
            except OSError:
                pass  # in use: it is only a leftover
        card.save(out, quality=90)
    return str(out)


def likeness(c, picture):
    """How much the main figure in `picture` looks like character c (the story AI compares it with the
    character's reference picture and fixed description). Returns (score 0-10, differences) or
    (None, '') when there is no reference. The story AI must be running (llm.start())."""
    from . import llm
    ref = ref_picture(c)
    if not ref:
        return None, ""
    name = c.get("name") or "the character"
    card = card_text(c)
    user = (f"Picture 1 is the reference of the character \"{name}\""
            + (f" ({card})" if card else "") + ". Picture 2 is a new picture from a music video.\n"
            "Find this character in picture 2 and compare them with the reference: face, hair, beard, age, "
            "body, clothes, armor, colors of the clothes and the objects they carry. IGNORE the pose, camera "
            "angle, lighting, background, art style, and colour versus black & white.\n"
            "- character_visible: is this character in picture 2 at all?\n"
            "- score 0-10: 10 = clearly the same person in the same outfit, 7 = same person with small "
            "differences, 4 = could be someone else, 0 = clearly someone else.\n"
            "- differences: what is different, at most 12 words, or empty.")
    out = llm.chat("You compare characters in pictures very carefully, like a film continuity supervisor.",
                   user, images=[ref, picture], schema=LIKE_SCHEMA, temperature=0.1)
    score = max(0, min(10, int(out.get("score", 5))))
    diff = " ".join(str(out.get("differences", "")).split())[:120]
    if not out.get("character_visible"):
        score, diff = min(score, 3), "can't find them in the picture"
    return score, diff
