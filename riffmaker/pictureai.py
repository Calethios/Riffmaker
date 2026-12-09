"""The picture AIs (Stable Diffusion XL models) Riffmaker can draw with, what each is good at, the settings
each one needs, and which one a project uses.

One model per project (not per shot: faces and outfits would change with the model). "Automatic" picks
the best model for the art style. The choice is saved in <project>/picture_ai.json.
Extra models live in <Riffmaker>\\models\\checkpoints (Riffmaker's Forge reads that folder via --ckpt-dir).
"""
import json
from pathlib import Path

from . import settings

ROOT = Path(__file__).resolve().parent.parent
OWN_DIR = ROOT / "models" / "checkpoints"
FORGE_DIR = settings.path("forge_dir") / "webui" / "models" / "Stable-diffusion"

DEFAULT = "dreamshaper"
AUTO = "Automatic (best for the art style)"

MODELS = {
    "dreamshaper": dict(
        label="DreamShaper XL Turbo",
        file="DreamShaperXL_Turbo_v2_1.safetensors", folder=FORGE_DIR,
        about="All-rounder, fast. Best at painted fantasy: oil painting, album covers, graphic novel, "
              "engraving, manuscripts.",
        steps=8, cfg=2.0, sampler="DPM++ SDE", scheduler="Karras", hr_steps=5, enhance_steps=8,
        inpaint_steps=10, prefix="", suffix="", negative="", factor=1.0),
    "realvis": dict(
        label="RealVisXL V5 Lightning",
        file="RealVisXL_V5.0_Lightning_fp16.safetensors", folder=OWN_DIR,
        about="Realistic photos and film stills: real skin, grime, rust, smoke, B&W horror film. Fast.",
        steps=6, cfg=1.5, sampler="DPM++ SDE", scheduler="Karras", hr_steps=4, enhance_steps=6,
        inpaint_steps=8, prefix="", suffix="",
        negative="(octane render, render, drawing, anime, cartoon, illustration:1.2), ", factor=0.85),
    "animagine": dict(
        label="Animagine XL 4.0",
        file="animagine-xl-4.0-opt.safetensors", folder=OWN_DIR,
        about="Anime and manga look: clean line art, cel shading, anime film stills. About 3x slower.",
        steps=25, cfg=5.0, sampler="Euler a", scheduler="Automatic", hr_steps=12, enhance_steps=15,
        inpaint_steps=20, prefix="", suffix=", masterpiece, high score, great score, absurdres",
        negative="lowres, bad hands, missing finger, extra digits, fewer digits, worst quality, low quality, "
                 "low score, bad score, average score, username, ", factor=3.2),
}

# the best model for each art style (styles not listed: DreamShaper)
STYLE_MODEL = {
    "Cinematic photo": "realvis",
    "Black & white horror film": "realvis",
    "Dark anime": "animagine",
}


MIN_BYTES = 6_000_000_000  # a full SDXL model; anything smaller is a download still running (or broken)


def installed(key):
    m = MODELS.get(key)
    if not m:
        return False
    f = m["folder"] / m["file"]
    return f.exists() and f.stat().st_size >= MIN_BYTES


def available():
    return [k for k in MODELS if installed(k)]


def path(key):
    m = MODELS[key]
    return m["folder"] / m["file"]


def by_file(model_title):
    """Settings for a Forge checkpoint title/file name (unknown files: guessed from the name)."""
    t = (model_title or "").lower()
    for k, m in MODELS.items():
        if m["file"].lower().rsplit(".", 1)[0] in t:
            return k, m
    turbo = "turbo" in t or "lightning" in t
    return None, dict(MODELS[DEFAULT], steps=8 if turbo else 28, cfg=2.0 if turbo else 6.0,
                      sampler="DPM++ SDE" if turbo else "DPM++ 2M", hr_steps=5 if turbo else 12,
                      enhance_steps=8 if turbo else 20, inpaint_steps=10 if turbo else 28)


# ---------------- choices shown in the UI ----------------
def label(key):
    return MODELS[key]["label"]


def choices():
    """Dropdown choices: Automatic + the installed models."""
    return [AUTO] + [MODELS[k]["label"] for k in available()]


def key_of(choice):
    for k, m in MODELS.items():
        if choice == m["label"]:
            return k
    return None  # Automatic


def for_style(art_style):
    k = STYLE_MODEL.get(art_style or "", DEFAULT)
    return k if installed(k) else DEFAULT


def resolve(choice, art_style):
    """Which model a choice means for this art style."""
    k = key_of(choice)
    if k and installed(k):
        return k
    return for_style(art_style)


def explain(choice, art_style):
    """Markdown line under the dropdown."""
    k = resolve(choice, art_style)
    auto = "Automatic → " if not key_of(choice) else ""
    lines = [f"🎨 {auto}**{label(k)}**: {MODELS[k]['about']}"]
    others = [f"**{label(o)}**: {MODELS[o]['about']}" for o in available() if o != k]
    if others:
        lines.append("<small>Others: " + " · ".join(others) + "</small>")
    return "\n\n".join(lines)


# ---------------- per project ----------------
def _file(project):
    return Path(project) / "picture_ai.json"


def _read(project):
    p = _file(project) if project else None
    if p and p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {}


def get_choice(project):
    c = _read(project).get("choice") or AUTO
    return c if c == AUTO or key_of(c) else AUTO


def remember(project, choice=None, art_style=None):
    """Save the project's picture AI choice and/or art style (the art style chosen in step 2 decides the
    model for character sheets and LoRAs, even before a storyboard exists)."""
    if not project or not Path(project).exists():
        return
    d = _read(project)
    if choice:
        d["choice"] = choice
    if art_style:
        d["art_style"] = art_style
    _file(project).write_text(json.dumps(d))


def youtube_safe(project):
    """The project's "YouTube-safe pictures" choice (step 2). Off unless the band ticked it."""
    return bool(_read(project).get("youtube_safe", False)) if project else False


def flowing(project):
    """The project's "Flowing scenes" choice (step 2): shots inside a scene flow into each other, no cuts."""
    return bool(_read(project).get("flowing", False)) if project else False


def set_flowing(project, on):
    if not project or not Path(project).exists():
        return
    d = _read(project)
    d["flowing"] = bool(on)
    _file(project).write_text(json.dumps(d))


def set_youtube_safe(project, on):
    if not project or not Path(project).exists():
        return
    d = _read(project)
    d["youtube_safe"] = bool(on)
    _file(project).write_text(json.dumps(d))


def for_project(project, art_style=None):
    """The model this project draws with; also sets the speed factor for time estimates."""
    from . import jobstatus
    k = resolve(get_choice(project), art_style or (project_art_style(project) if project else None))
    jobstatus.set_picture_factor(MODELS[k]["factor"])
    return k


def project_art_style(project):
    """The project's art style: the last one chosen, else from the storyboard or the story interview."""
    if _read(project).get("art_style"):
        return _read(project)["art_style"]
    for name in ("storyboard.json", "story_plan.json"):
        p = Path(project) / name
        if p.exists():
            try:
                s = json.loads(p.read_text()).get("art_style")
                if s:
                    return s
            except Exception:
                pass
    return None
