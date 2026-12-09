"""Talks to the Stable Diffusion Forge install (folder from settings.py) over its API.

Riffmaker starts Forge in the background when pictures are needed and stops it
again when Riffmaker closes (only if Riffmaker started it).
"""
import atexit
import base64
import io
import json
import os
import subprocess
import time
from pathlib import Path

import httpx
from PIL import Image

from . import childkill, settings

FORGE_DIR = settings.path("forge_dir")
URL = "http://127.0.0.1:7860"
LOG = Path(__file__).resolve().parent.parent / "logs" / "forge.log"

MODEL_PREFERENCE = ["DreamShaperXL_Turbo_v2_1", "sdXL_v10VAEFix"]
IPA_STYLE = "ip-adapter-plus_sdxl_vit-h"
IPA_FACE = "ip-adapter-plus-face_sdxl_vit-h"
IPA_MODULE = "CLIP-ViT-H (IPAdapter)"

NEGATIVE = ("text, watermark, signature, logo, letters, caption, lowres, blurry, jpeg artifacts, "
            "deformed, disfigured, bad anatomy, extra limbs, extra fingers, mutated hands, "
            "cropped, frame, border")
SAFE_NEGATIVE = ", nsfw, nude"
# "YouTube-safe pictures" (a per-project choice in step 2, set by storyboard._ensure_forge): only then are nudity
# words in the negative prompt. Off, nothing pushes the picture AI to cover characters up.
SAFE = False


def negative_prompt(negative=None):
    return (NEGATIVE if negative is None else negative) + (SAFE_NEGATIVE if SAFE else "")

_proc = None


def _req(path, payload=None, timeout=600):
    # httpx: Python's built-in urllib gets its connection cut on big replies on this PC.
    with httpx.Client(timeout=timeout, trust_env=False) as c:
        r = c.post(URL + path, json=payload) if payload is not None else c.get(URL + path)
    if r.status_code >= 400:
        raise RuntimeError(f"Forge error {r.status_code} on {path}: {r.text[:500]}")
    return r.json() if r.content else None


OWN_URL = "http://127.0.0.1:7861"   # Riffmaker's own API-only Forge (no browser tab)
USER_URL = "http://127.0.0.1:7860"  # a Forge the user opened themselves (needs --api)
API_ONLY_BAT = Path(__file__).resolve().parent.parent / "tools" / "forge_api_only.bat"


def is_running():
    """True if a Forge API answers; uses the user's own Forge if it's open, else Riffmaker's."""
    global URL
    for u in (USER_URL, OWN_URL):
        try:
            with httpx.Client(timeout=3, trust_env=False) as c:
                if c.get(u + "/sdapi/v1/options").status_code == 200:
                    URL = u
                    return True
        except Exception:
            pass
    return False


_started_ckpt = None  # the model file Riffmaker's own Forge was started with


def own_forge_running():
    return _proc is not None and _proc.poll() is None


def start(progress=None, timeout=600, ckpt=None):
    """Start Forge in the background (if not running) and wait until its API answers.
    ckpt = full path of the picture model to load. (This Forge version can't switch models through its API:
    setting the option only changes a setting. So Riffmaker's own Forge is started with --ckpt, and
    restarted when another model is needed. It never changes the model saved in Forge's own settings.)"""
    global _proc, _started_ckpt
    ckpt = str(ckpt) if ckpt else None
    if is_running():
        mine = URL == OWN_URL and own_forge_running()
        if not (mine and ckpt and ckpt != _started_ckpt):
            return
        if progress:
            progress(0, desc="Switching the picture AI (restarting Forge, about a minute)")
        stop()
    if _proc is None or _proc.poll() is not None:
        LOG.parent.mkdir(exist_ok=True)
        log = open(LOG, "w", encoding="utf-8", errors="ignore")
        env = {k: v for k, v in os.environ.items()
               if k.upper() not in ("NODEFAULTCURRENTDIRECTORYINEXEPATH", "VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH")}
        if not ckpt:
            from . import pictureai
            ckpt = str(pictureai.path(pictureai.DEFAULT)) if pictureai.installed(pictureai.DEFAULT) else None
        if ckpt:
            env["RIFF_CKPT"] = ckpt
        env["RIFF_FORGE"] = str(FORGE_DIR)
        env["RIFF_ROOT"] = str(API_ONLY_BAT.parent.parent)
        _started_ckpt = ckpt
        _proc = subprocess.Popen(["cmd", "/c", str(API_ONLY_BAT)], cwd=str(FORGE_DIR), env=env,
                                 stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        childkill.adopt(_proc.pid)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if progress:
            progress(0, desc=f"Starting Stable Diffusion Forge ({int(time.time() - t0)} s)...")
        if is_running():
            return
        if _proc.poll() is not None:
            raise RuntimeError(f"Forge stopped while starting. See {LOG}")
        time.sleep(2)
    raise RuntimeError(f"Forge did not start within {timeout} s. See {LOG}")


def stop():
    global _proc
    if _proc is None:
        return
    if _proc.poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(_proc.pid)], capture_output=True)
    # Forge's python can outlive its cmd window: also stop whatever still holds Riffmaker's own port
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True).stdout
        port = OWN_URL.rsplit(":", 1)[1]
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[1].endswith(":" + port) and parts[3] == "LISTENING":
                subprocess.run(["taskkill", "/T", "/F", "/PID", parts[4]], capture_output=True)
    except Exception:
        pass
    _proc = None
    global _started_ckpt
    _started_ckpt = None


atexit.register(stop)


def interrupt():
    """Stop button: end the picture being drawn now."""
    try:
        with httpx.Client(timeout=5, trust_env=False) as c:
            c.post(URL + "/sdapi/v1/interrupt")
    except Exception:
        pass


def free_vram():
    """Ask Forge to move its model out of the GPU (so the storyboard AI has room)."""
    try:
        _req("/sdapi/v1/unload-checkpoint", {}, timeout=60)
    except Exception:
        pass


def reload_model():
    try:
        _req("/sdapi/v1/reload-checkpoint", {}, timeout=300)
    except Exception:
        pass


def pick_model():
    """The default model's file name (Forge's /sd-models endpoint is broken in this version, so look at
    the folders directly)."""
    from . import pictureai
    if pictureai.installed(pictureai.DEFAULT):
        return pictureai.MODELS[pictureai.DEFAULT]["file"]
    folder = FORGE_DIR / "webui" / "models" / "Stable-diffusion"
    models = sorted(p.name for p in folder.rglob("*.safetensors"))
    for pref in MODEL_PREFERENCE:
        for m in models:
            if pref.lower() in m.lower():
                return m
    xl = [m for m in models if "xl" in m.lower()]
    return (xl or models)[0]


def ensure_model(key=None, progress=None):
    """Load picture model `key` (pictureai.MODELS; None = default) in Forge. Returns its file name (the
    model title txt2img uses). Falls back to the default model if Forge can't load it (e.g. the user's
    own Forge on 7860 doesn't see Riffmaker's models folder)."""
    from . import pictureai
    key = key if key and pictureai.installed(key) else (pictureai.DEFAULT if pictureai.installed(pictureai.DEFAULT)
                                                        else None)
    if key is None:  # no known model: whatever Forge has
        start(progress)
        return _req("/sdapi/v1/options").get("sd_model_checkpoint", "") or pick_model()
    start(progress, ckpt=pictureai.path(key))  # (re)starts Riffmaker's own Forge with that model if needed
    if URL == OWN_URL and own_forge_running():
        return pictureai.MODELS[key]["file"]
    # the user's own Forge (port 7860) is open: use the model it has loaded, don't change their settings
    return _req("/sdapi/v1/options").get("sd_model_checkpoint", "") or pick_model()


def _profile(model_title):
    from . import pictureai
    return pictureai.by_file(model_title)[1]


def is_turbo(model_title):
    return _profile(model_title)["steps"] <= 10


_cn_models = None


def _cn_model(name):
    global _cn_models
    if not _cn_models:  # retry until Forge's ControlNet has finished loading
        for _ in range(10):
            try:
                _cn_models = [m for m in _req("/controlnet/model_list").get("model_list", []) if m != "None"]
            except Exception:
                _cn_models = []
            if _cn_models:
                break
            time.sleep(3)
    for m in _cn_models or []:
        if name.lower() in m.lower():
            return m
    return None


def _b64(img, gray=False):
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    img = img.convert("L").convert("RGB") if gray else img.convert("RGB")
    img.thumbnail((768, 768))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


ESRGAN_FILE = FORGE_DIR / "webui" / "models" / "RealESRGAN" / "RealESRGAN_x4plus.pth"
ESRGAN_NAME = "R-ESRGAN 4x+"


def upscaler_available():
    """Real-ESRGAN (sharp AI upscaler). Only used when its model file is there: otherwise Forge would
    download it by itself, and downloads need the user's OK."""
    return ESRGAN_FILE.exists()


def upscale(images, scale=2.0):
    """AI-upscale a list of PIL images (Real-ESRGAN, or Lanczos when it isn't installed)."""
    payload = {"imageList": [{"data": _b64_full(im), "name": f"{i}.png"} for i, im in enumerate(images)],
               "resize_mode": 0, "upscaling_resize": scale,
               "upscaler_1": ESRGAN_NAME if upscaler_available() else "Lanczos", "show_extras_results": True}
    r = _req("/sdapi/v1/extra-batch-images", payload, timeout=900)
    return [Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB") for b in r["images"]]


def _b64_full(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


MONO_NEGATIVE = "(color, colorful, saturated colors, purple, sepia:1.3), "


def to_mono(img):
    """Black & white art styles: the picture AI and colour reference pictures still sneak in colour."""
    return img.convert("L").convert("RGB")


def txt2img(prompt, width, height, seed=-1, refs=None, hires=False, negative=None, model_title="",
            enhance=False, mono=False):
    """Generate one picture.

    refs: list of (image_path, kind, weight[, guidance_start]), kind = "style"/"look" or "face".
    mono: black & white art style (grey reference pictures, colour in the negative prompt, grey result).
    Returns (PIL image, seed used).
    """
    pf = _profile(model_title)
    payload = {
        "prompt": pf["prefix"] + prompt + pf["suffix"],
        "negative_prompt": pf["negative"] + (MONO_NEGATIVE if mono else "") + negative_prompt(negative),
        "width": width,
        "height": height,
        "seed": seed,
        "steps": pf["steps"],
        "cfg_scale": pf["cfg"],
        "sampler_name": pf["sampler"],
        "scheduler": pf["scheduler"],
        "batch_size": 1,
        "n_iter": 1,
        "send_images": True,
        "save_images": False,
    }
    if enhance:  # "Enhance": twice the size, AI upscaler, more detail steps (about 3x slower)
        payload.update({"enable_hr": True, "hr_scale": 2.0,
                        "hr_upscaler": ESRGAN_NAME if upscaler_available() else "Lanczos",
                        "denoising_strength": 0.35, "hr_second_pass_steps": pf["enhance_steps"],
                        "hr_sampler_name": pf["sampler"], "hr_scheduler": pf["scheduler"]})
    elif hires:
        payload.update({"enable_hr": True, "hr_scale": 1.5, "hr_upscaler": "Lanczos",
                        "denoising_strength": 0.4, "hr_second_pass_steps": pf["hr_steps"],
                        "hr_sampler_name": pf["sampler"], "hr_scheduler": pf["scheduler"]})
    payload.update(_ref_units(refs, gray=mono))
    r = _req("/sdapi/v1/txt2img", payload, timeout=900)
    img = Image.open(io.BytesIO(base64.b64decode(r["images"][0]))).convert("RGB")
    info = json.loads(r.get("info") or "{}")
    return (to_mono(img) if mono else img), int(info.get("seed", seed))


def _ref_units(refs, gray=False):
    units = []
    for ref in (refs or [])[:3]:
        path, kind, weight = ref[:3]
        # style refs start after the layout is set, so the prompt decides what's in the shot;
        # a 4th value overrides that (e.g. outfit refs of approved character pictures)
        start = ref[3] if len(ref) > 3 else (0.3 if kind == "style" else 0.0)
        model = _cn_model(IPA_FACE if kind == "face" else IPA_STYLE)
        if not model:
            continue
        units.append({"enabled": True, "module": IPA_MODULE, "model": model, "weight": weight,
                      "image": _b64(path, gray), "resize_mode": "Crop and Resize", "processor_res": 512,
                      "guidance_start": start, "guidance_end": 1.0,
                      "control_mode": "Balanced", "pixel_perfect": False})
    return {"alwayson_scripts": {"ControlNet": {"args": units}}} if units else {}


def inpaint(img, mask, prompt, seed=-1, refs=None, denoise=0.4, size=(1024, 1024), negative=None,
            model_title="", padding=48, mono=False):
    """Redraw only the white part of `mask` (PIL 'L'), at `size` resolution ("only masked"), and paste it
    back. Used to fix faces."""
    pf = _profile(model_title)
    payload = {
        "init_images": [_b64_full(img)], "mask": _b64_full(mask.convert("RGB")),
        "prompt": pf["prefix"] + prompt + pf["suffix"], "negative_prompt": pf["negative"] + (MONO_NEGATIVE if mono else "") + negative_prompt(negative),
        "seed": seed, "steps": pf["inpaint_steps"], "cfg_scale": pf["cfg"],
        "sampler_name": pf["sampler"], "scheduler": pf["scheduler"],
        "denoising_strength": denoise, "width": size[0], "height": size[1],
        "inpaint_full_res": True, "inpaint_full_res_padding": padding, "mask_blur": 8,
        "inpainting_fill": 1, "resize_mode": 0, "send_images": True, "save_images": False,
    }
    payload.update(_ref_units(refs, gray=mono))
    r = _req("/sdapi/v1/img2img", payload, timeout=900)
    img = Image.open(io.BytesIO(base64.b64decode(r["images"][0]))).convert("RGB")
    return to_mono(img) if mono else img


def img2img(img, prompt, seed=-1, refs=None, denoise=0.6, negative=None, model_title="", mono=False):
    """Redraw a whole picture from `img` (same size): keeps its layout, changes what the prompt asks.
    Used for the "after" picture of change-over-time shots."""
    pf = _profile(model_title)
    w, h = img.size
    payload = {
        "init_images": [_b64_full(img)],
        "prompt": pf["prefix"] + prompt + pf["suffix"],
        "negative_prompt": pf["negative"] + (MONO_NEGATIVE if mono else "") + negative_prompt(negative),
        "seed": seed, "steps": max(pf["inpaint_steps"], pf["steps"]), "cfg_scale": pf["cfg"],
        "sampler_name": pf["sampler"], "scheduler": pf["scheduler"], "denoising_strength": denoise,
        "width": w, "height": h, "resize_mode": 0, "send_images": True, "save_images": False,
    }
    payload.update(_ref_units(refs, gray=mono))
    r = _req("/sdapi/v1/img2img", payload, timeout=900)
    out = Image.open(io.BytesIO(base64.b64decode(r["images"][0]))).convert("RGB")
    if out.size != img.size:
        out = out.resize(img.size, Image.LANCZOS)
    return to_mono(out) if mono else out


def refresh_loras():
    try:
        _req("/sdapi/v1/refresh-loras", {}, timeout=60)
    except Exception:
        pass


def make_room():
    """Before the story AI (gemma3, ~8-10 GB) runs: Forge's leftovers in graphics memory don't fit next to it
    on a 12 GB card, so stop Riffmaker's own Forge (it starts again by itself when pictures are needed)."""
    free_vram()
    stop()
