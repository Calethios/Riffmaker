"""Local storyboard AI via Ollama (free, runs on your GPU). Model: gemma3:12b (can see images)."""
import base64
import io
import json
import os
import subprocess
import time
from pathlib import Path

import httpx
from PIL import Image

from . import settings

URL = "http://127.0.0.1:11434"
MODEL = "gemma3:12b"
OLLAMA_EXE = settings.path("ollama_exe")
MODELS_DIR = settings.get("ollama_models")


def _req(path, payload=None, timeout=900):
    with httpx.Client(timeout=timeout, trust_env=False) as c:
        r = c.post(URL + path, json=payload) if payload is not None else c.get(URL + path)
    r.raise_for_status()
    return r.json() if r.content else None


def is_running():
    try:
        _req("/api/version", timeout=3)
        return True
    except Exception:
        return False


def start():
    if is_running():
        return
    env = dict(os.environ, OLLAMA_MODELS=MODELS_DIR) if MODELS_DIR else dict(os.environ)
    subprocess.Popen([str(OLLAMA_EXE), "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(60):
        if is_running():
            return
        time.sleep(1)
    raise RuntimeError("Could not start Ollama.")


def has_model():
    try:
        tags = _req("/api/tags", timeout=10).get("models", [])
        return any(t["name"].startswith(MODEL) for t in tags)
    except Exception:
        return False


def unload():
    """Free the GPU memory the storyboard AI is using."""
    try:
        _req("/api/generate", {"model": MODEL, "keep_alive": 0}, timeout=60)
    except Exception:
        pass


def _img_b64(path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((896, 896))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def chat(system, user, images=None, schema=None, temperature=0.8):
    msg = {"role": "user", "content": user}
    if images:
        msg["images"] = [_img_b64(p) for p in images]
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system}, msg],
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": temperature, "num_ctx": 8192},
    }
    if schema:
        payload["format"] = schema
    r = _req("/api/chat", payload)
    text = r["message"]["content"]
    if schema:
        return json.loads(text)
    return text.strip()


DESCRIBE_PROMPTS = {
    "character": ("Describe ONLY the main character's look so an image generator can redraw them: "
                  "gender, approximate age, face, hair, build, clothing, armor, accessories, colors. "
                  "Comma-separated keywords, max 50 words. No background, no story."),
    "background": ("Describe ONLY the place/setting: landscape or architecture, era, time of day, "
                   "weather, key objects, colors. Comma-separated keywords, max 40 words."),
    "mood": ("Describe ONLY the mood and lighting: atmosphere, light sources, contrast, color palette, "
             "weather/particles (fog, smoke, embers). Comma-separated keywords, max 30 words."),
    "style": ("Describe ONLY the art style: medium (oil painting, photo, ink, 3D...), technique, "
              "level of detail, era/influences in general terms, texture. Comma-separated keywords, max 30 words. "
              "Do not name living artists."),
}


def describe(image_path, kind):
    return chat("You write precise, compact visual descriptions for an AI image generator.",
                DESCRIBE_PROMPTS[kind], images=[image_path], temperature=0.3)
