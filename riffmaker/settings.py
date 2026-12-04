"""Where Riffmaker finds the outside programs (Forge, FramePack, Ollama) on this PC.

Saved in riffmaker_settings.json next to app.py (written by the installer or by hand; never uploaded).
Anything not in the file uses the installer's layout: <Riffmaker>/components/...
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "riffmaker_settings.json"

DEFAULTS = {
    # Stable Diffusion WebUI Forge, the one-click package folder (has environment.bat and webui\)
    "forge_dir": str(ROOT / "components" / "forge"),
    # FramePack one-click package folder (has system\python and webui\); optional
    "framepack_dir": str(ROOT / "components" / "framepack"),
    # Ollama program, and where its models are kept ("" = Ollama's own choice)
    "ollama_exe": str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"),
    "ollama_models": "",
}

_cache = None


def load():
    global _cache
    if _cache is None:
        data = {}
        if FILE.exists():
            try:
                data = json.loads(FILE.read_text(encoding="utf-8"))
            except ValueError as e:
                raise RuntimeError(f"{FILE.name} is damaged ({e}). Fix it or delete it and run the installer "
                                   f"again.") from e
        _cache = {**DEFAULTS, **{k: v for k, v in data.items() if v is not None}}
    return _cache


def get(key):
    return load()[key]


def path(key):
    return Path(get(key))


def save(**changes):
    """Write changed keys to the file (keeps keys this version doesn't know)."""
    global _cache
    data = json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}
    data.update(changes)
    FILE.write_text(json.dumps(data, indent=1), encoding="utf-8")
    _cache = None
