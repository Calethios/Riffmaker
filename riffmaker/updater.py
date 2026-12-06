"""Update checker: is there a newer Riffmaker on GitHub, and are there tested updates for its parts?

Riffmaker itself: the latest GitHub release (tag v1.2.3). Updating downloads that release's code and
copies it over the old code; venv, projects, models, LoRAs, logs and settings are never touched.
The changed files are backed up in logs/before_update_<old version>.zip first.
Parts (Forge, picture AIs, ...): components.json lists the versions tested with this Riffmaker; a part
that Riffmaker installed and that is at another version is offered as an update (components.py).
A developer copy (a git checkout) is never overwritten: it's updated with git.
"""
import io
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from . import components
from .version import REPO, VERSION

ROOT = components.ROOT
CACHE = ROOT / "logs" / "update_check.json"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
EVERY = 6 * 3600
# never replaced by an update (the user's data, big downloads, this PC's settings)
KEEP = {"venv", "projects", "models", "loras", "logs", "components", "downloads", ".git", "character_packs",
        "riffmaker_settings.json", "components_installed.json"}
KEEP_TOOLS = {"lora-trainer", "uv", "7zr.exe"}


def _ver(s):
    try:
        return tuple(int(x) for x in str(s).lstrip("vV").split("."))
    except ValueError:
        return (0,)


def is_dev_copy():
    return (ROOT / ".git").exists()


def check(force=False):
    """{'current', 'latest', 'newer', 'notes', 'zip', 'error'}; asks GitHub at most every 6 hours."""
    if not force and CACHE.exists():
        try:
            c = json.loads(CACHE.read_text(encoding="utf-8"))
            if time.time() - c.get("checked", 0) < EVERY and c.get("current") == VERSION:
                return c
        except ValueError:
            pass
    out = {"current": VERSION, "latest": None, "newer": False, "notes": "", "zip": None, "error": None,
           "checked": time.time()}
    try:
        with components._client(timeout=15) as c:
            r = c.get(API, headers={"Accept": "application/vnd.github+json"})
        if r.status_code == 404:
            out["latest"] = VERSION       # no release published yet
        else:
            r.raise_for_status()
            rel = r.json()
            out.update(latest=rel["tag_name"].lstrip("vV"), notes=(rel.get("body") or "").strip()[:1500],
                       zip=rel["zipball_url"])
            out["newer"] = _ver(out["latest"]) > _ver(VERSION)
    except Exception as e:
        out["error"] = f"Couldn't reach GitHub ({type(e).__name__})."
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(out), encoding="utf-8")
    return out


def part_updates():
    """Parts Riffmaker installed that have a newer tested version, and parts that are missing."""
    st = components.status()
    return ([(k, label) for k, label, s in st if s == "update"],
            [(k, label) for k, label, s in st if s == "missing"])


def _skip(rel):
    parts = rel.parts
    if not parts or parts[0] in KEEP:
        return True
    return parts[0] == "tools" and len(parts) > 1 and parts[1] in KEEP_TOOLS


def update_riffmaker(info, progress=None):
    """Download the release and copy its code over this copy. Returns a message (restart needed)."""
    if is_dev_copy():
        raise RuntimeError("This is the developer copy (a git checkout): it's updated with git, not here.")
    if not info.get("zip"):
        raise RuntimeError("No release to update to.")
    components._say(progress, 0, f"Downloading Riffmaker {info['latest']}...")
    with components._client(timeout=120) as c:
        r = c.get(info["zip"])
        r.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    top = zf.namelist()[0].split("/")[0]
    new = {}
    for name in zf.namelist():
        if name.endswith("/"):
            continue
        rel = Path(name[len(top) + 1:])
        if not _skip(rel):
            new[rel] = zf.read(name)
    if not (Path("app.py") in new and Path("riffmaker/version.py") in new):
        raise RuntimeError("The download doesn't look like Riffmaker; nothing was changed.")
    old_req = (ROOT / "requirements.txt").read_bytes() if (ROOT / "requirements.txt").exists() else b""
    # back up what will change
    backup = ROOT / "logs" / f"before_update_{VERSION}.zip"
    backup.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(backup, "w", zipfile.ZIP_DEFLATED) as bz:
        for rel in new:
            if (ROOT / rel).exists():
                bz.write(ROOT / rel, str(rel))
    components._say(progress, 0.5, "Copying the new version...")
    for rel, data in new.items():
        dst = ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
    if new.get(Path("requirements.txt"), old_req) != old_req:
        components._say(progress, 0.7, "Installing new Python packages (can take a few minutes)...")
        install_requirements()
    CACHE.unlink(missing_ok=True)
    return (f"Riffmaker {info['latest']} is installed. Close the Riffmaker window and start it again. "
            f"(The old version's files are saved in logs\\{backup.name}.)")


def install_requirements():
    uv = ROOT / "tools" / "uv" / "uv.exe"
    py = ROOT / "venv" / "Scripts" / "python.exe"
    req = str(ROOT / "requirements.txt")
    if uv.exists():
        cmd = [str(uv), "pip", "install", "--system-certs", "--index-strategy", "unsafe-best-match", "--python", str(py), "-r", req]
    else:
        cmd = [str(py if py.exists() else sys.executable), "-m", "pip", "install", "-q", "-r", req]
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def summary_md(info=None):
    """The text for the Updates box in the app."""
    info = info or check()
    ups, missing = part_updates()
    lines = [f"**Riffmaker {VERSION}**"]
    if info.get("error"):
        lines.append(f"Couldn't check for updates: {info['error']}")
    elif info.get("newer"):
        lines.append(f"🔔 **Riffmaker {info['latest']} is available.**" + (f"\n\nWhat's new:\n{info['notes']}"
                                                                         if info.get("notes") else ""))
        if is_dev_copy():
            lines.append("(This is the developer copy: it's updated with git.)")
    else:
        lines.append("✔ Riffmaker is up to date.")
    if ups:
        lines.append("🔔 Tested updates for: " + ", ".join(label.split(" (")[0] for _, label in ups))
    if missing:
        lines.append("Not installed (optional): " + ", ".join(label.split(" (")[0] for _, label in missing))
    return "\n\n".join(lines)
