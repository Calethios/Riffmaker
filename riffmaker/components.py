"""Installs and updates the outside parts Riffmaker uses (listed in components.json at tested versions).

Used by the installer (python -m riffmaker.components install forge dreamshaper ...) and by the update
checker in the app. Every download resumes where it stopped and is checked against its fingerprint
(sha256) when one is known. What is installed, and at which version, is kept in components_installed.json.

    python -m riffmaker.components status
    python -m riffmaker.components install <part> [<part> ...]
    python -m riffmaker.components use <part> <folder>     (an existing Forge / FramePack / Ollama)
"""
import hashlib
import json
import os
import shutil
import ssl
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import httpx

from . import settings

ROOT = settings.ROOT
MANIFEST = ROOT / "components.json"
STATE = ROOT / "components_installed.json"
DOWNLOADS = ROOT / "downloads"
TOOLS = ROOT / "tools"
SEVEN_ZIP_URL = "https://www.7-zip.org/a/7zr.exe"
CHUNK = 1 << 20

FORGE_PATCH_FILE = "webui/extensions-builtin/sd_forge_controlnet/lib_controlnet/external_code.py"
FORGE_PATCH_OLD = """            img = np.array(api.decode_base64_to_image(unit.image)).astype('uint8')
            unit.image = {
                "image": img,
                "mask": np.zeros_like(img),
            }
"""
FORGE_PATCH_NEW = """            # Riffmaker fix: the sampler code expects a plain image array, not a dict
            # (original kept in external_code.py.riffmaker-backup)
            unit.image = np.array(api.decode_base64_to_image(unit.image)).astype('uint8')
"""


def manifest(path=MANIFEST):
    return json.loads(Path(path).read_text(encoding="utf-8"))["components"]


def installed():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def _mark(key, version):
    data = installed()
    data[key] = version
    STATE.write_text(json.dumps(data, indent=1), encoding="utf-8")


def _expand(s):
    return Path(s.replace("{root}", str(ROOT)).replace("{forge}", settings.get("forge_dir")))


def _say(progress, frac, text):
    if progress:
        progress(frac, desc=text)
    else:
        print(f"[{frac * 100:5.1f}%] {text}", flush=True)


def _ssl():
    """Windows' own certificate store (works behind antivirus HTTPS scanning, e.g. Norton).
    (Not truststore: it loops with pip-system-certs.)"""
    return ssl.create_default_context()


def _client(timeout=60):
    return httpx.Client(verify=_ssl(), follow_redirects=True, timeout=timeout, trust_env=True,
                        headers={"User-Agent": "Riffmaker-installer"})


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def download(url, dest, sha=None, size=None, progress=None, label=None):
    """Download with resume. Returns dest. Raises if the file's fingerprint doesn't match."""
    dest = Path(dest)
    label = label or dest.name
    if dest.exists() and (size is None or dest.stat().st_size == size) and (not sha or sha256(dest) == sha):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(6):
        have = part.stat().st_size if part.exists() else 0
        if size and have >= size:
            break
        try:
            hdr = {"Range": f"bytes={have}-"} if have else {}
            with _client(timeout=httpx.Timeout(60, read=120)) as c, c.stream("GET", url, headers=hdr) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                if have and r.status_code != 206:   # server ignored the resume: start over
                    have = 0
                total = size or (have + int(r.headers.get("content-length", 0))) or None
                t0, got0 = time.time(), have
                with open(part, "ab" if have else "wb") as f:
                    for b in r.iter_bytes(CHUNK):
                        f.write(b)
                        have += len(b)
                        if total:
                            mbs = (have - got0) / max(time.time() - t0, 0.1) / 1e6
                            left = (total - have) / 1e6 / max(mbs, 0.01)
                            _say(progress, have / total, f"Downloading {label}: {have / 1e9:.2f} of "
                                 f"{total / 1e9:.2f} GB, {mbs:.1f} MB/s, about {int(left // 60)} min left")
            break
        except (httpx.HTTPError, OSError) as e:
            _say(progress, 0, f"Download of {label} interrupted ({type(e).__name__}); trying again...")
            time.sleep(min(5 * (attempt + 1), 30))
    else:
        raise RuntimeError(f"Couldn't download {label}. Check the internet connection and run it again; "
                           f"it continues where it stopped.")
    if size and part.stat().st_size != size:
        raise RuntimeError(f"{label}: download incomplete ({part.stat().st_size} of {size} bytes). Run it again.")
    if sha:
        _say(progress, 1, f"Checking {label}...")
        got = sha256(part)
        if got != sha:
            part.unlink()
            raise RuntimeError(f"{label} arrived damaged (fingerprint doesn't match); deleted it. Run it again.")
    os.replace(part, dest)
    return dest


def _seven_zip(progress):
    exe = TOOLS / "7zr.exe"
    if not exe.exists():
        download(SEVEN_ZIP_URL, exe, progress=progress, label="7-Zip extractor")
    return exe


def _extract_7z(archive, target, progress):
    _say(progress, 0, f"Unpacking {archive.name} (a few minutes)...")
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(_seven_zip(progress)), "x", "-y", f"-o{target}", str(archive)], check=True,
                   stdout=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _package_dir(target):
    """The one-click packages unpack into a folder of their own; find the one with run.bat."""
    if (target / "run.bat").exists():
        return target
    for d in target.iterdir():
        if d.is_dir() and (d / "run.bat").exists():
            return d
    raise RuntimeError(f"Unpacked, but no run.bat found in {target}.")


# ---------- the parts ----------

def patch_forge(forge_dir):
    """Riffmaker's one-line fix in Forge's ControlNet (reference pictures). Safe to run again."""
    f = Path(forge_dir) / FORGE_PATCH_FILE
    s = f.read_text(encoding="utf-8")
    if FORGE_PATCH_NEW in s:
        return "already patched"
    if FORGE_PATCH_OLD not in s:
        raise RuntimeError(f"Forge's {f.name} looks different than expected; reference pictures may not work.")
    backup = f.with_name(f.name + ".riffmaker-backup")
    if not backup.exists():
        shutil.copy(f, backup)
    f.write_text(s.replace(FORGE_PATCH_OLD, FORGE_PATCH_NEW), encoding="utf-8")
    return "patched"


def _install_forge(c, progress):
    target = Path(settings.get("forge_dir"))
    if not (target / "webui" / "webui.bat").exists():
        archive = download(c["url"], DOWNLOADS / Path(c["url"]).name, c.get("sha256"), c.get("bytes"),
                           progress, "Forge")
        tmp = target.with_name(target.name + "_unpack")
        _extract_7z(archive, tmp, progress)
        src = _package_dir(tmp)
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(src), str(target))
        shutil.rmtree(tmp, ignore_errors=True)
        archive.unlink(missing_ok=True)
    git = target / "system" / "git" / "bin" / "git.exe"
    web = target / "webui"
    if c.get("commit") and git.exists():
        _say(progress, 0, "Setting Forge to the tested version...")
        head = subprocess.run([str(git), "-C", str(web), "rev-parse", "HEAD"], capture_output=True, text=True)
        if head.stdout.strip() != c["commit"]:
            subprocess.run([str(git), "-C", str(web), "fetch", "--quiet", "origin"], check=True)
            subprocess.run([str(git), "-C", str(web), "checkout", "--quiet", "--force", c["commit"]], check=True)
    patch_forge(target)
    for i, f in enumerate(c.get("files", [])):
        download(f["url"], _expand(f["dest"]), f.get("sha256"), f.get("bytes"), progress,
                 f"Forge add-on {i + 1} of {len(c['files'])}")


def _ollama_exe():
    return settings.path("ollama_exe")


def _install_ollama(c, progress):
    exe = _ollama_exe()
    if not exe.exists():
        setup = download(c["url"], DOWNLOADS / "OllamaSetup.exe", c.get("sha256"), c.get("bytes"), progress,
                         "Ollama")
        _say(progress, 0, "Installing Ollama...")
        subprocess.run([str(setup), "/VERYSILENT", "/NORESTART", "/SUPPRESSMSGBOXES"], check=True)
        setup.unlink(missing_ok=True)
        if not exe.exists():
            raise RuntimeError(f"Ollama was installed but not found at {exe}.")
    from . import llm
    llm.start()
    _say(progress, 0, f"Downloading the story AI ({c['model']}, about 8 GB)...")
    with _client(timeout=httpx.Timeout(60, read=600)) as cl, \
            cl.stream("POST", llm.URL + "/api/pull", json={"name": c["model"]}) as r:
        for line in r.iter_lines():
            if not line:
                continue
            ev = json.loads(line)
            if ev.get("error"):
                raise RuntimeError(f"Ollama: {ev['error']}")
            if ev.get("total"):
                _say(progress, ev.get("completed", 0) / ev["total"],
                     f"Story AI: {ev.get('completed', 0) / 1e9:.2f} of {ev['total'] / 1e9:.2f} GB")
    llm.unload()


def _install_framepack(c, progress):
    target = Path(settings.get("framepack_dir"))
    if not (target / "system" / "python" / "python.exe").exists():
        archive = download(c["url"], DOWNLOADS / Path(c["url"]).name, c.get("sha256"), c.get("bytes"),
                           progress, "FramePack")
        tmp = target.with_name(target.name + "_unpack")
        _extract_7z(archive, tmp, progress)
        src = _package_dir(tmp)
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(src), str(target))
        shutil.rmtree(tmp, ignore_errors=True)
        archive.unlink(missing_ok=True)
    py = target / "system" / "python" / "python.exe"
    hf = target / "webui" / "hf_download"
    for i, repo in enumerate(c.get("models", [])):
        _say(progress, i / len(c["models"]), f"Downloading FramePack's video AI, part {i + 1} of "
             f"{len(c['models'])} ({repo}); about 40 GB in total, this takes a while")
        env = dict(os.environ, HF_HOME=str(hf), HF_HUB_DISABLE_SYMLINKS_WARNING="1")
        subprocess.run([str(py), "-c", f"from huggingface_hub import snapshot_download; "
                                       f"snapshot_download({repo!r})"], check=True, env=env)


def _python310():
    """A Python 3.10 for the trainer's own environment (with pip): the installer's real cpython-3.10.* folder,
    else the one Riffmaker runs on. Not `uv venv`: it points at uv's folder shortcut, which Windows 11 refuses
    ("untrusted mount point", os error 448), and it makes no pip."""
    for d in sorted((ROOT / "python").glob("cpython-3.10.*"), reverse=True):
        try:
            junction = d.lstat().st_file_attributes & 0x400   # FILE_ATTRIBUTE_REPARSE_POINT
        except (OSError, AttributeError):
            junction = True
        if not junction and (d / "python.exe").exists():
            return [str(d / "python.exe"), "-m", "venv"]
    base = Path(sys.base_prefix) / "python.exe"
    return [str(base), "-m", "venv"]


def _install_lora_trainer(c, progress):
    trainer = TOOLS / "lora-trainer"
    scripts = trainer / "sd-scripts"
    if not (scripts / "sdxl_train_network.py").exists():
        z = download(c["url"], DOWNLOADS / "sd-scripts.zip", c.get("sha256"), c.get("bytes"), progress,
                     "LoRA trainer")
        with zipfile.ZipFile(z) as zf:
            top = zf.namelist()[0].split("/")[0]
            zf.extractall(trainer)
        if scripts.exists():
            shutil.rmtree(scripts)
        (trainer / top).rename(scripts)
        z.unlink(missing_ok=True)
    venv = trainer / "venv"
    py = venv / "Scripts" / "python.exe"
    if not py.exists():
        _say(progress, 0, "Making the trainer's own Python environment...")
        subprocess.run(_python310() + [str(venv)], check=True)
    _say(progress, 0, "Installing the trainer's packages (about 5 GB, takes a while)...")
    pip = [str(py), "-m", "pip", "install", "-q", "--disable-pip-version-check"]
    subprocess.run(pip + ["torch==2.5.1", "torchvision==0.20.1", "--index-url",
                          "https://download.pytorch.org/whl/cu124"], check=True)
    subprocess.run(pip + ["-r", "requirements.txt"], check=True, cwd=str(scripts))
    # the trainer would fetch the SDXL text tokenizers from the internet; Forge has them
    sdxl = Path(settings.get("forge_dir")) / "webui" / "backend" / "huggingface" / "stabilityai" / \
        "stable-diffusion-xl-base-1.0"
    for src, name in (("tokenizer", "openai_clip-vit-large-patch14"),
                      ("tokenizer_2", "laion_CLIP-ViT-bigG-14-laion2B-39B-b160k")):
        dst = trainer / "tokenizers" / name
        if not dst.exists():
            shutil.copytree(sdxl / src, dst)


def _install_file(c, progress):
    download(c["url"], _expand(c["dest"]), c.get("sha256"), c.get("bytes"), progress, c["label"].split(" (")[0])


KINDS = {"file": _install_file, "forge": _install_forge, "ollama": _install_ollama,
         "framepack": _install_framepack, "lora_trainer": _install_lora_trainer}


def install(keys, progress=None, man=None):
    """Install (or bring to the tested version) the given parts, in a sensible order."""
    man = man or manifest()
    order = [k for k in man if k in keys]   # manifest order: Forge before its models
    for n, k in enumerate(order):
        c = man[k]
        _say(progress, 0, f"Part {n + 1} of {len(order)}: {c['label']}")
        KINDS[c["kind"]](c, progress)
        _mark(k, c["version"])
    shutil.rmtree(DOWNLOADS, ignore_errors=True)
    return order


def is_present(key, c=None):
    """Is the part on this PC at all (whatever version)?"""
    c = c or manifest()[key]
    kind = c["kind"]
    if kind == "file":
        p = _expand(c["dest"])
        return p.exists() and (not c.get("bytes") or p.stat().st_size == c["bytes"])
    if kind == "forge":
        return (Path(settings.get("forge_dir")) / "webui" / "webui.bat").exists()
    if kind == "ollama":
        return _ollama_exe().exists()
    if kind == "framepack":
        return (Path(settings.get("framepack_dir")) / "system" / "python" / "python.exe").exists()
    if kind == "lora_trainer":
        return (TOOLS / "lora-trainer" / "venv" / "Scripts" / "python.exe").exists()
    return False


def status(man=None):
    """[(key, label, state)] with state 'ok', 'update' (a newer tested version), 'missing' or 'yours'
    (installed by you, not by Riffmaker: left alone)."""
    man = man or manifest()
    have = installed()
    out = []
    for k, c in man.items():
        if not is_present(k, c):
            state = "missing"
        elif k not in have:
            state = "yours"
        elif have[k] != c["version"]:
            state = "update"
        else:
            state = "ok"
        out.append((k, c["label"], state))
    return out


def use_existing(key, folder):
    """Point Riffmaker at a part the user already has (not managed by Riffmaker's updates)."""
    folder = str(Path(folder))
    if key == "forge":
        settings.save(forge_dir=folder)
    elif key == "framepack":
        settings.save(framepack_dir=folder)
    elif key == "ollama":
        exe = Path(folder) / "ollama.exe" if Path(folder).is_dir() else Path(folder)
        settings.save(ollama_exe=str(exe))
    else:
        raise ValueError(key)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] == "status":
        for k, label, state in status():
            print(f"{state:8} {k:13} {label}")
    elif args[0] == "install":
        install(args[1:])
        print("ALL DONE")
    elif args[0] == "use":
        use_existing(args[1], args[2])
        print("saved")
    elif args[0] == "patch-forge":
        print(patch_forge(settings.get("forge_dir")))
    else:
        print(__doc__)
