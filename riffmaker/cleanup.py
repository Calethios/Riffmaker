"""Clean up: free disk space per project. Deletes for good (not to the Recycle Bin, which wouldn't free space)."""
import json
import shutil
from pathlib import Path

# label -> (what it is, files/folders inside the project; storyboard keys to forget)
PARTS = {
    "Moving clips": (["clips"], ["clip", "clip_tall", "clip_hq", "clip_tall_hq"]),
    "Full-quality pictures": (["final_pictures"], ["image", "image_tall", "image_hq", "image_tall_hq"]),
    "Storyboard previews": (["previews"], ["preview"]),
    "Character sheets": (["characters"], []),
    "Vocals and work files": (["vocals.wav", "line_check.wav", "shots_used.json", "clips/jobs.json",
                               "characters/*/lora_train", "render_parts"], []),
    "Finished videos": (["*.mp4"], []),
}
KEEP_VIDEOS = ["Moving clips", "Full-quality pictures", "Storyboard previews", "Character sheets",
               "Vocals and work files"]


def _paths(project, patterns):
    project = Path(project)
    out = []
    for pat in patterns:
        out += [p for p in project.glob(pat) if p.exists()]
    return out


def _size(p):
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def fmt_size(n):
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.1f} GB"
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.0f} MB"
    return f"{n / 1024:.0f} KB"


def sizes(project):
    """{label: bytes} for each part, plus 'Whole project'."""
    out = {label: sum(_size(p) for p in _paths(project, pats)) for label, (pats, _) in PARTS.items()}
    out["Whole project"] = _size(Path(project)) if Path(project).exists() else 0
    return out


def delete(project, labels):
    """Delete the chosen parts; the storyboard forgets the deleted files. Returns bytes freed."""
    project = Path(project)
    freed = 0
    forget = []
    for label in labels:
        pats, keys = PARTS[label]
        forget += keys
        for p in _paths(project, pats):
            freed += _size(p)
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
    sbp = project / "storyboard.json"
    if forget and sbp.exists():
        sb = json.loads(sbp.read_text())
        for sh in sb.get("shots", []):
            for k in forget:
                if k in sh:
                    sh[k] = None
        sbp.write_text(json.dumps(sb, indent=1))
    if "Character sheets" in labels:
        freed += _delete_loras(project)
        cp = project / "characters.json"
        if cp.exists():
            cp.unlink()
    return freed


def _delete_loras(project):
    """The project's character LoRAs live in <Riffmaker>\\loras; delete them with the character sheets."""
    cp = Path(project) / "characters.json"
    freed = 0
    if cp.exists():
        loras = Path(__file__).resolve().parent.parent / "loras"
        for c in json.loads(cp.read_text()).values():
            name = (c.get("lora") or {}).get("name")
            if name and (loras / f"{name}.safetensors").exists():
                f = loras / f"{name}.safetensors"
                freed += f.stat().st_size
                f.unlink()
    return freed


def delete_project(project):
    project = Path(project)
    freed = _size(project) + _delete_loras(project)
    shutil.rmtree(project, ignore_errors=True)
    return freed
