"""Character packs: one character's whole identity in one .zip file, to reuse in any later project.

A pack holds character.json (for Riffmaker), character.txt (for people), the reference pictures, the approved
character sheet pictures, the 'Train more' test pictures and, if wanted, the LoRA file. Everything is a copy,
so the pack keeps working after the original project (and its LoRA) is deleted.

Packs are saved in <Riffmaker>/character_packs/ (never touched by updates or Clean up)."""
import json
import re
import shutil
import time
import zipfile
from pathlib import Path

from . import characters as chars, lora, pictureai
from .version import VERSION

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "character_packs"
FORMAT = 1
PIC_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _safe(name):
    return re.sub(r"[^A-Za-z0-9 _-]", "", name).strip()[:40] or "Character"


def _descriptions(project, images):
    """The story AI's descriptions of the reference pictures (made when the storyboard was written)."""
    p = Path(project) / "ref_descriptions.json"
    cache = json.loads(p.read_text()) if p.exists() else {}
    return {Path(i).name: cache[f"character|{i}"] for i in images if f"character|{i}" in cache}


def _text(d, lora_note):
    L = d.get("lora") or {}
    lines = [f"CHARACTER PACK: {d['name']}", f"Made with Riffmaker {d['riffmaker']} on {d['exported']}", "",
             f"Name: {d['name']}", f"Looks: {d['looks'] or '-'}", f"Outfit: {d['outfit'] or '-'}",
             f"What they do in the video: {d['performs'] or '-'}", ""]
    if d.get("ai_descriptions"):
        lines.append("How the story AI described the reference pictures:")
        lines += [f"  {k}: {v}" for k, v in d["ai_descriptions"].items()]
        lines.append("")
    lines.append(f"Reference pictures ({len(d['references'])}):")
    lines += [f"  references/{n}" for n in d["references"]] or ["  -"]
    lines.append(f"Approved character sheet pictures ({len(d['approved'])}):")
    lines += [f"  sheet/{n}" for n in d["approved"]] or ["  -"]
    if d.get("sheet_style") or d.get("sheet_model"):
        lines.append(f"The sheet was drawn in the art style '{d.get('sheet_style') or '-'}' with "
                     f"{pictureai.label(d['sheet_model']) if d.get('sheet_model') else '-'}.")
    lines.append("")
    if L:
        lines += ["LoRA (the picture AI's memory of this character):",
                  f"  File: {'lora/' + L['file'] if d.get('lora_included') else '(not included in this pack)'}",
                  f"  Trigger word: {L.get('trigger')}", f"  Strength: {L.get('weight', 0.85)}",
                  f"  Trained for: {pictureai.label(L.get('model', pictureai.DEFAULT))}",
                  f"  Trained on: {L.get('made', '-')}, {len(L.get('trained_on') or [])} pictures, "
                  f"{L.get('steps', '-')} steps{', Train more' if L.get('more') else ''}"]
        test = L.get("test") or []
        scores = [t["score"] for t in test if t.get("score") is not None]
        if scores:
            lines.append(f"  Test pictures: {len(test)}, average 'looks like' score {sum(scores) / len(scores):.1f}/10")
    else:
        lines.append(f"LoRA: {lora_note}")
    lines += ["", "To use it: open a project in Riffmaker, go to step 2 > Characters and click",
              "'Load a character pack' on an empty character."]
    return "\n".join(lines) + "\n"


def export(project, slot, name, looks, outfit, performs, references, with_lora=True):
    """Write <Name>.zip into PACK_DIR and return its path. The text fields are what's on screen now."""
    project = Path(project)
    c = chars.get(project, slot)
    name = (name or "").strip() or c.get("name") or f"Character {slot}"
    looks = (looks if looks is not None else c.get("looks", "")) or ""
    refs = [Path(p) for p in references if Path(p).exists()]
    appr = [Path(p) for p in c.get("approved", []) if Path(p).exists()]
    if not looks.strip() and not refs and not appr:
        raise ValueError(f"{name} has nothing to export yet: write their looks, add pictures or make a sheet.")
    L = c.get("lora") or None
    lora_file = chars.LORA_DIR / f"{L['name']}.safetensors" if L else None
    have_lora = bool(L) and lora_file.exists()
    include = with_lora and have_lora
    d = {"format": FORMAT, "riffmaker": VERSION, "exported": time.strftime("%Y-%m-%d %H:%M"),
         "name": name, "looks": looks.strip(), "outfit": (outfit or "").strip(),
         "performs": (performs or "").strip(), "keep_colour": bool(c.get("keep_colour")),
         "references": [], "approved": [], "sheet_style": c.get("sheet_style"), "sheet_model": c.get("sheet_model"),
         "ai_descriptions": _descriptions(project, [str(p) for p in refs]), "lora_included": include}
    if have_lora:
        test = [t for t in (L.get("test") or []) if Path(t["path"]).exists()]
        d["lora"] = {"file": lora_file.name, "trigger": L["trigger"], "weight": L.get("weight", 0.85),
                     "model": L.get("model", pictureai.DEFAULT), "steps": L.get("steps"), "made": L.get("made"),
                     "more": bool(L.get("more")),
                     "trained_on": [Path(p).name for p in L.get("trained_on", [])],
                     "test": [{"file": Path(t["path"]).name, "score": t.get("score"), "diff": t.get("diff", "")}
                              for t in test]}
    note = ("not trained" if not L else "the LoRA file is missing on this PC" if not have_lora
            else "left out of this pack")
    PACK_DIR.mkdir(exist_ok=True)
    out = PACK_DIR / f"{_safe(name)}.zip"
    tmp = out.with_suffix(".zip.part")
    used = set()

    def arc(folder, p):  # unique names inside the zip
        n = p.name
        while f"{folder}/{n}" in used:
            n = f"{p.stem}_{len(used)}{p.suffix}"
        used.add(f"{folder}/{n}")
        return n
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in refs:
            n = arc("references", p)
            if p.name in d["ai_descriptions"] and n != p.name:
                d["ai_descriptions"][n] = d["ai_descriptions"].pop(p.name)
            d["references"].append(n)
            z.write(p, f"references/{n}")
        for p in appr:
            n = arc("sheet", p)
            d["approved"].append(n)
            z.write(p, f"sheet/{n}")
        if have_lora:
            for t in d["lora"]["test"]:
                z.write([x["path"] for x in L["test"] if Path(x["path"]).name == t["file"]][0],
                        f"test/{t['file']}")
        if include:
            z.write(lora_file, f"lora/{lora_file.name}", compress_type=zipfile.ZIP_STORED)
        z.writestr("character.json", json.dumps(d, indent=1))
        z.writestr("character.txt", _text(d, note))
    tmp.replace(out)
    return out


def read(pack):
    """character.json of a pack (raises ValueError when it isn't a character pack)."""
    try:
        with zipfile.ZipFile(pack) as z:
            d = json.loads(z.read("character.json"))
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError, OSError):
        raise ValueError("That file isn't a Riffmaker character pack.")
    if not isinstance(d, dict) or "name" not in d or d.get("format", 0) > FORMAT:
        raise ValueError("That character pack was made by a newer Riffmaker: update Riffmaker first.")
    return d


def slot_busy(project, slot):
    """A character tab that already has a sheet or a LoRA isn't overwritten by an import."""
    c = chars.get(project, slot)
    return bool(c.get("sheet") or c.get("approved") or c.get("lora"))


def _member(z, folder, name):
    """Copy-safe name of a file inside the pack (no folders, no '..')."""
    n = Path(str(name)).name
    if not n or n.startswith(".") or f"{folder}/{n}" not in z.namelist():
        return None
    return n


def import_pack(project, slot, pack):
    """Put the pack's character into this project's character tab `slot`. Returns (character dict,
    reference picture paths, notes for the user)."""
    project = Path(project)
    d = read(pack)
    if slot_busy(project, slot):
        raise ValueError(f"Character {slot} already has a character sheet. Load the pack into an empty "
                         f"character tab (or remove that character's sheet with Clean up first).")
    notes = []
    cdir = project / "characters" / str(slot)
    rdir = project / "refs" / f"character_{slot}"
    cdir.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(pack) as z:
        def take(folder, name, dest_dir):
            n = _member(z, folder, name)
            if not n or Path(n).suffix.lower() not in PIC_TYPES | {".safetensors"}:
                return None
            dst = dest_dir / n
            with z.open(f"{folder}/{n}") as src, open(dst, "wb") as f:
                shutil.copyfileobj(src, f)
            return dst
        refs = [str(p) for p in (take("references", n, rdir) for n in d.get("references", [])) if p]
        appr = [str(p) for p in (take("sheet", n, cdir) for n in d.get("approved", [])) if p]
        c = {"name": d["name"], "looks": d.get("looks", ""), "outfit": d.get("outfit", ""),
             "performs": d.get("performs", ""), "sheet": list(appr), "approved": list(appr),
             "sheet_style": d.get("sheet_style"), "sheet_model": d.get("sheet_model"), "lora": None,
             "from_pack": Path(pack).name, "keep_colour": bool(d.get("keep_colour"))}
        L = d.get("lora")
        if L and d.get("lora_included") and _member(z, "lora", L.get("file")):
            new_name = lora._names(project, slot)[0]  # this project's own copy: Clean up deletes only that one
            chars.LORA_DIR.mkdir(exist_ok=True)
            with z.open(f"lora/{_member(z, 'lora', L['file'])}") as src, \
                    open(chars.LORA_DIR / f"{new_name}.safetensors", "wb") as f:
                shutil.copyfileobj(src, f)
            by_name = {Path(p).name: p for p in appr}
            test = []
            for t in L.get("test") or []:
                p = take("test", t.get("file"), cdir)
                if p:
                    test.append({"path": str(p), "score": t.get("score"), "diff": t.get("diff", "")})
            c["lora"] = {"name": new_name, "trigger": L["trigger"], "weight": L.get("weight", 0.85),
                         "steps": L.get("steps"), "made": L.get("made"), "model": L.get("model", pictureai.DEFAULT),
                         "more": bool(L.get("more")), "outdated": False, "test": test,
                         "trained_on": [by_name[n] for n in L.get("trained_on", []) if n in by_name]}
            c["lora"]["trained_on"] = c["lora"]["trained_on"] or list(appr)
        elif L:
            notes.append("This pack has no LoRA file in it: tick the sheet pictures and train one if you want it.")
    # the story AI's descriptions of the reference pictures, so it doesn't have to look at them again
    desc = d.get("ai_descriptions") or {}
    if desc:
        p = project / "ref_descriptions.json"
        cache = json.loads(p.read_text()) if p.exists() else {}
        for r in refs:
            if Path(r).name in desc:
                cache[f"character|{r}"] = desc[Path(r).name]
        p.write_text(json.dumps(cache, indent=1))
    data = chars.load(project)
    data[str(slot)] = c
    chars.save(project, data)
    return c, refs, notes
