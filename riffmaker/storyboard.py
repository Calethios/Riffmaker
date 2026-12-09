"""Stage 2: idea + reference art -> storyboard (one AI picture prompt per shot) -> pictures.

Saved in <project>/storyboard.json so everything can be resumed, edited and re-rendered.
"""
import json
import re
import random
import threading
from pathlib import Path

from PIL import Image

from . import characters as chars
from . import forge, llm, planner, stopper

GPU_LOCK = threading.Lock()  # only one big GPU job at a time

PREVIEW_SIZE = (1344, 768)   # 16:9-ish SDXL size; finals reuse the same seed + hires
TALL_SIZE = (768, 1344)

KINDS = ("character", "background", "mood", "style")

# Art style toggle. None = the look comes from the user's style/mood reference pictures (as before).
# A preset replaces those: its words go into every prompt and the style pictures stop steering.
FROM_REFS = "From my reference pictures"
ART_STYLES = {
    FROM_REFS: None,
    "Dark oil painting": "dark fantasy oil painting, visible heavy brushstrokes, chiaroscuro, muted earthy palette, "
                         "classical old master painting",
    "70s fantasy album cover": "1970s fantasy album cover art, airbrushed painting, rich saturated colors, "
                               "glowing sky, retro sword and sorcery illustration",
    "Black & white engraving": "black and white engraving, intricate cross-hatching, 19th century book illustration, "
                               "etching, ink on paper, monochrome",
    "Graphic novel": "dark graphic novel art, bold ink outlines, heavy black shadows, flat muted colors, "
                     "comic book illustration",
    "Cinematic photo": "cinematic film still, photorealistic, 35mm film photo, dramatic lighting, "
                       "shallow depth of field, film grain",
    "Black & white horror film": "black and white horror film still, photorealistic, cinematic, high contrast, "
                                 "deep shadows, dim cold light, grimy decayed details, heavy film grain, "
                                 "1970s gothic horror cinematography, sharp focus",
    "Dark anime": "dark fantasy anime illustration, cel shading, detailed painted background, dramatic anime film still",
    "Medieval manuscript": "medieval illuminated manuscript painting, flat perspective, gold leaf details, "
                           "tempera on parchment, gothic art",
}


def art_style_text(sb):
    return ART_STYLES.get(sb.get("art_style") or FROM_REFS)


MONO_STYLES = {"Black & white engraving", "Black & white horror film"}


def is_mono(art_style):
    """Black & white art styles: pictures are made grey (colour sneaks in through LoRAs and reference
    pictures drawn in colour)."""
    return art_style in MONO_STYLES


# ---------------- grey world / colour characters / change over time ----------------
# shot["world"]: how the world of this shot looks. shot["change_to"]: what the picture turns into during the shot
# (a "change over time" shot), shot["change_world"]: the look after the change.
WORLDS = {"style": "As the art style", "grey": "Grey world (only 'keep in colour' characters in colour)",
          "colour": "Full colour"}
AFTER_WORLDS = {"same": "Same as before the change", "colour": "Full colour",
                "grey": "Grey world (only 'keep in colour' characters in colour)"}
CHANGE_DENOISE = 0.6   # how much the "after" picture may differ from the "before" picture (same layout)
CHANGE_KEYS = ("change_preview", "change_image", "change_image_tall")


def colour_words(words):
    """Art style words without the black & white part (for pictures drawn in colour and made grey afterwards)."""
    w = re.sub(r"\bblack and white\s*", "", words or "", flags=re.IGNORECASE)
    w = re.sub(r",?\s*\bmonochrome\b", "", w, flags=re.IGNORECASE)
    return w.strip(" ,")


def world_grey(sb, sh, after=False):
    w = sh.get("world") or "style"
    if after and (sh.get("change_world") or "same") != "same":
        w = sh["change_world"]
    return w == "grey" or (w == "style" and is_mono(sb.get("art_style")))


def colour_chars(sb, sh):
    """Characters with "keep in colour" ticked that are in this shot."""
    p = (sh.get("prompt") or "").lower()
    return [c for c in sb["refs"].get("characters", []) if c.get("keep_colour") and c.get("name")
            and (c["name"] in (sh.get("characters") or []) or c["name"].lower() in p)]


def has_change(sh):
    return bool((sh.get("change_to") or "").strip())


def draw_mono(sb, sh):
    """Draw the picture grey right away (black & white words, grey references, grey result). Pictures with a
    'keep in colour' character, and change-over-time shots, are drawn in colour and made grey afterwards."""
    return world_grey(sb, sh) and not colour_chars(sb, sh) and not has_change(sh)


def _colour_pics(c):
    return (c.get("approved") or [])[:4] + (c.get("images") or [])[:2]


def _colour_refs(sb, sh):
    from . import colourkey
    return [colourkey.ref_hist(_colour_pics(c)) for c in colour_chars(sb, sh)]


def sync_keep_colour(project, sb):
    """Copy the 'keep in colour' ticks (step 2, saved in characters.json) into the storyboard."""
    changed = False
    for c in sb["refs"].get("characters", []):
        keep = bool(chars.get(project, c["slot"]).get("keep_colour")) if c.get("slot") else False
        if bool(c.get("keep_colour")) != keep:
            c["keep_colour"] = keep
            changed = True
    return changed


def key_clips(sb, shots, progress=None):
    """Moving clips of grey-world shots with a 'keep in colour' character: everything but that character turned
    grey, frame by frame (made once, kept next to the clip). Changes the given shot dicts (the render copies).
    Returns how many keyed clips were made now."""
    from . import colourkey
    if not colourkey.available():
        return 0
    jobs = [(s, k) for s in shots if world_grey(sb, s) and colour_chars(sb, s)
            for k in ("clip", "clip_tall", "clip_hq", "clip_tall_hq") if s.get(k) and Path(s[k]).exists()]
    made = 0
    for n, (s, k) in enumerate(jobs):
        pics = [p for c in colour_chars(sb, s) for p in _colour_pics(c)]
        dst = colourkey.keyed_name(s[k], pics)
        if not dst.exists():
            if progress:
                if made == 0 and hasattr(progress, "stage"):
                    progress.stage("Keeping the colour characters in colour (moving clips)")
                progress(n / len(jobs), desc=f"Moving clip {n + 1}/{len(jobs)}: keeping "
                                             f"{', '.join(c['name'] for c in colour_chars(sb, s))} in colour")
            colourkey.key_clip(s[k], dst, _colour_refs(sb, s), only_one_listed=len(s.get("characters") or []) <= 1,
                               should_stop=stopper.check)
            made += 1
        s[k] = str(dst)
    return made


def finish_colour(sb, sh, img, after=False):
    """The picture as this shot's world looks: grey (except 'keep in colour' characters) or in colour.
    Returns (picture, note) — note says when a colour character wasn't found."""
    if not world_grey(sb, sh, after):
        return img, ""
    keep = colour_chars(sb, sh)
    from . import colourkey
    if not keep or not colourkey.available():
        return forge.to_mono(img), ""
    out, found = colourkey.key_picture(img, _colour_refs(sb, sh),
                                       only_one_listed=len(sh.get("characters") or []) <= 1)
    return out, "" if found else f"{', '.join(c['name'] for c in keep)} not found: all grey"


# ---------------- storage ----------------
def path(project):
    return Path(project) / "storyboard.json"


def load(project):
    p = path(project)
    return json.loads(p.read_text()) if p.exists() else None


def save(project, sb):
    path(project).write_text(json.dumps(sb, indent=1))


# ---------------- references ----------------
def describe_refs(project, refs, progress=None):
    """refs = {"characters":[{"name","images","notes"}], "background":{"images","notes"}, "mood":{...}, "style":{...}}
    Adds AI 'descriptions' next to the user's notes. Cached per image."""
    cache_p = Path(project) / "ref_descriptions.json"
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    jobs = []
    for c in refs["characters"]:
        jobs += [("character", img) for img in c["images"]]
    for kind in ("background", "mood", "style"):
        jobs += [(kind, img) for img in refs[kind]["images"]]
    todo = [(k, i) for k, i in jobs if f"{k}|{i}" not in cache]
    if todo:
        # the story AI needs the graphics card: wait for a LoRA training or other picture work to finish first
        if progress and GPU_LOCK.locked():
            progress(0, desc="Waiting for the graphics card (a LoRA training or other drawing is running)")
        with GPU_LOCK:
            llm.start()
            forge.make_room()
            for n, (kind, img) in enumerate(todo):
                stopper.check()
                if progress:
                    progress(n / max(len(todo), 1), desc=f"Looking at your {kind} reference {n + 1}/{len(todo)}")
                cache[f"{kind}|{img}"] = llm.describe(img, kind)
                cache_p.write_text(json.dumps(cache, indent=1))
    for c in refs["characters"]:
        c["descriptions"] = [cache[f"character|{i}"] for i in c["images"]]
    for kind in ("background", "mood", "style"):
        refs[kind]["descriptions"] = [cache[f"{kind}|{i}"] for i in refs[kind]["images"]]
    return refs


def _char_text(c):
    parts = [c.get("notes", "").strip()] + c.get("descriptions", [])[:1]
    return ", ".join(p for p in parts if p)


def _group_text(refs, kind, limit=2):
    g = refs[kind]
    parts = [g.get("notes", "").strip()] + g.get("descriptions", [])[:limit]
    return "; ".join(p for p in parts if p)


# ---------------- writing the storyboard ----------------
OUTLINE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "visual_style": {"type": "string"},
        "sections": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "section": {"type": "integer"},
                "scene": {"type": "string"},
                "key_image": {"type": "string"},
                "location": {"type": "string"},
                "characters": {"type": "array", "items": {"type": "string"}},
                "motif": {"type": "string"},
            },
            "required": ["section", "scene", "key_image", "location", "characters", "motif"]}},
        "motifs": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "visual_style", "sections", "motifs"],
}

SYSTEM_BASE = ("You are a music video director for epic heavy metal and doom metal. You plan videos shot by shot "
               "so they follow the music: quiet passages get slow, wide, atmospheric images; heavy riffs get "
               "dramatic, dynamic, close, powerful images. You keep characters, places and style consistent, "
               "and you tell a clear visual story from start to end.")
# the user's rule (2026-12-08): the video shows only who the band asked for
NO_INVENTED = ("STRICT RULE: show ONLY the people, creatures and groups that the band's idea, story plan or "
               "character list mention. NEVER invent new characters. NEVER show a band, musicians, singers, "
               "instruments, amplifiers, microphones or a stage unless the band's idea or a character's PERFORMS "
               "line mentions them. Heavy parts of the song are told with the story's own characters and "
               "places: more drama, closer framing, more action, not a band.")
SAFE_RULE = " Keep everything suitable for YouTube (no nudity, no gore close-ups)."


def system_prompt():
    """The story AI's instructions; the YouTube rule only for projects with 'YouTube-safe pictures' ticked."""
    return SYSTEM_BASE + " " + NO_INVENTED + (SAFE_RULE if forge.SAFE else "")


def set_safety(project):
    """Use the project's 'YouTube-safe pictures' choice for the story AI and the picture AI."""
    from . import pictureai
    forge.SAFE = pictureai.youtube_safe(project)


def _fmt(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def _song_table(analysis, shots):
    rows = []
    for i, s in enumerate(analysis["sections"]):
        n = sum(1 for sh in shots if sh["section"] == i)
        rows.append(f"Section {i}: {_fmt(s['start'])}-{_fmt(s['end'])}, part {s['label']}, "
                    f"{s['energy']} energy, {n} shots")
    return "\n".join(rows)


def _refs_text(refs):
    lines = []
    for c in refs["characters"]:
        lines.append(f"- Character \"{c['name']}\": {_char_text(c) or 'no description'}"
                     + (f". PERFORMS IN THE VIDEO: {c['performs']}" if c.get("performs") else ""))
    for kind in ("background", "mood", "style"):
        t = _group_text(refs, kind)
        if t:
            lines.append(f"- {kind.capitalize()} reference: {t}")
    return "\n".join(lines) or "- none given"


def write_outline(analysis, shots, idea, refs, lyrics=None, art_style=None):
    user = (f"VIDEO IDEA from the band:\n{idea}\n\nREFERENCE ART (descriptions):\n{_refs_text(refs)}\n\n"
            f"SONG STRUCTURE ({_fmt(analysis['duration'])}, {analysis['tempo']:.0f} BPM). Parts with the same "
            f"letter sound alike and should feel visually related:\n{_song_table(analysis, shots)}\n\n")
    if lyrics:
        user += f"LYRICS, per section (let each section's imagery follow what is sung in it):\n{lyrics}\n\n"
    user += ("Write the outline: one entry per section, in order, with what happens (scene), the one strongest "
             "picture of that section (key_image, described visually), where (location), which named characters "
             "appear (use only the character names above, or an empty list), and its recurring motif (or empty). "
             "motifs = 1-3 recurring images that return like a chorus; sections with the same part letter reuse "
             "their motif so repeats feel familiar (a visual rhyme). "
             "Build the story so the biggest visual moments land on the heaviest sections. "
             "visual_style = one line of image-generator style keywords combining the style and mood references.")
    if art_style:
        user += f" The band chose this art style, so visual_style must fit it: {art_style}."
    if any(c.get("performs") for c in refs["characters"]):
        user += (" Characters marked PERFORMS are the band in this video: plan sections where they perform "
                 "(especially heavy parts and sung parts), mixed with the story.")
    user += " " + NO_INVENTED
    out = llm.chat(system_prompt(), user, schema=OUTLINE_SCHEMA, temperature=0.8)
    by_idx = {s["section"]: s for s in out.get("sections", [])}
    fixed = []
    for i, _ in enumerate(analysis["sections"]):
        s = by_idx.get(i) or (out["sections"][i] if i < len(out.get("sections", [])) else None)
        fixed.append(s or {"section": i, "scene": "", "key_image": "", "location": "", "characters": [],
                           "motif": ""})
        fixed[-1]["section"] = i
    out["sections"] = fixed
    return out


FLOW_DENOISE = 0.65  # flowing scenes: the next picture is drawn over the previous one (same place and light)
FLOW_RULE = ("FLOWING SCENES: this video is told in continuous scenes, not loose shots. A scene is one place, one "
             "light and one continuous action told over several shots, like one camera that keeps rolling (e.g. "
             "she pushes open the church door -> walks down the aisle -> stops at the altar -> looks up). "
             "flows_into_next: true when the NEXT shot continues the SAME scene (same place, same light, same "
             "people, the action carries on, the camera moves on without a cut); false when the next shot jumps "
             "to another place, time or scene. Scenes of 2-6 shots; the last shot of this section: false. Inside a "
             "scene keep the place, light and people the same in every prompt and let the camera move closer or "
             "around instead of jumping; the motion of a flowing shot leads towards what the next shot shows.")


def _flow_fields(ws, flowing):
    """flow per written shot: only in flowing scenes, never out of a section's last shot."""
    return [bool(flowing and w.get("flows_into_next") and k < len(ws) - 1) for k, w in enumerate(ws)]


def _shots_schema(n, flowing=False):
    extra = {"flows_into_next": {"type": "boolean"}} if flowing else {}
    return {
        "type": "object",
        "properties": {"shots": {"type": "array", "minItems": n, "maxItems": n, "items": {
            "type": "object",
            "properties": {
                "description": {"type": "string"},
                "prompt": {"type": "string"},
                "motion": {"type": "string"},
                "characters": {"type": "array", "items": {"type": "string"}},
                "change_to": {"type": "string"},
                "after_colour": {"type": "string", "enum": ["same", "colour", "grey"]},
                **extra,
            },
            "required": ["description", "prompt", "motion", "characters", "change_to", "after_colour",
                         *extra]}}},
        "required": ["shots"],
    }


def _repeat_note(analysis, outline, sec_idx):
    """Repeating parts (same part letter, e.g. every chorus) echo the look of their first appearance."""
    label = analysis["sections"][sec_idx]["label"]
    for j in range(sec_idx):
        if analysis["sections"][j]["label"] == label:
            first = outline["sections"][j]
            what = first.get("key_image") or first.get("scene", "")
            return (f"This part REPEATS the music of section {j + 1}: echo its look so the repeat feels "
                    f"familiar (same kind of framing and motif), but move the story on. Section {j + 1} showed: "
                    f"{what}\n")
    return ""


def write_section_shots(analysis, outline, sec_idx, sec_shots, refs, notes="", lyrics=None, flowing=False):
    sec = analysis["sections"][sec_idx]
    o = outline["sections"][sec_idx]
    prev_scene = outline["sections"][sec_idx - 1]["scene"] if sec_idx > 0 else "(video starts here)"
    next_scene = outline["sections"][sec_idx + 1]["scene"] if sec_idx + 1 < len(outline["sections"]) else "(video ends)"
    shot_lines = "\n".join(
        f"Shot {k + 1}: {sh['end'] - sh['start']:.1f} s, intensity {sh['intensity']:.1f}"
        for k, sh in enumerate(sec_shots))
    names = ", ".join(c["name"] + (f" (performs: {c['performs']})" if c.get("performs") else "")
                      for c in refs["characters"]) or "none"
    user = (f"VIDEO: {outline.get('title', '')}\nSTYLE: {outline.get('visual_style', '')}\n"
            + (f"WHOLE STORY: {outline['story']}\n" if outline.get("story") else "")
            + f"CHARACTERS AVAILABLE: {names}\n\n"
            f"Previous section: {prev_scene}\nTHIS SECTION ({sec['energy']} energy, part {sec['label']}): "
            f"{o['scene']}\nLocation: {o['location']}\n"
            + (f"KEY IMAGE of this section (make its most intense shot exactly this picture): {o['key_image']}\n"
               if o.get("key_image") else "")
            + (f"RECURRING MOTIF to show in at least one shot: {o['motif']}\n" if o.get("motif") else "")
            + _repeat_note(analysis, outline, sec_idx)
            + f"Next section: {next_scene}\n\n"
            f"Write exactly {len(sec_shots)} shots for this section:\n{shot_lines}\n\n")
    if outline.get("avoid"):
        user += f"NEVER SHOW: {outline['avoid']}\n\n"
    if lyrics:
        user += f"Lyrics sung during this section:\n{lyrics}\n\n"
    if notes:
        user += f"THE BAND'S NOTES FOR THIS SECTION (follow them):\n{notes}\n\n"
    user += ("For each shot:\n"
             "- description: one short plain-English sentence for the band to read.\n"
             "- prompt: comma-separated keywords for an image generator: shot type (extreme wide shot, "
             "wide shot, medium shot, close-up, low angle...), subject and action, setting details, lighting. "
             "Start with the MAIN SUBJECT of the picture. Refer to the named characters only by their name; "
             "their looks and outfit are added automatically and must stay the same in every shot, so NEVER "
             "describe their clothes, armor, hair or face. Any other creature, monster or person must be described "
             "explicitly and visually (e.g. 'colossal stone giant with glowing red eyes'), and if it is the "
             "focus of the shot, put it first; but only people and creatures the idea or story mentions. "
             "Do not include style words (added automatically). 15-35 words.\n"
             "- motion: one sentence for an AI video model saying how the PEOPLE and CREATURES in the picture "
             "move. NATURAL, REALISTIC movement is the default: the way a real person would move in that "
             "moment (breathing, a slow head turn, a step forward, blinking, a hand tightening on a staff, "
             "hair and cloth stirring in the wind). Big movement ONLY when the shot itself is about an action "
             "(fighting, running, playing an instrument, singing, headbanging): then show that action clearly. "
             "Then the moving elements (fire, smoke, hair, cloth, debris) and the camera. "
             "e.g. 'The knight slowly lifts his head and looks toward the horizon, cloak stirring, embers "
             "drifting.' Someone should move, but never in an exaggerated, jerky or unnatural way. "
             "Use plain descriptions, not character names. 15-30 words.\n"
             "- characters: names of characters visible in that shot, EXACTLY as written in the character list.\n"
             "- change_to: ONLY when the story says something in the picture transforms during this shot (a "
             "burning tree stops burning and grows leaves and blossoms, dead land turns green, a statue crumbles, "
             "day turns to night): the same picture AFTER the change, as image-generator keywords with the same "
             "framing and the same subject (15-35 words). Otherwise an empty string. Use it rarely, only for "
             "real transformations.\n"
             "- after_colour: for a change_to shot: 'colour' when the change brings colour or life back into a "
             "grey or dead world, 'grey' when colour drains away, else 'same'. 'same' for all other shots.\n"
             "Characters marked PERFORMS must be shown performing in many shots, especially in heavy parts "
             "and while lyrics are sung: put the performance with its instrument or microphone in the prompt "
             "(e.g. 'medium shot, Aldric playing a flying-V electric guitar on a cliff') and in the motion. "
             "Vary the framing between shots. Higher intensity = closer, more dramatic, more motion.")
    if flowing:
        user += "\n- " + FLOW_RULE
    user += " " + NO_INVENTED
    out = llm.chat(system_prompt(), user, schema=_shots_schema(len(sec_shots), flowing), temperature=0.85)
    got = out.get("shots", [])
    while len(got) < len(sec_shots):
        got.append(dict(got[-1]) if got else {"description": o["scene"], "prompt": o["scene"], "characters": []})
    got = got[:len(sec_shots)]
    try:
        strip_looks(got, refs)
    except Exception:
        pass  # the clean-up is extra: the shots are fine without it
    return got


CLEAN_SCHEMA = {"type": "object", "properties": {"prompts": {"type": "array", "items": {"type": "string"}}},
                "required": ["prompts"]}


def strip_looks(shots, refs):
    """Strict character descriptions: the story AI sometimes still describes a named character in a shot
    ("Aldric's long white hair"), which fights the fixed description and makes them look different. A second,
    careful pass removes those words from the picture instructions (everything else stays)."""
    names = [c["name"] for c in refs.get("characters", []) if c.get("name")]
    idx = [i for i, sh in enumerate(shots) if any(n.lower() in sh.get("prompt", "").lower() for n in names)]
    if not idx:
        return
    listing = "\n".join(f"{k + 1}. {shots[i]['prompt']}" for k, i in enumerate(idx))
    user = (f"Named characters: {', '.join(names)}. Their looks and clothes are added automatically and must "
            f"not be described here.\nFor each picture instruction below, remove ONLY the words that describe "
            f"how a NAMED character looks: face, hair, beard, age, body, skin, eyes, clothes, armor, colours of "
            f"their clothes. Keep the name, what they do, their pose, what they hold or play, the camera, the "
            f"place, the light, other people and creatures exactly as written. If nothing needs removing, "
            f"return the instruction unchanged.\n{listing}\n\nReturn the {len(idx)} instructions in order.")
    out = llm.chat("You edit image-generator prompts precisely and change nothing else.", user,
                   schema=CLEAN_SCHEMA, temperature=0.1)
    new = out.get("prompts") or []
    if len(new) != len(idx):
        return
    for i, p in zip(idx, new):
        old = shots[i]["prompt"]
        p = (p or "").strip().strip(",")
        # keep the edit only if it really is the same instruction minus some words
        if p and len(p) >= 0.5 * len(old) and all(n.lower() in p.lower() for n in names if n.lower() in old.lower()):
            shots[i]["prompt"] = p


def _section_lyrics(analysis, lyric_lines, i):
    sec = analysis["sections"][i]
    return "\n".join(l["text"] for l in (lyric_lines or []) if l["start"] < sec["end"] and l["end"] > sec["start"])


def _all_lyrics(analysis, lyric_lines):
    if not lyric_lines:
        return None
    out = []
    for i, _ in enumerate(analysis["sections"]):
        t = _section_lyrics(analysis, lyric_lines, i)
        out.append(f"[Section {i}]\n{t if t else '(instrumental)'}")
    return "\n".join(out)


def write_storyboard(project, analysis, idea, refs, pace=1.0, lyric_lines=None, progress=None,
                     art_style=FROM_REFS, outline=None, on_stage=None):
    """outline: the story plan from the interview (else the AI writes the outline itself).
    on_stage(label): called when the job moves on (status panel)."""
    set_safety(project)
    from . import pictureai
    flowing = pictureai.flowing(project)
    with GPU_LOCK:
        llm.start()
        forge.make_room()
        if progress:
            progress(0.02, desc="Planning shots on the music")
        shots = planner.plan_shots(analysis, pace=pace)
        if outline is None:
            if on_stage:
                on_stage("Writing the story outline")
            if progress:
                progress(0.05, desc="Writing the story outline")
            outline = write_outline(analysis, shots, idea, refs, _all_lyrics(analysis, lyric_lines),
                                    art_style=ART_STYLES.get(art_style))
        if on_stage:
            on_stage("Writing the shots")
        n_sec = len(analysis["sections"])
        for i in range(n_sec):
            if progress:
                progress(i / n_sec, desc=f"Writing shots for part {i + 1}/{n_sec}")
            sec_shots = [s for s in shots if s["section"] == i]
            if not sec_shots:
                continue
            stopper.check()
            sec_lyr = _section_lyrics(analysis, lyric_lines, i) or None
            ws = write_section_shots(analysis, outline, i, sec_shots, refs, lyrics=sec_lyr, flowing=flowing)
            for sh, w, fl in zip(sec_shots, ws, _flow_fields(ws, flowing)):
                sh.update(description=w["description"], prompt=w["prompt"], characters=match_characters(w["characters"], refs),
                          motion=w.get("motion", ""), flow=fl, **_change_fields(w))
        rng = random.Random()
        for sh in shots:
            sh["seed"] = rng.randint(1, 2**31 - 1)
            sh["preview"] = sh["image"] = sh["image_tall"] = sh["clip"] = sh["clip_tall"] = None
        sb = {"idea": idea, "refs": refs, "pace": pace, "outline": outline, "shots": shots,
              "used_lyrics": bool(lyric_lines), "art_style": art_style}
        save(project, sb)
        llm.unload()
        return sb


def _change_fields(w):
    """change_to / change_world from the shot writer (a transformation during the shot, or nothing)."""
    change = (w.get("change_to") or "").strip()
    after = w.get("after_colour") if w.get("after_colour") in AFTER_WORLDS else "same"
    return {"change_to": change if len(change) > 8 else "", "change_world": after if change else "same"}


def match_characters(names, refs):
    """The story AI sometimes shortens or changes a name ("Knight" for "Old knight"). Map every name to the
    user's character it means, so the shot gets that character's sheet pictures, outfit and LoRA."""
    known = [c["name"] for c in refs.get("characters", []) if c.get("name")]
    out = []
    for n in names or []:
        low = (n or "").strip().lower()
        hit = next((k for k in known if k.lower() == low), None)
        if not hit and low:
            words = set(re.findall(r"[a-z]+", low)) - {"the", "a", "an", "old", "young", "of"}
            cands = [k for k in known if low in k.lower() or k.lower() in low
                     or words & (set(re.findall(r"[a-z]+", k.lower())) - {"the", "a", "an", "of"})]
            if len(cands) == 1:
                hit = cands[0]
        name = hit or n
        if name and name not in out:
            out.append(name)
    return out


def rewrite_section(project, analysis, sb, sec_idx, notes, lyric_lines=None, progress=None):
    set_safety(project)
    with GPU_LOCK:
        llm.start()
        forge.make_room()
        if progress:
            progress(0.1, desc=f"Rewriting section {sec_idx + 1}")
        sec_shots = [s for s in sb["shots"] if s["section"] == sec_idx]
        from . import pictureai
        flowing = pictureai.flowing(project)
        new = write_section_shots(analysis, sb["outline"], sec_idx, sec_shots, sb["refs"], notes=notes,
                                  lyrics=_section_lyrics(analysis, lyric_lines, sec_idx) or None, flowing=flowing)
        rng = random.Random()
        for sh, w, fl in zip(sec_shots, new, _flow_fields(new, flowing)):
            sh["flow"] = fl
            sh.update(description=w["description"], prompt=w["prompt"], characters=match_characters(w["characters"], sb["refs"]),
                      motion=w.get("motion", ""), seed=rng.randint(1, 2**31 - 1), preview=None, image=None,
                      image_tall=None, clip=None, clip_tall=None, **_change_fields(w))
            _drop_change_pictures(sh)
        save(project, sb)
        llm.unload()
        return [s["id"] for s in sec_shots]


# ---------------- prompts + references for a shot ----------------
PERFORM_WORDS = ("guitar", "bass", "drum", "microphone", " mic", "sing", "scream", "growl", "perform", "shred",
                 "keyboard", "dance", "dancing", "instrument", "headbang", "stage")


def is_performing(shot):
    t = f" {shot.get('prompt', '')} {shot.get('motion', '')} {shot.get('description', '')}".lower()
    return any(w in t for w in PERFORM_WORDS)


def full_prompt(sb, shot, mono=None, after=False):
    """Action first (the image AI listens most to the start of a prompt), then looks, mood, style.
    The image AI doesn't know names, so names become a short label like 'old knight'.
    mono: drawn grey right away (default: draw_mono). after: the prompt of the picture after the change."""
    if mono is None:
        mono = draw_mono(sb, shot)
    if after:
        shot = dict(shot, prompt=shot.get("change_to") or shot.get("prompt", ""))
    refs = sb["refs"]
    text = shot.get("prompt", "")
    extras = []
    perform = []
    loras = []
    for c in refs["characters"]:
        name, look = c["name"], _char_text(c)
        if not name:
            continue
        # the band's Looks text is the character's fixed description: used word for word, every time
        own_looks = c.get("notes", "").strip()
        short = own_looks or ", ".join(look.split(",")[:3]) or "a figure"
        lora = c.get("lora")
        if lora:  # the character's own trained LoRA: its trigger word calls up exactly that person
            short = f"{lora['trigger']} {short}"
        named = name.lower() in text.lower()
        # one pass: the label may contain the name itself (name "priest", looks "a priest that ...")
        text = re.sub(re.escape(name), lambda m: short, text, flags=re.IGNORECASE)
        if not (named or name in shot.get("characters", [])):
            continue
        if not named:  # in the shot but the prompt doesn't say who: the full description goes in anyway
            extras.append(f"({short}:1.1)")
        if lora:
            loras.append(f"<lora:{lora['name']}:{lora.get('weight', 0.85)}>")
        if c.get("performs") and is_performing(shot):
            # the image AI drops instruments easily: put the performance first, with extra weight
            perform.append(f"({short} {c['performs']}:1.35)")
        outfit = (c.get("outfit") or "").strip()
        if outfit:  # fixed outfit from the character sheet: the same words in every shot
            extras.append(f"({outfit}:1.15)")
        desc = "" if own_looks else (c.get("descriptions") or [""])[0]
        if desc:  # no Looks written: a compact AI description of their picture (fewer items when performing)
            n_items = (3 if outfit else 6) if perform else (5 if outfit else 10)
            extras.append(", ".join(p.strip() for p in desc.split(",")[:n_items]))
    text = ", ".join(perform + [text]) if perform else text
    preset = art_style_text(sb)
    if preset:  # art style toggle: the preset decides the look (mood notes still set the atmosphere)
        mood = refs["mood"].get("notes", "").strip()
        if not mono:  # drawn in colour (made grey afterwards where needed): no black & white words
            preset = colour_words(preset)
        mono = "(black and white, monochrome:1.3)" if mono else ""
        parts = [text] + extras + [mono, mood, preset, "highly detailed, cinematic composition"]
    else:
        style = sb["outline"].get("visual_style", "")
        mood = _group_text(refs, "mood", 1)
        parts = [text] + extras + ["(black and white, monochrome:1.3)" if mono else "", mood, style,
                                   "masterpiece, highly detailed, cinematic composition"]
    return ", ".join(p.strip(" ,") for p in parts + loras if p and p.strip(" ,"))


def shot_refs(sb, shot):
    """Which reference pictures steer this shot (via IP-Adapter)."""
    refs = sb["refs"]
    out = []
    preset = art_style_text(sb)
    style_imgs = [] if preset else refs["style"]["images"] + refs["mood"]["images"]
    if style_imgs:
        out.append((style_imgs[shot["id"] % len(style_imgs)], "style", 0.5))
    p = shot.get("prompt", "").lower()
    close = any(w in p for w in ("close-up", "close up", "closeup", "portrait", "medium close", "face"))
    char_refs = []
    for c in refs["characters"]:
        if not (c["name"] in shot.get("characters", []) or c["name"].lower() in p):
            continue
        light = c.get("performs") and is_performing(shot)  # lighter, so the instrument and pose survive
        appr = c.get("approved") or []
        if appr and c.get("lora"):
            # the LoRA already knows the face and outfit: only a light nudge, so poses stay free
            if close:
                char_refs.append((chars.best_face(appr), "face", 0.25 if light else 0.35))
            else:
                char_refs.append((chars.best_full_body(appr), "look", 0.2 if light else 0.25, 0.35))
        elif appr:
            # approved character sheet: face on close shots, the whole look (outfit) on all other shots
            if close:
                char_refs.append((chars.best_face(appr), "face", 0.4 if light else 0.55))
            else:
                char_refs.append((chars.best_full_body(appr), "look", 0.35 if light else 0.45, 0.25))
        elif close and c["images"]:
            # face steering only on close shots; on wide/action shots it drags every frame into a portrait.
            char_refs.append((c["images"][0], "face", 0.35 if light else 0.5))
    out = char_refs[:2] + out[:3 - min(len(char_refs), 2)]
    bg = [] if preset else refs["background"]["images"]  # background pictures also carry their art style
    if bg and not shot.get("characters") and len(out) < 3:
        out.append((bg[shot["section"] % len(bg)], "style", 0.3))
    return out


# ---------------- pictures ----------------
def _ensure_forge(progress, project=None, art_style=None):
    """Start Forge with the project's picture model loaded; returns the model title."""
    from . import pictureai
    llm.unload()
    key = pictureai.for_project(project, art_style) if project else None
    forge.SAFE = pictureai.youtube_safe(project)  # the project's "YouTube-safe pictures" choice
    model = forge.ensure_model(key, progress=progress)  # starts Forge with the project's picture AI
    forge.reload_model()
    return model


def sync_loras(project, sb):
    """Copy each character's trained LoRA (characters.json) into the storyboard, so prompts use it."""
    changed = False
    for sh in sb["shots"]:
        fixed = match_characters(sh.get("characters"), sb["refs"])
        if fixed != sh.get("characters"):
            sh["characters"] = fixed
            changed = True
    for c in sb["refs"]["characters"]:
        lora = chars.get(project, c.get("slot", 0)).get("lora") if c.get("slot") else None
        if lora and not chars.lora_ready(lora):
            lora = None
        if c.get("lora") != lora:
            c["lora"] = lora
            changed = True
        keep = bool(chars.get(project, c.get("slot", 0)).get("keep_colour")) if c.get("slot") else False
        if bool(c.get("keep_colour")) != keep:  # "keep in colour" ticked or unticked in step 2
            c["keep_colour"] = keep
            changed = True
        appr = [p for p in chars.get(project, c.get("slot", 0)).get("approved", []) if Path(p).exists()]
        if c.get("slot") and appr and appr != c.get("approved"):
            c["approved"] = appr
            changed = True
    if any(c.get("lora") for c in sb["refs"]["characters"]):
        forge.refresh_loras()
    return changed


def flow_prev(sb, sh, key):
    """Flowing scenes: the picture of the shot that flows into this one (drawn first, same place and light)."""
    shots = sb["shots"]
    i = next((k for k, s in enumerate(shots) if s is sh or s["id"] == sh["id"]), 0)
    if i == 0:
        return None
    prev = shots[i - 1]
    if not prev.get("flow") or has_change(prev) or has_change(sh):
        return None
    p = prev.get(key)
    try:
        return Image.open(p).convert("RGB") if p and Path(p).exists() else None
    except OSError:
        return None


def draw_shot(sb, sh, size, model, seed, hires=False, enhance=False, facefix=False, progress_note=None,
              prev=None):
    """One shot's picture, in its world's colours, plus the picture it changes into (change-over-time shots).
    prev = the picture of the shot that flows into this one: this one is drawn over it (same place and light).
    Returns (picture, seed, after picture or None, note)."""
    from . import facefix as ff
    mono = draw_mono(sb, sh)
    prompt = full_prompt(sb, sh, mono=mono)
    if prev is not None:
        if seed is None or seed < 0:
            seed = random.randint(1, 2**31 - 1)
        if progress_note:
            progress_note("continuing the scene from the shot before")
        small = prev if prev.size == tuple(size) else prev.resize(tuple(size), Image.LANCZOS)
        img = forge.img2img(small, prompt, seed=seed, refs=shot_refs(sb, sh), denoise=FLOW_DENOISE,
                            model_title=model, mono=mono)
        scale = 2.0 if enhance else 1.5 if hires else 1.0
        if scale > 1:  # as big as a normally drawn picture, with fresh detail
            big = (round(size[0] * scale), round(size[1] * scale))
            img = forge.img2img(img.resize(big, Image.LANCZOS), prompt, seed=seed, refs=shot_refs(sb, sh),
                                denoise=0.35, model_title=model, mono=mono)
    else:
        img, seed = forge.txt2img(prompt, *size, seed=seed, refs=shot_refs(sb, sh), hires=hires, enhance=enhance,
                                  model_title=model, mono=mono)
    if facefix:
        if progress_note:
            progress_note("fixing faces")
        img, _ = ff.fix(img, prompt, face_ref=_face_ref(sb, sh), seed=seed, model_title=model, mono=mono)
    after, note2 = None, ""
    if has_change(sh):
        if progress_note:
            progress_note("drawing the picture after the change")
        ap = full_prompt(sb, sh, mono=False, after=True)
        refs = shot_refs(sb, dict(sh, prompt=sh["change_to"]))
        small = img if img.size == tuple(size) else img.resize(tuple(size), Image.LANCZOS)
        # the change at the normal size (where the layout lives), then made big the same way as the picture
        after = forge.img2img(small, ap, seed=seed, refs=refs, denoise=CHANGE_DENOISE, model_title=model)
        if after.size != img.size:
            after = forge.img2img(after.resize(img.size, Image.LANCZOS), ap, seed=seed, refs=refs,
                                  denoise=0.35, model_title=model)
        if facefix:
            after, _ = ff.fix(after, ap, face_ref=_face_ref(sb, sh), seed=seed, model_title=model)
        after, note2 = finish_colour(sb, sh, after, after=True)
    img, note = finish_colour(sb, sh, img)
    return img, seed, after, note or note2


def _drop_change_pictures(sh, keys=CHANGE_KEYS):
    for k in keys:
        sh.pop(k, None)


def make_previews(project, sb, ids=None, new_seed=False, progress=None):
    project = Path(project)
    (project / "previews").mkdir(exist_ok=True)
    sync_loras(project, sb)
    targets = [s for s in sb["shots"] if ids is None or s["id"] in ids]
    if ids is None:
        targets = [s for s in targets if not s.get("preview")]
    from . import watchdog
    with GPU_LOCK:
        model = _ensure_forge(progress, project, sb.get("art_style"))
        for n, sh in enumerate(targets):
            stopper.check()
            if watchdog.skipped(project, "preview", sh["id"]):
                continue  # this shot got stuck again and again: skipped (marked in the morning report)
            watchdog.piece(project, "preview", sh["id"])
            if progress:
                progress(n / max(len(targets), 1), desc=f"Preview picture {n + 1}/{len(targets)}")
            if new_seed:
                sh["seed"] = random.randint(1, 2**31 - 1)
            img, seed, after, note = draw_shot(sb, sh, PREVIEW_SIZE, model, sh["seed"],
                                               prev=flow_prev(sb, sh, "preview"))
            sh["seed"] = seed
            p = project / "previews" / f"shot_{sh['id']:03d}_{seed}.jpg"
            img.thumbnail((768, 768))
            img.save(p, quality=88)
            sh["preview"] = str(p)
            # approved look changed -> finals and motion clips need redoing
            sh["image"] = sh["image_tall"] = sh["clip"] = sh["clip_tall"] = None
            for k in ("clip_hq", "clip_tall_hq", "image_hq", "image_tall_hq", "own_picture", "colour_note"):
                sh.pop(k, None)  # the old sharpened clips / flags belong to the old picture
            _drop_change_pictures(sh)
            if after is not None:
                pa = project / "previews" / f"shot_{sh['id']:03d}_{seed}_after.jpg"
                after.thumbnail((768, 768))
                after.save(pa, quality=88)
                sh["change_preview"] = str(pa)
            if note:
                sh["colour_note"] = note
            save(project, sb)
        watchdog.piece(project, None, None)
    return sb


def compare_models(project, sb, shot_id, keys, progress=None):
    """Draw one shot with each picture AI in `keys` (same prompt, same seed). Returns [(key, picture path)].
    Doesn't change the storyboard."""
    project = Path(project)
    (project / "previews").mkdir(exist_ok=True)
    sync_loras(project, sb)
    sh = sb["shots"][int(shot_id)]
    out = []
    with GPU_LOCK:
        _ensure_forge(progress, project, sb.get("art_style"))
        for n, key in enumerate(keys):
            stopper.check()
            from . import pictureai
            if progress:
                progress(n / len(keys), desc=f"Loading {pictureai.label(key)} and drawing shot {sh['id'] + 1} "
                                             f"({n + 1}/{len(keys)})")
            model = forge.ensure_model(key)
            if model != pictureai.MODELS[key]["file"]:
                continue  # Forge couldn't load it
            mono = draw_mono(sb, sh)
            img, _ = forge.txt2img(full_prompt(sb, sh, mono=mono), *PREVIEW_SIZE, seed=sh["seed"],
                                   refs=shot_refs(sb, sh), model_title=model, mono=mono)
            img, _ = finish_colour(sb, sh, img)
            p = project / "previews" / f"compare_{sh['id']:03d}_{key}.jpg"
            img.thumbnail((768, 768))
            img.save(p, quality=88)
            out.append((key, str(p)))
    return out


def restyle(project, sb, art_style, progress=None):
    """Art style toggle after the storyboard exists: same story and seeds, new look; redraws all previews."""
    sb["art_style"] = art_style
    for sh in sb["shots"]:
        if sh.get("own_picture"):  # the band's own picture stays
            continue
        sh["preview"] = sh["image"] = sh["image_tall"] = sh["clip"] = sh["clip_tall"] = None
        for k in ("clip_hq", "clip_tall_hq", "image_hq", "image_tall_hq"):
            sh.pop(k, None)
        _drop_change_pictures(sh)
    save(project, sb)
    return make_previews(project, sb, progress=progress)


def _face_ref(sb, sh):
    for c in sb["refs"]["characters"]:
        if c["name"] in sh.get("characters", []) and c.get("approved"):
            return chars.best_face(c["approved"])
    return None


def make_finals(project, sb, tall=True, progress=None, wide=True, ids=None, enhance=False, tall_ids=None,
                facefix=False):
    """Full-quality pictures: 16:9 from the approved preview seed, plus 9:16 versions.
    ids limits it to some shots; tall_ids limits only the 9:16 pictures (e.g. the shots inside the Shorts clip).
    enhance = twice the size with extra detail (pictures already enhanced are kept).
    facefix = find the faces and redraw them sharper (and more like the character)."""
    from . import facefix as ff
    from . import watchdog
    project = Path(project)
    (project / "final_pictures").mkdir(exist_ok=True)
    sync_loras(project, sb)
    shots = [s for s in sb["shots"] if ids is None or s["id"] in ids]

    def todo(s, key):
        return (not s.get(key) or (enhance and not s.get(key + "_hq"))
                or (has_change(s) and not s.get("change_" + key) and not s.get("own_picture")))
    jobs = [(s, "wide") for s in shots if todo(s, "image")] if wide else []
    if tall:
        jobs += [(s, "tall") for s in shots if todo(s, "image_tall") and (tall_ids is None or s["id"] in tall_ids)]
    if not jobs:
        return sb
    facefix = facefix and ff.available()
    with GPU_LOCK:
        model = _ensure_forge(progress, project, sb.get("art_style"))
        for n, (sh, kind) in enumerate(jobs):
            stopper.check()
            if watchdog.skipped(project, "final", sh["id"]):
                continue
            watchdog.piece(project, "final", sh["id"])
            if progress:
                progress(n / max(len(jobs), 1), desc=f"Final picture {n + 1}/{len(jobs)} ({'16:9' if kind == 'wide' else '9:16'})")
            size = PREVIEW_SIZE if kind == "wide" else TALL_SIZE
            label = f"Final picture {n + 1}/{len(jobs)}"

            def note(what, n=n, label=label):
                if progress:
                    progress(n / max(len(jobs), 1), desc=f"{label}: {what}")
            img, _, after, cnote = draw_shot(sb, sh, size, model, sh["seed"], hires=True, enhance=enhance,
                                             facefix=facefix, progress_note=note,
                                             prev=flow_prev(sb, sh, "image" if kind == "wide" else "image_tall"))
            key = "image" if kind == "wide" else "image_tall"
            # the seed in the name: shot numbers move when shots are split or removed, names must stay unique
            stem = f"shot_{sh['id']:03d}_{sh['seed']}_{kind}{'_hq' if enhance else ''}"
            p = project / "final_pictures" / f"{stem}.png"
            img.save(p)
            sh[key] = str(p)
            sh[key + "_hq"] = enhance
            sh.pop("change_" + key, None)
            if after is not None:
                pa = project / "final_pictures" / f"{stem}_after.png"
                after.save(pa)
                sh["change_" + key] = str(pa)
            if cnote:
                sh["colour_note"] = cnote
            save(project, sb)
        watchdog.piece(project, None, None)
    return sb


# ---------------- AI picture check ----------------
CHECK_SCHEMA = {"type": "object",
                "properties": {"people_visible": {"type": "integer"}, "same_person_twice": {"type": "boolean"}, "face_in_wrong_place": {"type": "boolean"},
                               "broken_body": {"type": "boolean"}, "main_subject_missing": {"type": "boolean"},
                               "text_in_picture": {"type": "boolean"},
                               "score": {"type": "integer"}, "problems": {"type": "string"}},
                "required": ["people_visible", "same_person_twice", "face_in_wrong_place", "broken_body", "main_subject_missing",
                             "text_in_picture", "score", "problems"]}
# clear mistakes: any of these makes the picture "bad" (it gets redrawn), whatever the score
CHECK_FLAGS = {"same_person_twice": "the same character appears twice",
               "face_in_wrong_place": "a face where no face belongs",
               "broken_body": "broken body or hands",
               "main_subject_missing": "the main subject is missing",
               "text_in_picture": "text in the picture"}


def check_picture(sb, sh):
    """The story AI looks at a preview: does it show what the shot should show, are the characters right,
    is anything broken? Returns (score 1-10, problems)."""
    want = [f"What should happen: {sh.get('description', '')}", f"Picture instructions: {sh.get('prompt', '')}"]
    for c in sb["refs"]["characters"]:
        if c["name"] in sh.get("characters", []):
            want.append(f"{c['name']} must look like: {c.get('notes', '')}"
                        + (f", wearing {c['outfit']}" if c.get("outfit") else ""))
    if art_style_text(sb):
        want.append(f"Art style: {art_style_text(sb)}")
    named = [c["name"] for c in sb["refs"]["characters"] if c["name"] in sh.get("characters", [])]
    if named:
        want.append("Named characters in this shot, each exactly ONCE: " + ", ".join(named)
                    + ". Any other person only if the instructions mention them.")
    user = ("Check this storyboard picture for clear mistakes.\n" + "\n".join(want) +
            "\n\nAnswer each question by looking carefully:\n"
            "- people_visible: how many people or human figures can you see (count them)?\n"
            "- same_person_twice: does the same named character appear two or more times in the picture?\n"
            "- face_in_wrong_place: is there a face on armor, clothing, a shield, a rock or anything else that "
            "is not a head?\n"
            "- broken_body: extra or missing limbs, melted face, broken hands, bodies merged together?\n"
            "- main_subject_missing: is the main subject or creature of the shot missing?\n"
            "- text_in_picture: clearly readable letters, words or a watermark logo (brush strokes, cracks "
            "and texture are NOT text)?\n"
            "Then score 1-10 how well it shows the shot (10 = exactly right). Matters of taste (lighting, how "
            "clean or worn things look, mood) don't lower the score. problems = what is clearly wrong in at "
            "most 15 words, or empty.")
    out = llm.chat("You are a careful picture checker for a music video storyboard.", user,
                   images=[sh["preview"]], schema=CHECK_SCHEMA, temperature=0.1)
    problems = " ".join(out.get("problems", "").split())
    problems = (problems[:160] + "…") if len(problems) > 160 else problems
    score = max(1, min(10, int(out.get("score", 5))))
    # (text is only reported, not a reason to redraw: the checker sometimes imagines watermarks)
    flags = [txt for k, txt in CHECK_FLAGS.items() if out.get(k) and k != "text_in_picture"]
    if named and re.search(r"\b(two|2|three|several|multiple|duplicate[sd]?) (knights|men|women|figures|copies|"
                           r"versions)\b|\bappears? twice\b|\bduplicated?\b|instead of one", problems.lower()):
        flags.insert(0, CHECK_FLAGS["same_person_twice"])
    others = re.search(r"\b(crowd|people|villagers|army|soldiers|warriors|knights|men|women|figures|band|monks|"
                       r"riders|enemies|two|three|pair|group)\b",
                       (sh.get("description", "") + " " + sh.get("prompt", "")).lower())
    if named and not others and int(out.get("people_visible") or 0) > len(named) and not flags:
        flags.append(f"{out.get('people_visible')} people instead of {len(named)}")
    if out.get("text_in_picture") and not flags:
        problems = "maybe text in the picture" + (f". {problems}" if problems else "")
    if flags:
        score = min(score, 4)
        problems = "; ".join(flags) + (f". {problems}" if problems else "")
    return score, problems


LIKE_OK = 6       # "looks like the character" score below this = redraw
LIKE_STRICT = 8   # with "keep the most alike version": also try again below this


def shot_characters(sb, sh):
    """The named characters in a shot (their refs entries)."""
    return [c for c in sb["refs"]["characters"] if c.get("name") and c["name"] in sh.get("characters", [])]


def check_likeness(sb, sh):
    """{name: [score, differences]} for every named character in the shot that has a reference."""
    out = {}
    for c in shot_characters(sb, sh):
        score, diff = chars.likeness(c, sh["preview"])
        if score is not None:
            out[c["name"]] = [score, diff]
    return out


def quality(sh):
    """One number for "how good is this version": the AI check score, or the worst likeness if lower."""
    q = (sh.get("check") or {}).get("score", 10)
    for score, _ in (sh.get("likeness") or {}).values():
        q = min(q, score)
    return q


_VERSION_KEYS = ("preview", "seed", "check", "likeness", "image", "image_tall", "clip", "clip_tall",
                 "change_preview", "change_image", "change_image_tall", "colour_note")


def check_and_fix(project, sb, ids=None, progress=None, threshold=6, rounds=1, best_of=False, only_new=False):
    """Checks the previews (ids, or all) and redraws the bad ones with a new seed (then checks those again).
    Also checks that every named character looks like their character sheet ("looks like" score).
    A redraw that turns out worse is thrown away: the better version is kept.
    best_of = keep trying (up to 3 versions) until characters clearly look like themselves.
    only_new = skip pictures that were already checked (to continue after a restart).
    Returns (number checked, number redrawn, list of shots still not good)."""
    from . import watchdog
    project = Path(project)
    like_ok = LIKE_STRICT if best_of else LIKE_OK
    rounds = max(rounds, 2) if best_of else rounds
    targets = [s["id"] for s in sb["shots"] if s.get("preview") and (ids is None or s["id"] in ids)
               and not (only_new and s.get("check")) and not s.get("own_picture")]  # never redraw own pictures
    n_checked = len(targets)
    redrawn = 0
    still_bad = []
    before = {}  # shot id -> the previous version (to go back to when the redraw is worse)
    for rnd in range(rounds + 1):
        bad = []
        with GPU_LOCK:
            # the picture checker needs ~10 GB of graphics memory: Forge's leftovers don't fit next to it
            forge.free_vram()
            forge.stop()
            llm.start()
            for n, sid in enumerate(targets):
                stopper.check()
                sh = sb["shots"][sid]
                if watchdog.skipped(project, "check", sid):
                    continue
                watchdog.piece(project, "check", sid)
                if progress:
                    progress(n / max(len(targets), 1),
                             desc=f"AI checks picture {n + 1}/{len(targets)}" + (" (after redraw)" if rnd else ""))
                score, problems = check_picture(sb, sh)
                like = check_likeness(sb, sh)
                unlike = [f"doesn't look like {name}" + (f" ({d})" if d else "")
                          for name, (sc, d) in like.items() if sc < LIKE_OK]
                if unlike:
                    problems = "; ".join(unlike) + (f". {problems}" if problems else "")
                    score = min(score, 4)
                sh["check"] = {"score": score, "problems": problems}
                sh["likeness"] = like
                old = before.get(sid)
                if old and quality(old) > quality(sh):  # the redraw is worse: keep the earlier version
                    for k in _VERSION_KEYS:
                        sh[k] = old.get(k)
                if quality(sh) < threshold or any(sc < like_ok for sc, _ in (sh.get("likeness") or {}).values()):
                    bad.append(sid)
                save(project, sb)
            watchdog.piece(project, None, None)
            llm.unload()
        if not bad or rnd == rounds:
            still_bad = [sid for sid in bad if quality(sb["shots"][sid]) < threshold]
            break
        for sid in bad:
            sh = sb["shots"][sid]
            if sid not in before or quality(sh) >= quality(before[sid]):
                before[sid] = {k: sh.get(k) for k in _VERSION_KEYS}
        make_previews(project, sb, ids=set(bad), new_seed=True, progress=progress)
        redrawn += len(bad)
        targets = bad
    return n_checked, redrawn, still_bad


# ---------- changing the shot list after the fact (post-render editing) ----------
# Where a shot sits in the song stays with the slot; what it shows moves with the content.
SLOT_KEYS = {"id", "start", "end", "section", "section_label", "energy", "intensity", "transition", "camera"}
CLIP_KEYS = ("clip", "clip_tall", "clip_hq", "clip_tall_hq")


def _renumber(sb):
    for i, s in enumerate(sb["shots"]):
        s["id"] = i


def swap_shots(sb, a, b):
    """Shots a and b trade what they show (picture, clip, prompts...); the timing stays where it was."""
    sa, sb_ = sb["shots"][a], sb["shots"][b]
    missing = object()
    for k in (set(sa) | set(sb_)) - SLOT_KEYS:
        va, vb = sa.pop(k, missing), sb_.pop(k, missing)
        if vb is not missing:
            sa[k] = vb
        if va is not missing:
            sb_[k] = va
    return sb


def remove_shot(sb, i):
    """Remove shot i; the shot before it (or after it) in the same part of the song fills its time."""
    shots = sb["shots"]
    s = shots[i]
    if i > 0 and shots[i - 1]["section"] == s["section"]:
        shots[i - 1]["end"] = s["end"]
    elif i + 1 < len(shots) and shots[i + 1]["section"] == s["section"]:
        shots[i + 1]["start"] = s["start"]
        if s.get("transition") == "fade_in":
            shots[i + 1]["transition"] = "fade_in"
    else:
        raise ValueError("This is the only shot in its part of the song, so it can't be removed "
                         "(swap it or give it another picture instead).")
    del shots[i]
    _renumber(sb)
    return sb


def split_shot(sb, i, analysis, min_len=1.5):
    """Cut shot i in two on the bar (or beat) nearest its middle. The new second half starts as a copy of the
    shot without a moving clip: give it a new version or another picture. Returns the new shot's number."""
    shots = sb["shots"]
    s = shots[i]
    lo, hi = s["start"] + min_len, s["end"] - min_len
    if hi < lo:
        raise ValueError(f"This shot is too short to split ({s['end'] - s['start']:.1f} s; each half needs "
                         f"at least {min_len:.1f} s).")
    mid = (s["start"] + s["end"]) / 2
    cuts = [t for t in analysis.get("bars", []) if lo <= t <= hi] or \
           [t for t in analysis.get("beats", []) if lo <= t <= hi] or [mid]
    cut = round(min(cuts, key=lambda t: abs(t - mid)), 3)
    new = json.loads(json.dumps(s))
    for k in CLIP_KEYS:  # a clip shows the movement of the whole old shot: not for a half
        new[k] = None
    new.pop("check", None)
    new["start"], new["transition"] = cut, "cut"
    s["end"] = cut
    shots.insert(i + 1, new)
    _renumber(sb)
    return i + 1


def use_own_picture(project, sb, i, picture):
    """Shot i shows the band's own picture (copied into the project) instead of an AI one, also in 9:16."""
    from PIL import Image
    s = sb["shots"][i]
    d = Path(project) / "previews"
    d.mkdir(exist_ok=True)
    n = 1
    while (d / f"own_{i:03d}_{n}.png").exists():
        n += 1
    dst = d / f"own_{i:03d}_{n}.png"
    with Image.open(picture) as im:
        im.convert("RGB").save(dst)
    s["preview"] = s["image"] = s["image_tall"] = str(dst)
    s["image_hq"] = s["image_tall_hq"] = True  # Final/Enhance must not draw over it
    s["own_picture"] = True
    for k in CLIP_KEYS:
        s[k] = None
    s.pop("check", None)
    s.pop("likeness", None)
    s.pop("colour_note", None)
    _drop_change_pictures(s)
    s["change_to"] = ""  # the band's own picture shows as it is
    return str(dst)
