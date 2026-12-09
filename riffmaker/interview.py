"""Story interview: before the storyboard, the story AI asks the band questions (one at a time, with
clickable suggestions) about the song's parts, big hits, lyrics and reference pictures, then writes a
STORY PLAN: one card per song part (what happens, the key image, who, a repeating motif). The band
edits the plan; the storyboard is then written from it.

Saved in <project>/story_plan.json  {"idea", "qa": [[question, answer], ...], "plan": {...}}
"""
import json
from pathlib import Path

from . import llm

MAX_QUESTIONS = 9

SYSTEM = ("You are an experienced music video director for epic heavy metal and doom metal, interviewing the "
          "band before you plan their video. You have listened to the song (you get its map: parts, timing, "
          "energy, big hits), read the lyrics and looked at their reference pictures. Ask short, concrete "
          "questions, ONE at a time, each about a specific moment of THIS song (name the part and its time), a "
          "lyric line, a character or a reference picture. Offer 3 or 4 vivid, different suggestions the band can "
          "simply click; they must fit the band's idea and pictures. Plain words, no jargon. ")


def _system():
    from .storyboard import NO_INVENTED, SAFE_RULE
    from . import forge
    return SYSTEM + NO_INVENTED + (SAFE_RULE if forge.SAFE else "")

QUESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "done": {"type": "boolean"},
        "question": {"type": "string"},
        "suggestions": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 4},
    },
    "required": ["done", "question", "suggestions"],
}

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "story": {"type": "string"},
        "visual_style": {"type": "string"},
        "motifs": {"type": "array", "items": {"type": "string"}},
        "avoid": {"type": "string"},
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
    },
    "required": ["title", "story", "visual_style", "motifs", "avoid", "sections"],
}


def _fmt(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def path(project):
    return Path(project) / "story_plan.json"


def load(project):
    p = path(project)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save(project, data):
    path(project).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def clear(project):
    path(project).unlink(missing_ok=True)


def song_map(analysis, lyric_lines=None):
    """The song as the director 'hears' it: parts with time, energy, big hits and the lyrics sung there."""
    rows = []
    for i, s in enumerate(analysis["sections"]):
        hits = [h for h in analysis["hits"] if s["start"] <= h < s["end"]]
        lyr = [l["text"] for l in (lyric_lines or []) if l["start"] < s["end"] and l["end"] > s["start"]]
        row = (f"Part {i + 1} ({_fmt(s['start'])}-{_fmt(s['end'])}, {s['end'] - s['start']:.0f} s): sound {s['label']}, "
               f"{s['energy']} energy")
        if hits:
            row += f", big hits at {', '.join(_fmt(h) for h in hits[:6])}"
        row += (f". Sung: \"{' / '.join(lyr)[:400]}\"" if lyr else ". Instrumental.")
        rows.append(row)
    return (f"Song length {_fmt(analysis['duration'])}, {analysis['tempo']:.0f} BPM. Parts with the same sound "
            f"letter are a repeating part (e.g. every chorus):\n" + "\n".join(rows))


def refs_text(refs):
    lines = []
    for c in refs.get("characters", []):
        desc = ", ".join(x for x in [c.get("notes", "")] + c.get("descriptions", [])[:1] if x)
        lines.append(f"- Character \"{c['name']}\": {desc or 'no description'}"
                     + (f"; outfit: {c['outfit']}" if c.get("outfit") else "")
                     + (f"; in the video they {c['performs']}" if c.get("performs") else ""))
    for kind in ("background", "mood", "style"):
        g = refs.get(kind, {})
        t = "; ".join(x for x in [g.get("notes", "")] + g.get("descriptions", [])[:2] if x)
        if t:
            lines.append(f"- {kind.capitalize()} pictures: {t}")
    return "\n".join(lines) or "- (no reference pictures)"


def _context(analysis, idea, refs, lyric_lines, art_style):
    return (f"THE BAND'S IDEA:\n{idea or '(none yet: help them find one)'}\n\n"
            f"REFERENCE PICTURES (what you saw):\n{refs_text(refs)}\n\n"
            f"ART STYLE CHOSEN: {art_style or 'from their reference pictures'}\n\n"
            f"SONG MAP:\n{song_map(analysis, lyric_lines)}"
            + ("" if lyric_lines else "\n\nNO LYRICS were given for this song: never mention or quote lyrics; "
                                      "the band's answers are not lyrics."))


def _qa_text(qa):
    return "\n".join(f"Q{i + 1}: {q}\nBand: {a}" for i, (q, a) in enumerate(qa)) or "(no questions asked yet)"


def next_question(analysis, idea, refs, lyric_lines, qa, art_style=None):
    """Returns {"done": bool, "question": str, "suggestions": [...]}."""
    if len(qa) >= MAX_QUESTIONS:
        return {"done": True, "question": "", "suggestions": []}
    user = (_context(analysis, idea, refs, lyric_lines, art_style) +
            f"\n\nINTERVIEW SO FAR:\n{_qa_text(qa)}\n\n"
            f"Ask the next question (question {len(qa) + 1}; aim for about 6-8 in total). Cover, in a sensible order "
            f"and without repeating what is already answered: who the story is about and what they want; how the "
            f"video opens (first part); what happens at the biggest heavy part and its big hits; whether the "
            f"repeating parts (same sound letter) get a recurring image; how the lyrics should be shown "
            f"(literal or symbolic); the turning point; the ending image; anything that must NOT appear. "
            f"Always mention the part number and time you are asking about. "
            f"Set done=true (question empty) only when you have enough to plan every part.")
    out = llm.chat(_system(), user, schema=QUESTION_SCHEMA, temperature=0.7)
    out["suggestions"] = [s.strip() for s in out.get("suggestions", []) if s.strip()][:4]
    return out


def make_plan(analysis, idea, refs, lyric_lines, qa, art_style=None):
    n = len(analysis["sections"])
    user = (_context(analysis, idea, refs, lyric_lines, art_style) +
            f"\n\nINTERVIEW:\n{_qa_text(qa)}\n\n"
            f"Now write the STORY PLAN, following the band's answers closely:\n"
            f"- title: the video's title.\n- story: the whole story in 2-3 plain sentences.\n"
            f"- visual_style: one line of image-generator style keywords.\n"
            f"- motifs: 1-3 recurring images that return (e.g. in every chorus).\n"
            f"- avoid: things that must not appear (from the interview), or empty.\n"
            f"- sections: exactly {n} entries, one per part in order (section = 0..{n - 1}): scene (what happens, "
            f"1-2 sentences), key_image (the one strongest picture of that part, described visually), location, "
            f"characters (the character names EXACTLY as given above, letter for letter), motif (the recurring image used in this part, "
            f"or empty). Repeating parts (same sound letter) reuse their motif so they feel familiar. The biggest "
            f"visual moments land on the heaviest parts and their big hits.")
    out = llm.chat(_system(), user, schema=PLAN_SCHEMA, temperature=0.75)
    by_idx = {s.get("section"): s for s in out.get("sections", [])}
    fixed = []
    for i in range(n):
        s = by_idx.get(i) or (out["sections"][i] if i < len(out.get("sections", [])) else {})
        fixed.append({"section": i, "scene": s.get("scene", ""), "key_image": s.get("key_image", ""),
                      "location": s.get("location", ""), "characters": s.get("characters", []),
                      "motif": s.get("motif", "")})
    out["sections"] = fixed
    return out


def plan_rows(analysis, plan):
    """Rows for the editable plan table."""
    rows = []
    for i, s in enumerate(plan["sections"]):
        sec = analysis["sections"][i]
        rows.append([str(i + 1), f"{_fmt(sec['start'])}-{_fmt(sec['end'])}", f"{sec['label']} · {sec['energy']}",
                     s.get("scene", ""), s.get("key_image", ""), s.get("location", ""),
                     ", ".join(s.get("characters", [])), s.get("motif", "")])
    return rows


PLAN_HEADERS = ["Part", "Time", "Sound", "What happens", "Key image", "Where", "Who", "Repeating motif"]


def rows_to_plan(plan, rows):
    """Apply the band's edits from the table."""
    for r in rows:
        try:
            i = int(str(r[0]).strip()) - 1
        except ValueError:
            continue
        if 0 <= i < len(plan["sections"]):
            s = plan["sections"][i]
            s["scene"], s["key_image"], s["location"] = str(r[3]), str(r[4]), str(r[5])
            s["characters"] = [x.strip() for x in str(r[6]).split(",") if x.strip()]
            s["motif"] = str(r[7])
    return plan


def to_outline(plan):
    """The storyboard's outline, made from the plan."""
    return {"title": plan.get("title", ""), "visual_style": plan.get("visual_style", ""),
            "story": plan.get("story", ""), "motifs": plan.get("motifs", []), "avoid": plan.get("avoid", ""),
            "sections": [dict(s) for s in plan["sections"]], "from_interview": True}
