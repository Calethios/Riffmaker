"""End-to-end Stage 2 test on the synthetic test song.
1. Forge draws neutral reference pictures (knight, cathedral, mood, style).
2. Storyboard AI describes them and writes the storyboard.
3. Previews, a few finals, and a draft render.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from riffmaker import analysis as an, forge, llm, render, storyboard as sbm  # noqa: E402

proj = Path(sys.argv[1])
refdir = proj / "test_refs"
refdir.mkdir(exist_ok=True)
T = time.time()


def log(msg):
    print(f"[{time.time() - T:6.0f}s] {msg}", flush=True)


log("starting Forge")
forge.start()
model = forge.ensure_model()
log(f"model: {model}  ipadapter models: {forge._cn_model(forge.IPA_STYLE)}, {forge._cn_model(forge.IPA_FACE)}")
REFS = {
    "knight.png": "portrait of a weathered old knight, grey beard, scarred face, dented iron helmet under arm, dark cloak, looking at camera",
    "cathedral.png": "ruined gothic cathedral in a misty swamp at dusk, broken towers, dead trees",
    "mood.png": "torchlight in cold blue fog, embers floating, deep shadows, red glow on the horizon",
    "style.png": "dark fantasy oil painting, heavy brush strokes, 1970s heavy metal album cover art",
}
for name, prompt in REFS.items():
    p = refdir / name
    if not p.exists():
        t = time.time()
        img, _ = forge.txt2img(prompt, 1024, 1024, seed=1234, model_title=model)
        img.save(p)
        log(f"drew reference {name} in {time.time() - t:.1f}s")

refs = {
    "characters": [{"name": "Aldric", "notes": "old knight", "images": [str(refdir / "knight.png")]}],
    "background": {"images": [str(refdir / "cathedral.png")], "notes": ""},
    "mood": {"images": [str(refdir / "mood.png")], "notes": ""},
    "style": {"images": [str(refdir / "style.png")], "notes": "dark oil painting"},
}
a = an.load(proj / "analysis.json")
log("describing references")
refs = sbm.describe_refs(proj, refs)
for c in refs["characters"]:
    log(f"  {c['name']}: {c['descriptions']}")
for k in ("background", "mood", "style"):
    log(f"  {k}: {refs[k]['descriptions']}")

log("writing storyboard")
idea = ("An old knight, Aldric, walks alone through a dying swamp to a ruined cathedral where an ancient "
        "giant sleeps. In the quiet parts he mourns his fallen brothers; when the riff hits, the giant awakens "
        "and they fight among the burning ruins.")
sb = sbm.write_storyboard(proj, a, idea, refs, pace=1.0)
log(f"outline: {json.dumps(sb['outline'], indent=1)[:1500]}")
for s in sb["shots"][:6]:
    log(f"  shot {s['id']}: {s['description']} || {sbm.full_prompt(sb, s)[:200]}")

log("previews")
t = time.time()
sbm.make_previews(proj, sb)
log(f"previews done: {len(sb['shots'])} in {time.time() - t:.0f}s")

log("finals for 2 shots (timing)")
sb2 = sbm.load(proj)
for s in sb2["shots"][2:]:
    s["image"] = s["image"] or "SKIP"
    s["image_tall"] = s["image_tall"] or "SKIP"
t = time.time()
sb2 = sbm.make_finals(proj, sb2, tall=True)
log(f"4 final pictures in {time.time() - t:.0f}s")
for s in sb2["shots"]:
    for k in ("image", "image_tall"):
        if s[k] == "SKIP":
            s[k] = None
sbm.save(proj, sb2)

sb = sbm.load(proj)
shots = [dict(s, image=s["preview"], image_tall=None) for s in sb["shots"]]
log("draft render")
render.render(a, shots, proj / "stage2_draft.mp4", draft=True)
log("done")
