"""Stage 5 GPU test on a COPY of the neutral test song (never the user's projects).
Phases: sheet, lora, interview, storyboard, finals, render, compare (or 'all' = everything but compare).
Usage: venv\\Scripts\\python.exe tools\\stage5_gpu_test.py all
Log: logs/stage5_test.log
"""
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import app  # noqa: E402
from riffmaker import characters as chars, jobstatus, lora, pictureai, storyboard as sbm  # noqa: E402

SRC = ROOT / "projects" / "test_song_20261203_090958"
PROJ = ROOT / "projects" / "zz_stage5_test"
LOG = ROOT / "logs" / "stage5_test.log"
KNIGHT = str(SRC / "test_refs" / "knight.png")
STYLE = "Dark oil painting"
IDEA = "An old knight climbs a cursed mountain to face the giant that burned his village."
CHAR = ["Old knight", "old warrior, long grey beard, scarred weathered face",
        "rusted black plate armor, torn red cape", "", [KNIGHT]]
NO_CHARS = ["", "", "", "", []] * 2
REFS = [[], "", [], "", [], ""]  # bg files/notes, mood files/notes, style files/notes


def log(msg):
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    print(line.encode("ascii", "replace").decode(), flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def prog(frac=None, desc=None, **_):
    if desc:
        prog.last = desc


prog.last = ""


def setup():
    if not PROJ.exists():
        PROJ.mkdir(parents=True)
        for f in ("analysis.json", "analysis.png", "song.wav"):
            shutil.copy(SRC / f, PROJ / f)
        a = json.loads((PROJ / "analysis.json").read_text())
        for k in ("audio_path",):
            if k in a:
                a[k] = str(PROJ / "song.wav")
        (PROJ / "analysis.json").write_text(json.dumps(a))
    log(f"project {PROJ.name}")


def phase_sheet():
    app.make_char_sheet(str(PROJ), 0, STYLE, *CHAR, progress=prog)
    c = chars.get(PROJ, 1)
    log(f"sheet: {len(c['sheet'])} pictures")
    chars.set_approved(PROJ, 1, c["sheet"])  # the test ticks all of them
    log(f"ticked {len(chars.get(PROJ, 1)['approved'])}")


def phase_lora():
    lora.steps_for = lambda n: 200  # short test run (real runs: 900-1600 steps)
    app.train_char_lora(str(PROJ), 0, progress=prog)
    L = chars.get(PROJ, 1).get("lora")
    log(f"lora: {L and L['name']} model={L and L.get('model')} file ok={chars.lora_ready(L)}")
    log(f"learned speeds: lora_prep={jobstatus.speed('lora_prep'):.0f}s lora_step={jobstatus.speed('lora_step'):.2f}s")


def phase_interview():
    out = app.interview_start(str(PROJ), IDEA, STYLE, *REFS, *CHAR, *NO_CHARS, progress=prog)
    for answer in ["He is old and tired but stubborn; the giant is a towering figure made of ash and embers.",
                   "It ends with the knight standing alone on the summit at dawn, the giant turned to stone."]:
        d = app.interview.load(PROJ)
        log(f"Q: {d['pending'].get('question')}  | options: {d['pending'].get('options')}")
        app.interview_answer(str(PROJ), None, answer, progress=prog)
    app.interview_plan(str(PROJ), progress=prog)
    plan = app.interview.load(PROJ)["plan"]
    log(f"plan: {plan.get('title')} | motifs {plan.get('motifs')} | avoid {plan.get('avoid')} | "
        f"{len(plan.get('sections', []))} parts")
    for s in plan.get("sections", [])[:3]:
        log(f"   part: {json.dumps(s)[:240]}")


def phase_storyboard():
    app.write_storyboard(str(PROJ), IDEA, 1.0, STYLE, True, True, *REFS, *CHAR, *NO_CHARS, progress=prog)
    sb = sbm.load(PROJ)
    flagged = [(s["id"], s["check"]) for s in sb["shots"] if s.get("check") and s["check"].get("score", 10) < 6]
    scores = [s["check"]["score"] for s in sb["shots"] if s.get("check")]
    log(f"storyboard: {len(sb['shots'])} shots, check scores {scores}, flagged {flagged}")
    log(f"   prompt shot 0: {sbm.full_prompt(sb, sb['shots'][0])[:400]}")


def phase_finals():
    sb = sbm.load(PROJ)
    ids = [s["id"] for s in sb["shots"] if s.get("characters")][:3] or [0, 1, 2]
    t = time.time()
    sbm.make_finals(PROJ, sb, tall=False, ids=ids, facefix=True, progress=prog)
    log(f"finals with face fix for shots {ids}: {time.time() - t:.0f}s")


def phase_render():
    out = app.make_video(str(PROJ), "AI storyboard", None, ["16:9 full video (YouTube)"],
                         "Draft (fast, preview pictures)", 1.0, 1.0, 1.0, "Doom (dark, cold, desaturated)", 45, 0,
                         "Off", "Word by word", "Off (moving pictures only)", "Only sure lines", "", "", [],
                         "Quick (smaller clips, about 3x faster than Best)", "No limit", "No deadline",
                         "Old horror film (flicker, dust, scratches)", "Smoke + embers", False, progress=prog)
    log(f"render: {out[0]}")


def phase_compare():
    sb = sbm.load(PROJ)
    keys = pictureai.available()
    sh = next((s for s in sb["shots"] if s.get("characters")), sb["shots"][0])
    t = time.time()
    pics = sbm.compare_models(PROJ, sb, sh["id"], keys, progress=prog)
    log(f"compare shot {sh['id']} with {keys}: {time.time() - t:.0f}s -> {pics}")


PHASES = {"sheet": phase_sheet, "lora": phase_lora, "interview": phase_interview,
          "storyboard": phase_storyboard, "finals": phase_finals, "render": phase_render, "compare": phase_compare}

if __name__ == "__main__":
    todo = sys.argv[1:] or ["all"]
    if todo == ["all"]:
        todo = ["sheet", "lora", "interview", "storyboard", "finals", "render"]
    setup()
    for ph in todo:
        t0 = time.time()
        log(f"=== {ph} start")
        try:
            PHASES[ph]()
            log(f"=== {ph} OK in {time.time() - t0:.0f}s")
        except Exception as e:
            log(f"=== {ph} FAILED after {time.time() - t0:.0f}s: {e!r} (last status: {prog.last})")
            with open(LOG, "a", encoding="utf-8") as f:
                traceback.print_exc(file=f)
    app.forge.stop()
    log("done")
