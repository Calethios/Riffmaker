"""Riffmaker - music videos cut to your riffs.
Stage 1: song analysis + beat-synced edit.  Stage 2: idea + reference art -> AI storyboard -> AI pictures.
"""
import json
import re
import shutil
import sys
import time
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from riffmaker import analysis as an  # noqa: E402
from riffmaker import planner, render  # noqa: E402
from riffmaker import storyboard as sbm  # noqa: E402
from riffmaker import llm  # noqa: E402
from riffmaker import lyrics as lyr  # noqa: E402
from riffmaker import motion  # noqa: E402
from riffmaker import characters as chars  # noqa: E402
from riffmaker import cleanup, forge, stopper  # noqa: E402
from riffmaker import facefix, fx, interview, jobstatus, lora, pictureai, videoplan, watchdog  # noqa: E402
from riffmaker import charpack, colourkey, components, updater  # noqa: E402
import functools  # noqa: E402

ROOT = Path(__file__).parent
PROJECTS = ROOT / "projects"
PROJECTS.mkdir(exist_ok=True)
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
N_CHARS = 3

SECTION_COLORS = ["#7a1f1f", "#1f4a7a", "#4a7a1f", "#7a5a1f", "#5a1f7a", "#1f7a6a", "#7a1f5a", "#3a3a3a"]

NOT_DRAWN = ASSETS / "not_drawn.jpg"
if not NOT_DRAWN.exists():
    im = Image.new("RGB", (768, 439), (24, 24, 27))
    ImageDraw.Draw(im).text((300, 210), "not drawn yet", fill=(120, 120, 120))
    im.save(NOT_DRAWN)


def _fmt(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


# ====================== Step 1: song ======================
def _plot(a, path):
    fig, ax = plt.subplots(figsize=(14, 3.2), dpi=100)
    fig.patch.set_facecolor("#111")
    ax.set_facecolor("#111")
    for i, s in enumerate(a["sections"]):
        c = SECTION_COLORS[(ord(s["label"]) - 65) % len(SECTION_COLORS)]
        ax.axvspan(s["start"], s["end"], color=c, alpha=0.55, lw=0)
        ax.text((s["start"] + s["end"]) / 2, 1.04, f'{i + 1}: {s["label"]} · {s["energy"]}', color="white",
                ha="center", va="bottom", fontsize=9)
    inten = np.array(a["intensity"])
    t = np.arange(len(inten)) / a["intensity_fps"]
    ax.plot(t, inten, color="#f0d080", lw=1.4)
    for b in a["bars"]:
        ax.axvline(b, color="white", alpha=0.08, lw=0.6)
    for h in a["hits"]:
        ax.axvline(h, color="#ff4040", alpha=0.9, lw=1.2)
    ax.set_xlim(0, a["duration"])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([])
    ticks = np.arange(0, a["duration"], 30)
    ax.set_xticks(ticks)
    ax.set_xticklabels([_fmt(x) for x in ticks], color="#aaa")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Yellow = intensity   Red lines = big hits   Faint lines = bars", color="#aaa", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(path)


def _song_outputs(proj):
    a = an.load(proj / "analysis.json")
    plot = proj / "analysis.png"
    if not plot.exists():
        _plot(a, plot)
    rows = [[str(i + 1), s["label"], _fmt(s["start"]), _fmt(s["end"]), s["energy"]] for i, s in enumerate(a["sections"])]
    summary = (f"**Tempo:** {a['tempo']:.0f} BPM  ·  **Length:** {_fmt(a['duration'])}  ·  "
               f"**Bars:** {len(a['bars'])}  ·  **Sections:** {len(a['sections'])}  ·  "
               f"**Big hits:** {len(a['hits'])}\n\n"
               f"Sections with the same letter sound alike and will share a look.\n\nProject folder: `{proj}`")
    return summary, str(plot), rows


def stoppable(fn):
    """Long jobs: the Stop button ends them (what was finished before the stop is kept). The overnight guard
    (riffmaker/watchdog.py) watches them: a stuck or failed part is started again (at most 3 times in a row)."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        stopper.reset()
        proj = args[0] if args and isinstance(args[0], str) else None
        watchdog.job_started(fn.__name__, proj)
        call = lambda: fn(*args, **kwargs)  # noqa: E731
        t0 = time.time()
        while True:
            try:
                out = call()
                jobstatus.end("done")
                watchdog.job_ended("done")
                return out
            except stopper.Stopped as e:
                if e.why == "watchdog":
                    if watchdog.retry("The job was stuck"):
                        call = watchdog.resume_fn() or call
                        continue
                    jobstatus.end("failed", "The job kept getting stuck: the guard stopped it.")
                    watchdog.job_ended("gave up")
                    raise gr.Error("The job kept getting stuck, so the overnight guard stopped it. Everything "
                                   "finished before is kept (see the report at the top of the page).")
                if e.why == "pause":
                    jobstatus.end("paused", "Paused: safe to shut down the PC.")
                    watchdog.job_ended("paused")
                    raise gr.Error("⏸ Paused. It's safe to shut down the PC now. Later: open this project and "
                                   "click ▶ Continue.")
                jobstatus.end("stopped", "Stopped. Everything finished before the stop is kept.")
                watchdog.job_ended("stopped")
                raise gr.Error("Stopped. Everything that was finished before the stop is kept.")
            except gr.Error as e:
                jobstatus.end("failed")
                watchdog.job_ended("failed", str(e))
                raise
            except Exception as e:
                # an unexpected error after the job got going (e.g. the picture AI crashed): try again
                if time.time() - t0 > 120 and watchdog.retry(f"An error stopped the job ({str(e)[:120]})"):
                    call = watchdog.resume_fn() or call
                    continue
                jobstatus.end("failed", str(e)[:200])
                watchdog.job_ended("failed", str(e))
                raise
    return run


def night_report_view():
    show, md = watchdog.report_md()
    return gr.update(visible=show), md


def night_report_poll(last):
    """Show the report as soon as a long job ends, without reloading the page."""
    show, md = watchdog.report_md()
    key = md if show else ""
    if key == last:
        return gr.skip(), gr.skip(), last
    return gr.update(visible=show), md, key


def night_report_ok():
    watchdog.report_seen()
    return gr.update(visible=False)


def stop_all():
    stopper.request()
    return "⏹ **Stopping…** the picture or clip being made ends first (a few seconds)."


def pause_all():
    stopper.request("pause")
    return ("⏸ **Pausing…** Everything finished so far is kept and your settings are remembered. When the status "
            "panel says *Paused*, you can shut down the PC. Next time: open this project, click **▶ Continue**.")


QUALITY_ENHANCE = videoplan.QUALITY_ENHANCE



# ---------- updates ----------
def _update_view(force=False):
    info = updater.check(force=force)
    ups, missing = updater.part_updates()
    choices = [(f"Update: {label}", k) for k, label in ups] + [(f"Add: {label}", k) for k, label in missing]
    return (updater.summary_md(info),
            gr.update(visible=bool(info.get("newer")) and not updater.is_dev_copy()),
            gr.update(choices=choices, value=[k for k, _ in ups], visible=bool(choices)),
            gr.update(visible=bool(choices)))


def update_riffmaker(progress=gr.Progress()):
    info = updater.check()
    tr = jobstatus.track(progress, f"Updating Riffmaker to {info.get('latest')}", [("Updating Riffmaker", 60)])
    try:
        msg = updater.update_riffmaker(info, progress=tr)
    except Exception as e:
        jobstatus.end("failed", str(e)[:200])
        raise gr.Error(f"Update failed: {e}")
    jobstatus.end("done", msg)
    return "### ✔ " + msg, gr.update(visible=False)


def update_parts(keys, progress=gr.Progress()):
    if not keys:
        raise gr.Error("Tick the parts to install or update first.")
    man = components.manifest()
    gb = sum(man[k].get("size_gb", 1) for k in keys)
    err = jobstatus.check_space(gb + 2)
    if err:
        raise gr.Error(err)
    tr = jobstatus.track(progress, "Installing parts", [("Downloading and installing", 120 * gb)])
    forge.stop()
    try:
        components.install(keys, progress=tr)
    except Exception as e:
        jobstatus.end("failed", str(e)[:200])
        raise gr.Error(f"Stopped: {e} (what finished is kept; click the button again to continue)")
    jobstatus.end("done", "Parts installed.")
    return _update_view()


def _project_choices():
    return sorted([p.name for p in PROJECTS.iterdir() if (p / "analysis.json").exists()], reverse=True)


def analyze_song(audio_path, beats_per_bar, tempo_feel, progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("Load a song first (MP3 or WAV).")
    src = Path(audio_path)
    name = re.sub(r"[^\w\- ]", "", src.stem).strip() or "song"
    proj = PROJECTS / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    proj.mkdir(parents=True)
    song = proj / f"song{src.suffix.lower()}"
    shutil.copy(src, song)
    feel = {"Automatic": "auto", "Half-time (slower)": "half-time", "Double-time (faster)": "double-time"}[tempo_feel]
    a = an.analyze(song, beats_per_bar=int(beats_per_bar), tempo_feel=feel, progress=progress)
    an.save(a, proj / "analysis.json")
    _plot(a, proj / "analysis.png")
    summary, plot, rows = _song_outputs(proj)
    return (summary, plot, rows, str(proj), *_storyboard_outputs(proj), *_lyrics_outputs(proj),
            gr.update(choices=_project_choices(), value=proj.name))


def open_project(name):
    if not name:
        raise gr.Error("Pick a project first.")
    proj = PROJECTS / name
    summary, plot, rows = _song_outputs(proj)
    sb = sbm.load(proj)
    plan = interview.load(proj) or {}
    idea = sb["idea"] if sb else plan.get("idea", "")
    return (summary, plot, rows, str(proj), *_storyboard_outputs(proj), *_lyrics_outputs(proj), idea,
            *_char_fields(proj, sb), *_interview_outputs(proj), *_settings_outputs(proj), *_picai_outputs(proj),
            *_mismatch_outputs(proj))


# ---- picture AI (which Stable Diffusion model draws the pictures) ----
def _picai_outputs(proj):
    """Step 2 art style + picture AI + explanation, step 3 picture AI + explanation."""
    style = pictureai.project_art_style(proj) or sbm.FROM_REFS
    choice = pictureai.get_choice(proj)
    md = pictureai.explain(choice, style)
    dd = gr.update(choices=pictureai.choices(), value=choice)
    return gr.update(value=style), dd, md, dd, md


def _mismatched(proj):
    """Characters whose LoRA was trained for another picture AI than the project draws with now:
    [(slot, name, lora model key)]."""
    if not proj:
        return []
    now = pictureai.for_project(proj)
    out = []
    for slot in range(1, N_CHARS + 1):
        c = chars.get(proj, slot)
        L = c.get("lora")
        if L and chars.lora_ready(L) and L.get("model", pictureai.DEFAULT) != now:
            out.append((slot, c.get("name") or f"Character {slot}", L.get("model", pictureai.DEFAULT)))
    return out


def _mismatch_outputs(proj):
    """The loud warning in step 2 (row, text, switch button) when a LoRA doesn't fit the picture AI."""
    bad = _mismatched(proj)
    if not bad:
        return gr.update(visible=False), "", gr.update(visible=False)
    now = pictureai.label(pictureai.for_project(proj))
    who = "; ".join(f"**{name}** was trained for **{pictureai.label(m)}**" for _, name, m in bad)
    models = {m for _, _, m in bad}
    mins = sum(lora.estimate(len([p for p in chars.get(proj, s).get("approved", []) if Path(p).exists()]),
                             bool((chars.get(proj, s).get("lora") or {}).get("more")))
               for s, _, _ in bad)
    md = (f"### ⚠ The character LoRA doesn't fit the picture AI\n{who}, but this project now draws with "
          f"**{now}**. A LoRA only works properly with the picture AI it was trained on: with another one the "
          f"character looks different from shot to shot.\n\n**Fix it:** train again for {now} (about "
          f"{jobstatus.fmt(mins)}), or switch the picture AI back"
          + (" (the art style then looks a bit different)." if len(models) == 1 else "."))
    sw = (gr.update(visible=True, value=f"Switch the picture AI to {pictureai.label(models.pop())}")
          if len(models) == 1 else gr.update(visible=False))
    return gr.update(visible=True), md, sw


def _all_lora_md(proj):
    return [_lora_md(proj, k + 1) for k in range(N_CHARS)]


def picai_changed(proj, choice, art_style):
    """Step 2: art style or picture AI changed: remember it and explain the model it means."""
    pictureai.remember(proj, choice=choice, art_style=art_style)
    if proj:
        pictureai.for_project(proj, art_style)
    return (pictureai.explain(choice, art_style), *_mismatch_outputs(proj), *_all_lora_md(proj))


def switch_to_lora_model(proj):
    """The mismatch warning's 'Switch' button: draw with the picture AI the LoRAs were trained for."""
    bad = _mismatched(proj)
    models = {m for _, _, m in bad}
    if len(models) != 1:
        raise gr.Error("Nothing to switch.")
    choice = pictureai.label(models.pop())
    pictureai.remember(proj, choice=choice)
    style = pictureai.project_art_style(proj) or sbm.FROM_REFS
    md = pictureai.explain(choice, style)
    if sbm.load(proj):
        md += ("\n\n*The storyboard pictures were drawn with the other picture AI: in step 3 click **Apply art "
               "style / picture AI** to redraw them.*")
    dd = gr.update(choices=pictureai.choices(), value=choice)
    return (dd, md, dd, md, *_mismatch_outputs(proj), *_all_lora_md(proj))


@stoppable
def retrain_mismatched(proj, progress=gr.Progress()):
    """The mismatch warning's 'Train again' button: retrains every LoRA that doesn't fit the picture AI."""
    bad = _mismatched(proj)
    if not bad:
        raise gr.Error("All LoRAs fit the picture AI already.")
    if not lora.available():
        raise gr.Error("The LoRA trainer isn't installed (tools/lora-trainer).")
    stages = []
    for slot, name, _ in bad:
        n = len([p for p in chars.get(proj, slot).get("approved", []) if Path(p).exists()])
        stages.append((f"Training the LoRA of {name}",
                       lora.estimate(n, bool((chars.get(proj, slot).get("lora") or {}).get("more")))))
    tr = jobstatus.track(progress, "Training the LoRAs again", stages)
    watchdog.set_resume({"kind": "retrain", "project": str(proj)})
    for (slot, name, _), st in zip(bad, stages):
        tr.stage(st[0])
        with sbm.GPU_LOCK:
            lora.train(proj, slot, progress=tr, more=bool((chars.get(proj, slot).get("lora") or {}).get("more")))
    return (*_mismatch_outputs(proj), *_all_lora_md(proj))


def picai3_changed(choice, art_style):
    return pictureai.explain(choice, art_style)


@stoppable
def compare_models(proj, shot_id, desc, prompt, move, choice, ids, progress=gr.Progress()):
    """Draw the selected shot once with every installed picture AI (same seed), side by side."""
    if shot_id is None or shot_id < 0:
        raise gr.Error("Click a shot in the storyboard first.")
    sb, s = _save_shot_text(proj, shot_id, desc, prompt, move, choice)
    keys = pictureai.available()
    n = len(keys)
    tr = jobstatus.track(progress, f"Shot {s['id'] + 1} with each picture AI",
                         [(f"Drawing shot {s['id'] + 1} with {n} picture AIs",
                           jobstatus.speed("forge_start") + n * (45 + jobstatus.speed("preview") * 1.5), None, None)])
    pics = sbm.compare_models(proj, sb, s["id"], keys, progress=tr)
    cur = pictureai.for_project(proj, sb.get("art_style"))
    return [(p, pictureai.label(k) + (" (this project now)" if k == cur else "")) for k, p in pics]


def _char_fields(proj, sb):
    """Character boxes as they were (storyboard refs + character sheets), 6 values per character."""
    old = {c.get("slot", i + 1): c for i, c in enumerate((sb or {}).get("refs", {}).get("characters", []))}
    out = []
    for k in range(N_CHARS):
        r = old.get(k + 1, {})
        c = chars.get(proj, k + 1)
        out += [c.get("name") or r.get("name", ""), c.get("looks") or r.get("notes", ""),
                c.get("outfit") or r.get("outfit", ""), c.get("performs") or r.get("performs", ""),
                r.get("images", []), _grid_value(proj, k + 1), _lora_md(proj, k + 1)]
    return out


# ---- step 4 settings, remembered per project (also for ▶ Continue after a pause) ----
SETTING_KEYS = ["source", "outputs", "quality", "grade", "effects", "grain", "short_len", "short_start",
                "lyric_style", "lyric_mode", "lyric_which", "title_where", "title", "subtitle", "motion_mode",
                "motion_speed", "motion_limit", "ready_by", "film", "atmosphere", "facefix"]


def _settings_file(proj):
    return Path(proj) / "settings.json"


def _load_settings(proj):
    p = _settings_file(proj)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_settings(proj, values, paused=False):
    d = dict(zip(SETTING_KEYS, values))
    d["paused"] = paused
    d["saved"] = time.strftime("%Y-%m-%d %H:%M")
    _settings_file(proj).write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")


def _settings_outputs(proj):
    """One update per step-4 setting (unchanged when not saved), then the Continue row."""
    d = _load_settings(proj)
    ups = [gr.update(value=d[k]) if k in d and d[k] is not None else gr.update() for k in SETTING_KEYS]
    if d.get("paused"):
        msg = (f"⏸ **This video was paused on {d.get('saved', '')}.** Your settings are back as they were. "
               f"Click **▶ Continue** to go on where it stopped.")
        return (*ups, gr.update(visible=True), msg)
    return (*ups, gr.update(visible=False), "")


# ====================== Step 1b: lyrics ======================
def _song_path(proj):
    p = Path(an.load(Path(proj) / "analysis.json")["audio_path"])
    if not p.is_absolute():
        p = (ROOT / p) if (ROOT / p).exists() else (Path(proj) / p.name)
    return str(p.resolve())


def _tap_value(proj):
    proj = Path(proj)
    timed = lyr.load(proj)
    txt = proj / "lyrics.txt"
    lines = [l["text"] for l in timed] if timed else (lyr.parse_txt(txt.read_text(encoding="utf-8")) if txt.exists() else [])
    if not lines:
        return ""
    song = Path(_song_path(proj))
    if not song.is_absolute():
        song = (ROOT / song) if (ROOT / song).exists() else (proj / song.name)
    return json.dumps({"project": str(proj.resolve()),
                       "audio": "/gradio_api/file=" + str(song.resolve()).replace("\\", "/"),
                       "lines": lines, "starts": [l["start"] for l in timed] if timed else []})


def _lyrics_outputs(proj, status=None):
    """timing table, tap player value, status"""
    timed = lyr.load(proj)
    if not timed:
        has_txt = (Path(proj) / "lyrics.txt").exists()
        msg = status or ("Lyrics loaded but not timed yet: tap along below, or click **Sync automatically**."
                         if has_txt else "*No lyrics yet (optional). Add a .txt or paste them, then sync.*")
        return [], _tap_value(proj), msg
    unsure = sum(1 for l in timed if not lyr.is_sure(l))
    old = any(l.get("source") in ("auto", "auto-repaired") for l in timed)
    msg = status or (f"{len(timed)} lines timed, {len(timed) - unsure} sure." +
                     (f" {unsure} not sure (marked check/guessed) — they're hidden in the video when "
                      f"'Only sure lines' is chosen, or click them to listen and fix." if unsure else "") +
                     (" These were timed with the old method: click **Sync automatically** again for much "
                      "better timing." if old else ""))
    return lyr.table_rows(timed), _tap_value(proj), msg


def _read_lyrics_input(file, text):
    if file:
        p = Path(file if isinstance(file, str) else file.name)
        raw = p.read_bytes()
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
    return text or ""


def load_lyrics(proj, file, text):
    if not proj:
        raise gr.Error("Analyze a song first (step 1).")
    lines = lyr.parse_txt(_read_lyrics_input(file, text))
    if not lines:
        raise gr.Error("Add a lyrics .txt file or paste the lyrics first.")
    (Path(proj) / "lyrics.txt").write_text("\n".join(lines), encoding="utf-8")
    p = lyr.path(proj)
    if p.exists():
        p.unlink()  # new text -> old timing no longer matches
    return _lyrics_outputs(proj, f"{len(lines)} lines loaded. Tap along below, or click **Sync automatically**.")


@stoppable
def sync_lyrics(proj, file, text, language, progress=gr.Progress()):
    if not proj:
        raise gr.Error("Analyze a song first (step 1).")
    raw = _read_lyrics_input(file, text)
    if not raw.strip():
        txt = Path(proj) / "lyrics.txt"
        raw = txt.read_text(encoding="utf-8") if txt.exists() else ""
    if not lyr.parse_txt(raw):
        raise gr.Error("Add a lyrics .txt file or paste the lyrics first.")
    first = not (Path(proj) / "vocals.wav").exists()
    tr = jobstatus.track(progress, "Syncing the lyrics", [("Listening to the vocals and matching the lyrics",
                                                           180 if first else 60)])
    with sbm.GPU_LOCK:
        llm.unload()
        sbm.forge.free_vram()
        lyr.align(proj, _song_path(proj), raw, language=language, progress=tr)
    return _lyrics_outputs(proj)


def select_line(proj, evt: gr.SelectData):
    row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    timed = lyr.load(proj)
    if not timed or row >= len(timed):
        return gr.update(), None
    l = timed[row]
    return row + 1, lyr.clip(proj, _song_path(proj), l["start"], l["end"])


def nudge_line(proj, line_no, seconds, follow):
    if not line_no or line_no < 1:
        raise gr.Error("Click a line in the table first.")
    timed = lyr.shift_line(proj, int(line_no) - 1, seconds, follow)
    l = timed[int(line_no) - 1]
    rows, tap, msg = _lyrics_outputs(proj, f"Line {int(line_no)} moved {seconds:+.2f} s"
                                           + (" (and all lines after it)." if follow else "."))
    return rows, tap, msg, lyr.clip(proj, _song_path(proj), l["start"], l["end"])


def save_table(proj, rows):
    if not proj:
        raise gr.Error("Analyze a song first.")
    rows = rows.values.tolist() if hasattr(rows, "values") else rows
    lyr.from_table(proj, rows)
    return _lyrics_outputs(proj, "Table changes saved.")


def save_taps(data):
    """Called from the tap-along player in the browser."""
    d = json.loads(data)
    proj = Path(d["project"])
    if PROJECTS.resolve() not in proj.resolve().parents:
        return "refused"
    txt = proj / "lyrics.txt"
    timed = lyr.load(proj)
    texts = [l["text"] for l in timed] if timed else lyr.parse_txt(txt.read_text(encoding="utf-8"))
    taps = d["taps"] + [None] * (len(texts) - len(d["taps"]))
    duration = an.load(proj / "analysis.json")["duration"]
    lyr.from_taps(proj, texts, taps, duration)
    with sbm.GPU_LOCK:  # fine-tune word timing around the taps (keeps the tapped starts)
        llm.unload()
        sbm.forge.free_vram()
        lyr.refine_tapped(proj, _song_path(proj), d.get("language", "English"))
    return f"saved {sum(1 for t in taps if t is not None)} lines"


def reload_lyrics(proj):
    return _lyrics_outputs(proj, "Tapped timing saved.")


# ====================== Step 2: idea + references ======================
def _pic_paths(items):
    """Paths from a picture strip (gallery) or a file list, whatever shape Gradio hands over."""
    out = []
    for it in items or []:
        if isinstance(it, (list, tuple)):
            it = it[0]
        if isinstance(it, dict):
            it = it.get("path") or (it.get("image") or {}).get("path") or it.get("name")
        if hasattr(it, "name") and not isinstance(it, str):
            it = it.name
        if it:
            out.append(str(it))
    return out


def add_pictures(new, current):
    paths = _pic_paths(current)
    for p in _pic_paths(new):
        if p not in paths:
            paths.append(p)
    return paths[:8]


def _copy_refs(proj, files, kind):
    out = []
    d = Path(proj) / "refs" / kind
    d.mkdir(parents=True, exist_ok=True)
    for f in _pic_paths(files):
        p = Path(f)
        dst = d / p.name
        if not dst.exists():
            shutil.copy(p, dst)
        out.append(str(dst))
    return out


def _collect_refs(proj, char_inputs, bg_files, bg_notes, mood_files, mood_notes, style_files, style_notes):
    people = []
    for k in range(N_CHARS):
        name, notes, outfit, performs, files = char_inputs[k * 5: k * 5 + 5]
        name = (name or "").strip()
        sheet = chars.get(proj, k + 1)
        if not name and not _pic_paths(files) and not (notes or "").strip() and not sheet.get("approved"):
            continue
        name = name or f"Character {k + 1}"
        approved = [p for p in sheet.get("approved", []) if Path(p).exists()]
        images = _copy_refs(proj, files, f"character_{k + 1}") or approved[:2]
        people.append({"name": name, "notes": (notes or "").strip(), "outfit": (outfit or "").strip(),
                       "performs": (performs or "").strip(), "images": images, "approved": approved,
                       "slot": k + 1, "has_sheet": bool(sheet.get("sheet"))})
    return {
        "characters": people,
        "background": {"images": _copy_refs(proj, bg_files, "background"), "notes": (bg_notes or "").strip()},
        "mood": {"images": _copy_refs(proj, mood_files, "mood"), "notes": (mood_notes or "").strip()},
        "style": {"images": _copy_refs(proj, style_files, "style"), "notes": (style_notes or "").strip()},
    }


# ---- character sheets ----
@stoppable
def make_char_sheet(proj, k, art_style, name, looks, outfit, performs, pics, progress=gr.Progress()):
    if not proj:
        raise gr.Error("Analyze a song first (step 1).")
    k = int(k)
    name = (name or "").strip() or f"Character {k + 1}"
    if not (looks or "").strip() and not _pic_paths(pics):
        raise gr.Error(f"Describe {name}'s looks or add pictures first.")
    images = _copy_refs(proj, pics, f"character_{k + 1}")
    c = {"name": name, "looks": (looks or "").strip(), "outfit": (outfit or "").strip(),
         "performs": (performs or "").strip(), "images": images}
    n = len(chars.POSES)
    pictureai.remember(proj, art_style=art_style)
    pictureai.for_project(proj, art_style)
    tr = jobstatus.track(progress, f"Character sheet: {name}",
                         [(f"Drawing {n} pictures of {name}", (0 if forge.is_running() else jobstatus.speed("forge_start"))
                           + n * jobstatus.speed("sheet"), "sheet", n)])
    chars.make_sheet(proj, k + 1, c, sbm.ART_STYLES.get(art_style), progress=tr, art_style=art_style)
    return _grid_value(proj, k + 1), _lora_md(proj, k + 1)


def _file_url(p):
    return "/gradio_api/file=" + str(Path(p).resolve()).replace("\\", "/")


def _grid_value(proj, slot):
    """The character sheet as a grid of pictures with a tick box on each (value of the HTML grid)."""
    if not proj:
        return json.dumps({"pics": []})
    c = chars.get(proj, slot)
    appr = [p for p in c.get("approved", []) if Path(p).exists()]
    ticked = {str(Path(p).resolve()) for p in appr}
    pics = []  # the band's own pictures first, then the sheet; nothing twice
    for p in chars.own_pictures(proj, slot) + appr + [p for p in c.get("sheet", []) if Path(p).exists()]:
        if str(Path(p).resolve()) not in {str(Path(q).resolve()) for q in pics}:
            pics.append(p)
    return json.dumps({"project": str(Path(proj).resolve()), "slot": slot,
                       "pics": [{"path": p, "url": _file_url(p), "checked": str(Path(p).resolve()) in ticked,
                                 "own": chars.is_own(p), "kind": chars.pose_of(p)[1]} for p in pics]})


def own_pictures_changed(proj, k, gal):
    """The picture strip of a character changed: its pictures join the tick grid (for LoRA training)."""
    if not proj:
        return json.dumps({"pics": []}), ""
    k = int(k)
    chars.update(proj, k + 1, own=_copy_refs(proj, gal, f"character_{k + 1}"))
    return _grid_value(proj, k + 1), _lora_md(proj, k + 1)


def _lora_md(proj, slot):
    if not proj:
        return ""
    c = chars.get(proj, slot)
    n = len([p for p in c.get("approved", []) if Path(p).exists()])
    L = c.get("lora")
    if not c.get("sheet") and not chars.own_pictures(proj, slot) and not n:
        return ""
    if L and chars.lora_ready(L):
        msg = (f"🧠 **LoRA trained** ({L.get('made', '')}, {len(L.get('trained_on', []))} pictures): "
               f"used in every shot of this character.")
        if L.get("outdated"):
            msg += " ⚠ You ticked other pictures since then: train again to include them."
        now = pictureai.for_project(proj)
        msg += f" Trained for **{pictureai.label(L.get('model', pictureai.DEFAULT))}**."
        if L.get("model", pictureai.DEFAULT) != now:
            msg += (f"\n\n### ⚠ This LoRA doesn't fit: the project now draws with {pictureai.label(now)}. "
                    f"Train again (or switch the picture AI back, see the warning at the top of step 2).")
        return msg + _test_pics_md(c)
    if not lora.available():
        return f"✔ {n} pictures ticked. (The LoRA trainer isn't installed.)"
    if n >= lora.MIN_PICTURES:
        return (f"✔ **{n} pictures ticked** — ready to train a LoRA for this character "
                f"(about {jobstatus.fmt(lora.estimate(n))}; the PC is busy meanwhile).")
    return (f"✔ {n} ticked. Tick at least **{lora.MIN_PICTURES}** good pictures (12–18 is best) to train a LoRA. "
            f"Only tick pictures where the face AND the outfit are right: the LoRA learns exactly what you tick.")


def set_ticks(data):
    """Called from the sheet grid in the browser when a tick box changes."""
    d = json.loads(data)
    proj = Path(d["project"])
    if PROJECTS.resolve() not in proj.resolve().parents:
        return "refused"
    c = chars.set_approved(proj, int(d["slot"]), d["paths"])
    return f"{len(c.get('approved', []))} ticked"


@stoppable
def train_char_lora(proj, k, more=False, progress=gr.Progress()):
    if not proj:
        raise gr.Error("Analyze a song first (step 1).")
    if not lora.available():
        raise gr.Error("The LoRA trainer isn't installed (tools/lora-trainer).")
    slot = int(k) + 1
    c = chars.get(proj, slot)
    n = len([p for p in c.get("approved", []) if Path(p).exists()])
    if n < lora.MIN_PICTURES:
        raise gr.Error(f"Tick at least {lora.MIN_PICTURES} good pictures first (now {n}).")
    err = jobstatus.check_space(0.5)
    if err:
        raise gr.Error(err)
    tr = jobstatus.track(progress, f"Training the LoRA of {c.get('name') or 'character ' + str(slot)}",
                         [("Training the character LoRA", lora.estimate(n, bool(more)))])
    watchdog.set_resume({"kind": "lora", "project": str(proj), "slot": slot, "more": bool(more)})
    with sbm.GPU_LOCK:
        lora.train(proj, slot, progress=tr, more=bool(more))
    return (_lora_md(proj, slot), *_mismatch_outputs(proj))


def _test_pics_md(c):
    """The 'Train more' test pictures with their 'looks like' score, as small pictures under the LoRA note."""
    test = [t for t in ((c.get("lora") or {}).get("test") or []) if Path(t["path"]).exists()]
    if not test:
        return ""
    name = c.get("name") or "the character"
    cells = []
    for t in test:
        sc = t.get("score")
        tag = f"👤 {sc}/10" if sc is not None else "👤 ?"
        tip = (t.get("diff") or "").replace('"', "'")
        cells.append(f'<figure style="display:inline-block;margin:4px;text-align:center">'
                     f'<img src="{_file_url(t["path"])}" style="height:150px;border-radius:6px" title="{tip}">'
                     f'<figcaption style="font-size:12px">{tag}</figcaption></figure>')
    scores = [t["score"] for t in test if t.get("score") is not None]
    avg = (f" Average: **{sum(scores) / len(scores):.1f}/10**" + (" — it learned the character well." if
           sum(scores) / len(scores) >= 7 else " — not great yet: tick more good pictures (15+) and train again.")
           if scores else "")
    return (f"\n\n**Test pictures** (new poses and places; how much each looks like {name}):{avg}\n\n"
            + "".join(cells))


def save_char_pack(proj, k, name, looks, outfit, performs, pics, with_lora):
    """📦 One character (text, pictures, sheet, LoRA) as a .zip in character_packs/."""
    if not proj:
        raise gr.Error("Open a project first.")
    try:
        out = charpack.export(proj, int(k) + 1, name, looks, outfit, performs, _pic_paths(pics), bool(with_lora))
    except ValueError as e:
        raise gr.Error(str(e))
    size = out.stat().st_size
    size = f"{size / 1e6:.0f} MB" if size >= 1e6 else f"{max(size // 1000, 1)} KB"
    gr.Info(f"Saved {out.name} ({size}) in Riffmaker's character_packs folder.")
    return gr.update(value=str(out), visible=True)


def load_char_pack(proj, k, pack):
    """📥 Fill this character tab from a character pack."""
    if not proj:
        raise gr.Error("Open or analyze a song first: a character pack goes into a project.")
    if not pack:
        raise gr.Error("Pick a character pack (.zip) first.")
    slot = int(k) + 1
    try:
        c, refs, notes = charpack.import_pack(proj, slot, _pic_paths([pack])[0])
    except ValueError as e:
        raise gr.Error(str(e))
    msg = f"{c['name']} loaded into character {slot}."
    if c.get("lora"):
        now = pictureai.for_project(proj)
        if c["lora"].get("model", pictureai.DEFAULT) != now:
            msg += " Its LoRA was trained for another picture AI: see the warning at the top of step 2."
    gr.Info(" ".join([msg, *notes]))
    return (c["name"], c.get("looks", ""), c.get("outfit", ""), c.get("performs", ""), refs,
            _grid_value(proj, slot), _lora_md(proj, slot), gr.update(visible=False), *_mismatch_outputs(proj))


def set_keep_colour(proj, k, keep):
    """Step 2 tick '🎨 Keep in colour when the world is grey' (saved right away in characters.json)."""
    if not proj:
        raise gr.Error("Analyze a song first (step 1).")
    slot = int(k) + 1
    c = chars.update(proj, slot, keep_colour=bool(keep))
    sb = sbm.load(proj)
    if sb and sbm.sync_keep_colour(proj, sb):
        sbm.save(proj, sb)
    name = c.get("name") or f"Character {slot}"
    if keep and not colourkey.available():
        gr.Warning("The person-outline finder (models/yolo11n-seg.pt) is missing: grey shots will be all grey. "
                   "Use 'Updates and parts' to install it.")
    elif keep and c.get("sheet"):
        gr.Info(f"{name} will stay in colour. Their character sheet was drawn before: if it is grey, make it "
                "again (and train the LoRA again) so the picture AI learns their colours. Pictures already drawn "
                "change when they are redrawn.")
    elif keep:
        gr.Info(f"{name} will stay in colour in grey shots.")
    return None


def set_flowing(proj, on):
    if not proj:
        raise gr.Error("Analyze a song first (step 1).")
    pictureai.set_flowing(proj, on)


def set_youtube_safe(proj, on):
    if not proj:
        raise gr.Error("Analyze a song first (step 1).")
    pictureai.set_youtube_safe(proj, on)
    gr.Info("YouTube-safe pictures " + ("on: the AIs avoid nudity." if on else
                                        "off. Pictures drawn from now on follow your descriptions as they are."))


def _keep_values(proj):
    return [bool(chars.get(proj, k + 1).get("keep_colour")) if proj else False for k in range(N_CHARS)]


def remove_char_lora(proj, k):
    if proj:
        lora.remove(proj, int(k) + 1)
    return _lora_md(proj, int(k) + 1)


def _refs_empty(refs):
    return not refs["characters"] and not any(refs[k]["images"] or refs[k]["notes"] for k in ("background", "mood", "style"))


def _refs_for(proj, char_inputs, bg_files, bg_notes, mood_files, mood_notes, style_files, style_notes):
    """References from step 2 (or the earlier ones if nothing new was given) + a note for the user."""
    refs = _collect_refs(proj, char_inputs, bg_files, bg_notes, mood_files, mood_notes, style_files, style_notes)
    old = sbm.load(proj)
    note = ""
    if _refs_empty(refs) and old:
        refs = old["refs"]
        note = "No new references given, so the previous ones were reused. "
    for c in refs["characters"]:
        if c.get("has_sheet") and not c.get("approved"):
            raise gr.Error(f"Tick at least one good picture of {c['name']} in their character sheet first.")
        chars.update(proj, c.get("slot", 1), name=c["name"], looks=c.get("notes", ""),
                     outfit=c.get("outfit", ""), performs=c.get("performs", ""))
    return refs, note


def _need_llm():
    llm.start()
    if not llm.has_model():
        raise gr.Error("The storyboard AI (gemma3:12b) isn't downloaded yet.")


@stoppable
def write_storyboard(proj, idea, pace, art_style, use_plan, ai_check, best_of, bg_files, bg_notes, mood_files,
                     mood_notes, style_files, style_notes, *char_inputs, progress=gr.Progress()):
    if not proj:
        raise gr.Error("Analyze a song first (step 1).")
    data = interview.load(proj) or {}
    plan = data.get("plan") if use_plan else None
    if not (idea or "").strip() and not plan:
        raise gr.Error("Describe your idea for the video first (or do the story interview).")
    _need_llm()
    proj = Path(proj)
    pictureai.remember(proj, art_style=art_style)
    pictureai.for_project(proj, art_style)
    refs, note = _refs_for(proj, char_inputs, bg_files, bg_notes, mood_files, mood_notes, style_files, style_notes)
    no_sheet = [c["name"] for c in refs["characters"] if not c.get("approved")]
    if no_sheet:
        note += (f"Tip: {', '.join(no_sheet)} had no character sheet, so they may look different "
                 f"from shot to shot. ")
    a = an.load(proj / "analysis.json")
    sp = jobstatus.speed
    n_refs = sum(len(c["images"]) for c in refs["characters"]) + sum(len(refs[k]["images"])
                                                                   for k in ("background", "mood", "style"))
    n_shots = len(planner.plan_shots(a, pace=pace))
    stages = [("Looking at your pictures", 5 + n_refs * sp("describe"))]
    if not plan:
        stages.append(("Writing the story outline", sp("plan")))
    stages += [("Writing the shots", len(a["sections"]) * sp("section")),
               ("Drawing the preview pictures", sp("forge_start") + n_shots * sp("preview"), "preview", n_shots)]
    if ai_check:
        stages.append(("AI checks every picture", n_shots * sp("check") + n_shots * 0.2 * (sp("preview") + sp("check")),
                       "check", n_shots))
    tr = jobstatus.track(progress, "Writing the storyboard", stages)
    refs = sbm.describe_refs(proj, refs, progress=tr)
    for c in refs["characters"]:
        # strict descriptions: no Looks written -> the AI's description of their picture becomes the fixed one
        if not (c.get("notes") or "").strip() and c.get("descriptions"):
            c["notes"] = ", ".join(x.strip() for x in c["descriptions"][0].split(",")[:12])
            chars.update(proj, c.get("slot", 1), looks=c["notes"])
            note += f"{c['name']} had no Looks text, so the AI wrote one from their picture (see step 2). "
    idea_text = (idea or "").strip() or (plan or {}).get("story", "")
    sb = sbm.write_storyboard(proj, a, idea_text, refs, pace=pace, lyric_lines=lyr.load(proj), progress=tr,
                              art_style=art_style or sbm.FROM_REFS,
                              outline=interview.to_outline(plan) if plan else None, on_stage=tr.stage)
    watchdog.set_resume({"kind": "previews", "project": str(proj), "ai_check": bool(ai_check),
                         "best_of": bool(best_of)},
                        lambda: _continue_storyboard(str(proj), ai_check, best_of, tr, note))
    tr.stage("Drawing the preview pictures")
    sbm.make_previews(proj, sb, progress=tr)
    took = f"{len(sb['shots'])} shots written and drawn" + (" from your story plan." if plan else ".")
    if ai_check:
        tr.stage("AI checks every picture")
        n, redrawn, bad = sbm.check_and_fix(proj, sb, progress=tr, best_of=best_of)
        took += (f" The AI checked {n} pictures and redrew {redrawn}."
                 + (f" ⚠ {len(bad)} still look off (marked ⚠): look at them first." if bad else ""))
    return (*_storyboard_outputs(proj, status=note + took),)


def _continue_storyboard(proj, ai_check, best_of, tr=None, note=""):
    """Continue a storyboard job (after the guard restarted it): draw the missing previews, check the
    pictures that weren't checked yet."""
    proj = Path(proj)
    sb = sbm.load(proj)
    n = sum(1 for s in sb["shots"] if not s.get("preview"))
    if tr is None:
        stages = [("Drawing the preview pictures", jobstatus.speed("forge_start") + n * jobstatus.speed("preview"),
                   "preview", n)]
        if ai_check:
            stages.append(("AI checks every picture", len(sb["shots"]) * jobstatus.speed("check"), "check",
                           len(sb["shots"])))
        tr = jobstatus.track(None, "Continuing the storyboard", stages)
    tr.stage("Drawing the preview pictures")
    sbm.make_previews(proj, sb, progress=tr)
    took = f"{len(sb['shots'])} shots written and drawn."
    if ai_check:
        tr.stage("AI checks every picture")
        n, redrawn, bad = sbm.check_and_fix(proj, sb, progress=tr, best_of=best_of, only_new=True)
        took += (f" The AI checked {n} pictures and redrew {redrawn}."
                 + (f" ⚠ {len(bad)} still look off (marked ⚠): look at them first." if bad else ""))
    return (*_storyboard_outputs(proj, status=(note or "") + took),)


def _continue_check(proj, best_of, tr=None, view=None):
    sb = sbm.load(proj)
    if tr is None:
        tr = jobstatus.track(None, "Continuing the AI picture check",
                             [("AI checks every picture", len(sb["shots"]) * jobstatus.speed("check"))])
    n, redrawn, bad = sbm.check_and_fix(proj, sb, progress=tr, best_of=bool(best_of), only_new=True)
    return _storyboard_outputs(proj, status=f"Checked {n} more pictures, redrew {redrawn}."
                               + (f" ⚠ {len(bad)} still look off (marked ⚠)." if bad else ""), view=view)


def resume_after_restart(spec):
    """Riffmaker was restarted by the overnight guard: continue the job that was running (in the background;
    the status panel shows it, the results are saved in the project)."""
    kind, proj = spec.get("kind"), spec.get("project")
    if not proj or not Path(proj).exists():
        return

    def job(proj):
        if kind == "previews":
            return _continue_storyboard(proj, spec.get("ai_check"), spec.get("best_of"))
        if kind == "check":
            return _continue_check(proj, spec.get("best_of"))
        if kind == "video":
            d = _load_settings(proj)
            v = [d.get(k) for k in SETTING_KEYS]
            (source, outputs, quality, grade, effects, grain, short_len, short_start, lyric_style, lyric_mode,
             lyric_which, title_where, title, subtitle, motion_mode, motion_speed, motion_limit, ready_by, film,
             atmosphere, facefix_on) = v
            return _make_video(proj, source, None, outputs, quality, spec.get("pace") or 1.0, effects, grain, grade,
                               short_len, short_start, lyric_style, lyric_mode, motion_mode, lyric_which, title,
                               subtitle, title_where, motion_speed, motion_limit, ready_by, film, atmosphere,
                               facefix_on, None)
        if kind == "lora":
            slot = int(spec["slot"])
            n = len([p for p in chars.get(proj, slot).get("approved", []) if Path(p).exists()])
            tr = jobstatus.track(None, "Training the character LoRA (continued)",
                                 [("Training the character LoRA", lora.estimate(n, spec.get("more")))])
            with sbm.GPU_LOCK:
                return lora.train(proj, slot, progress=tr, more=bool(spec.get("more")))
        if kind == "retrain":
            return retrain_mismatched.__wrapped__(proj, progress=None)
    def continued(p):
        watchdog.set_resume(spec)  # (job_started clears it) a second restart continues the same way
        return job(p)
    continued.__name__ = f"continue_{kind}"
    watchdog.resuming()
    try:
        stoppable(continued)(proj)
    except Exception:
        pass  # the morning report says what happened


# ---- story interview ----
def _chat(data):
    msgs = []
    for q, a in data.get("qa", []):
        msgs += [{"role": "assistant", "content": q}, {"role": "user", "content": a}]
    pend = data.get("pending")
    if pend and pend.get("question"):
        msgs.append({"role": "assistant", "content": pend["question"]})
    elif data.get("qa") and not data.get("plan"):
        msgs.append({"role": "assistant", "content": "Thanks, I have enough to plan the video. Click "
                                                     "**✅ Write the story plan**."})
    return msgs


def _interview_outputs(proj, status=None):
    """chatbot, suggestions radio, own answer box, plan title, plan story, plan avoid, plan table, use plan,
    interview status"""
    data = interview.load(proj) if proj else None
    data = data or {}
    pend = data.get("pending") or {}
    sugg = pend.get("suggestions", []) if pend.get("question") else []
    plan = data.get("plan")
    a = an.load(Path(proj) / "analysis.json") if proj and plan else None
    rows = interview.plan_rows(a, plan) if plan else []
    st = status or ("Story plan ready: check and change it below, then click **Write storyboard**." if plan else
                    "Answer the questions (click a suggestion or type your own)." if pend.get("question") else
                    "")
    return (_chat(data), gr.update(choices=sugg, value=None), "",
            (plan or {}).get("title", ""), (plan or {}).get("story", ""), (plan or {}).get("avoid", ""),
            rows, gr.update(value=bool(plan)), st)


@stoppable
def interview_start(proj, idea, art_style, bg_files, bg_notes, mood_files, mood_notes, style_files, style_notes,
                    *char_inputs, progress=gr.Progress()):
    if not proj:
        raise gr.Error("Analyze a song first (step 1).")
    _need_llm()
    proj = Path(proj)
    refs, _ = _refs_for(proj, char_inputs, bg_files, bg_notes, mood_files, mood_notes, style_files, style_notes)
    n_refs = sum(len(c["images"]) for c in refs["characters"]) + sum(len(refs[k]["images"])
                                                                   for k in ("background", "mood", "style"))
    tr = jobstatus.track(progress, "Story interview", [("Looking at your pictures", 5 + n_refs * jobstatus.speed("describe")),
                                                       ("Thinking of the first question", jobstatus.speed("interview"))])
    refs = sbm.describe_refs(proj, refs, progress=tr)
    tr.stage("Thinking of the first question")
    a = an.load(proj / "analysis.json")
    sbm.set_safety(proj)  # the project's 'YouTube-safe pictures' choice
    with sbm.GPU_LOCK:
        llm.start()
        forge.make_room()
        q = interview.next_question(a, idea, refs, lyr.load(proj), [], art_style)
    interview.save(proj, {"idea": idea, "art_style": art_style, "refs": refs, "qa": [], "pending": q})
    return _interview_outputs(proj)


@stoppable
def interview_answer(proj, choice, own, progress=gr.Progress()):
    data = interview.load(proj) if proj else None
    if not data or not (data.get("pending") or {}).get("question"):
        raise gr.Error("Click 💬 Start the story interview first.")
    ans = (own or "").strip() or (choice or "").strip()
    if not ans:
        raise gr.Error("Click one of the suggestions or type your own answer.")
    data["qa"].append([data["pending"]["question"], ans])
    data["pending"] = None
    interview.save(proj, data)
    tr = jobstatus.track(progress, "Story interview", [("Thinking of the next question", jobstatus.speed("interview"),
                                                        "interview", 1)])
    tr(0.1, "Thinking of the next question")
    a = an.load(Path(proj) / "analysis.json")
    sbm.set_safety(proj)  # the project's 'YouTube-safe pictures' choice
    with sbm.GPU_LOCK:
        llm.start()
        forge.make_room()
        q = interview.next_question(a, data.get("idea", ""), data["refs"], lyr.load(proj), data["qa"],
                                    data.get("art_style"))
    data["pending"] = None if q.get("done") or not q.get("question") else q
    interview.save(proj, data)
    return _interview_outputs(proj)


@stoppable
def interview_plan(proj, progress=gr.Progress()):
    data = interview.load(proj) if proj else None
    if not data or not data.get("qa"):
        raise gr.Error("Answer at least one interview question first (or skip the interview).")
    tr = jobstatus.track(progress, "Story plan", [("Writing the story plan", jobstatus.speed("plan"), "plan", 1)])
    tr(0.1, "Writing the story plan from your answers")
    a = an.load(Path(proj) / "analysis.json")
    sbm.set_safety(proj)  # the project's 'YouTube-safe pictures' choice
    with sbm.GPU_LOCK:
        llm.start()
        forge.make_room()
        data["plan"] = interview.make_plan(a, data.get("idea", ""), data["refs"], lyr.load(proj), data["qa"],
                                           data.get("art_style"))
        llm.unload()
    data["pending"] = None
    interview.save(proj, data)
    return _interview_outputs(proj)


def plan_save(proj, title, story, avoid, rows):
    data = interview.load(proj) if proj else None
    if not data or not data.get("plan"):
        raise gr.Error("There's no story plan yet.")
    rows = rows.values.tolist() if hasattr(rows, "values") else rows
    p = interview.rows_to_plan(data["plan"], rows)
    p["title"], p["story"], p["avoid"] = title, story, avoid
    interview.save(proj, data)
    return _interview_outputs(proj, "Changes saved. Click **Write storyboard** when you're happy.")


def plan_clear(proj):
    if proj:
        interview.clear(proj)
    return _interview_outputs(proj, "Interview cleared. Start again, or just write the storyboard from your idea.")


@stoppable
def apply_art_style(proj, art_style, choice=None, progress=gr.Progress()):
    if not proj:
        raise gr.Error("Analyze a song first (step 1).")
    sb = sbm.load(proj)
    if not sb:
        raise gr.Error("Write a storyboard first (step 2).")
    pictureai.remember(proj, choice=choice, art_style=art_style)
    pictureai.for_project(proj, art_style)
    n = len(sb["shots"])
    tr = jobstatus.track(progress, "New art style", [("Drawing the preview pictures", jobstatus.speed("forge_start")
                                                      + n * jobstatus.speed("preview"), "preview", n)])
    sbm.restyle(proj, sb, art_style, progress=tr)
    return _storyboard_outputs(proj, status=f"All previews redrawn in the style **{art_style}** with "
                                           f"**{pictureai.label(pictureai.for_project(proj, art_style))}**.")


# ====================== Step 3: storyboard ======================
ALL_PARTS = "All parts"
CHECK_OK = 6  # AI check score below this = marked ⚠


def _shot_label(s):
    return f"#{s['id'] + 1}"


def _gallery(sb, ids=None, ticked=None):
    items = []
    for s in sb["shots"]:
        if ids is not None and s["id"] not in ids:
            continue
        tick = "✅ " if ticked and s["id"] in ticked else ""
        moving = "🎬 " if s.get("clip") else ""
        moving += "🌱 " if sbm.has_change(s) else ""
        moving += "➡ " if s.get("flow") else ""
        moving += f"⚠ {s['colour_note']} · " if s.get("colour_note") else ""
        chk = s.get("check") or {}
        warn = f"⚠ {chk.get('problems', '')[:80]} · " if chk and chk.get("score", 10) < CHECK_OK else ""
        like = "".join(f"👤 {name} {sc}/10 · " for name, (sc, _) in (s.get("likeness") or {}).items())
        cap = (f"{tick}{moving}{warn}{like}#{s['id'] + 1}  {_fmt(s['start'])}  ·  part {s['section'] + 1} {s['energy']}  ·  "
               f"{s.get('description', '')}")
        items.append((s.get("preview") or str(NOT_DRAWN), cap))
    return items


def _section_choices(proj):
    a = an.load(Path(proj) / "analysis.json")
    return [f"{i + 1}: part {s['label']}, {s['energy']}, {_fmt(s['start'])}-{_fmt(s['end'])}"
            for i, s in enumerate(a["sections"])]


def _view_ids(sb, view):
    if not view or view == ALL_PARTS:
        return [s["id"] for s in sb["shots"]]
    idx = int(view.split(":")[0]) - 1
    return [s["id"] for s in sb["shots"] if s["section"] == idx]


def _part_card(proj, sb, view):
    if not sb:
        return ""
    oks = set(sb.get("parts_ok", []))
    if not view or view == ALL_PARTS:
        n = len(sb["outline"]["sections"])
        flagged = sum(1 for s in sb["shots"] if (s.get("check") or {}).get("score", 10) < CHECK_OK)
        return (f"**{len(oks)} of {n} parts marked as good.** Tip: pick one part at a time above, check its "
                f"shots, then click **✔ This part looks good**." + (f" ⚠ {flagged} shot{'s were' if flagged != 1 else ' was'} "
                                                                    f"flagged by the AI check." if flagged else ""))
    idx = int(view.split(":")[0]) - 1
    o = sb["outline"]["sections"][idx]
    a = an.load(Path(proj) / "analysis.json")
    sung = sbm._section_lyrics(a, lyr.load(proj), idx)
    lines = [f"### Part {idx + 1} {'✔' if idx in oks else ''}", f"**What happens:** {o.get('scene', '')}"]
    if o.get("key_image"):
        lines.append(f"**Key image:** {o['key_image']}")
    if o.get("motif"):
        lines.append(f"**Repeating motif:** {o['motif']}")
    lines.append(f"**Where:** {o.get('location', '')} · **Who:** {', '.join(o.get('characters', [])) or '-'}")
    if sung:
        lines.append(f"**Sung here:** *{sung[:300]}*")
    return "\n\n".join(lines)


def _storyboard_outputs(proj, status=None, view=None):
    """gallery, outline markdown, section dropdown, status, art style, visible shot ids, part view, ticks,
    part card"""
    sb = sbm.load(proj) if proj else None
    secs = _section_choices(proj) if proj else []
    if not sb:
        return ([], "*No storyboard yet. Fill in step 2 and click **Write storyboard**.*",
                gr.update(choices=secs, value=None), status or "", gr.update(), [],
                gr.update(choices=[ALL_PARTS] + secs, value=ALL_PARTS), gr.update(choices=[], value=[]), "")
    view = view if view in [ALL_PARTS] + secs else ALL_PARTS
    ids = _view_ids(sb, view)
    o = sb["outline"]
    lines = [f"### {o.get('title', 'Untitled')}", f"*Style:* {o.get('visual_style', '')}"]
    if o.get("story"):
        lines.append(f"*Story:* {o['story']}")
    if o.get("motifs"):
        lines.append(f"*Repeating motifs:* {'; '.join(o['motifs'])}")
    lines.append("")
    for i, s in enumerate(o["sections"]):
        who = ", ".join(s.get("characters", [])) or "-"
        lines.append(f"**{i + 1}.** {s.get('scene', '')}  \n  *Where:* {s.get('location', '')}  ·  *Who:* {who}"
                     + (f"  \n  *Key image:* {s['key_image']}" if s.get("key_image") else ""))
    drawn = sum(1 for s in sb["shots"] if s.get("preview"))
    finals = sum(1 for s in sb["shots"] if s.get("image"))
    clips = sum(1 for s in sb["shots"] if s.get("clip"))
    st = status or (f"{drawn}/{len(sb['shots'])} previews drawn · {finals}/{len(sb['shots'])} final pictures made · "
                    f"{clips} moving clips · art style: {sb.get('art_style') or sbm.FROM_REFS}.")
    ticks = [_shot_label(sb["shots"][i]) for i in ids]
    return (_gallery(sb, set(ids)), "\n\n".join(lines), gr.update(choices=secs, value=None), st,
            gr.update(value=sb.get("art_style") or sbm.FROM_REFS), ids,
            gr.update(choices=[ALL_PARTS] + secs, value=view), gr.update(choices=ticks, value=[]),
            _part_card(proj, sb, view))


def view_part(proj, view):
    return _storyboard_outputs(proj, view=view)


def part_ok(proj, view):
    sb = sbm.load(proj) if proj else None
    if not sb or not view or view == ALL_PARTS:
        raise gr.Error("Pick one part in 'Show' first.")
    idx = int(view.split(":")[0]) - 1
    oks = set(sb.get("parts_ok", []))
    oks.symmetric_difference_update({idx})
    sb["parts_ok"] = sorted(oks)
    sbm.save(proj, sb)
    return _storyboard_outputs(proj, view=view)


def tick_flagged(proj, ids):
    sb = sbm.load(proj)
    return [_shot_label(sb["shots"][i]) for i in ids if (sb["shots"][i].get("check") or {}).get("score", 10) < CHECK_OK]


def _ticked_ids(ticks):
    return {int(t.lstrip("#")) - 1 for t in ticks or []}


@stoppable
def redraw_ticked(proj, ticks, view, progress=gr.Progress()):
    ids = _ticked_ids(ticks)
    if not ids:
        raise gr.Error("Tick the shots to redraw first.")
    sb = sbm.load(proj)
    tr = jobstatus.track(progress, "Redrawing shots", [("Drawing new versions", jobstatus.speed("preview") * len(ids)
                                                        + (0 if forge.is_running() else jobstatus.speed("forge_start")),
                                                        "preview", len(ids))])
    sbm.make_previews(proj, sb, ids=ids, new_seed=True, progress=tr)
    for i in ids:
        sb["shots"][i].pop("check", None)
    sbm.save(proj, sb)
    return _storyboard_outputs(proj, status=f"{len(ids)} shots redrawn.", view=view)


@stoppable
def check_all(proj, view, best_of=False, progress=gr.Progress()):
    sb = sbm.load(proj) if proj else None
    if not sb:
        raise gr.Error("Write a storyboard first.")
    _need_llm()
    ids = set(_view_ids(sb, view))
    n = len(ids)
    tr = jobstatus.track(progress, "AI picture check", [("AI checks every picture", n * jobstatus.speed("check")
                                                         + n * 0.2 * (jobstatus.speed("preview") + jobstatus.speed("check")),
                                                         "check", n)])
    watchdog.set_resume({"kind": "check", "project": str(proj), "best_of": bool(best_of)},
                        lambda: _continue_check(proj, best_of, tr, view))
    n, redrawn, bad = sbm.check_and_fix(proj, sb, ids=ids, progress=tr, best_of=bool(best_of))
    return _storyboard_outputs(proj, status=f"Checked {n} pictures, redrew {redrawn}."
                               + (f" ⚠ {len(bad)} still look off (marked ⚠)." if bad else " All look fine now."),
                               view=view)


@stoppable
def draw_missing(proj, view, progress=gr.Progress()):
    sb = sbm.load(proj) if proj else None
    if not sb:
        raise gr.Error("Write a storyboard first.")
    n = sum(1 for s in sb["shots"] if not s.get("preview"))
    if not n:
        return _storyboard_outputs(proj, status="All previews are already drawn.", view=view)
    tr = jobstatus.track(progress, "Drawing previews", [("Drawing the preview pictures", jobstatus.speed("forge_start")
                                                         + n * jobstatus.speed("preview"), "preview", n)])
    watchdog.set_resume({"kind": "previews", "project": str(proj), "ai_check": False, "best_of": False})
    sbm.make_previews(proj, sb, progress=tr)
    return _storyboard_outputs(proj, status=f"{n} missing previews drawn.", view=view)


CLICK_OPENS = "Opens it to edit"
CLICK_TICKS = "Ticks it for redrawing"


def gallery_click(proj, ids, mode, ticks, evt: gr.SelectData):
    """Clicking a picture in the storyboard: open it for editing, or (tick mode) tick/untick it."""
    if mode != CLICK_TICKS:
        return (*select_shot(proj, ids, evt), gr.update(), gr.update())
    sb = sbm.load(proj)
    sid = ids[evt.index] if ids else evt.index
    lab = _shot_label(sb["shots"][sid])
    ticks = list(ticks or [])
    ticks = [t for t in ticks if t != lab] if lab in ticks else ticks + [lab]
    skip = (gr.update(),) * 15
    return (*skip, gr.update(value=ticks), _gallery(sb, set(ids) if ids else None, _ticked_ids(ticks)))


def show_ticks(proj, ids, ticks):
    sb = sbm.load(proj) if proj else None
    return _gallery(sb, set(ids) if ids else None, _ticked_ids(ticks)) if sb else gr.update()


def select_shot(proj, ids, evt: gr.SelectData):
    sb = sbm.load(proj)
    return _shot_fields(sb, sb["shots"][ids[evt.index] if ids else evt.index])


def _shot_fields(sb, s):
    """The shot editor (step 3) filled in for shot s."""
    info = (f"**Shot #{s['id'] + 1}** · {_fmt(s['start'])}–{_fmt(s['end'])} ({s['end'] - s['start']:.1f} s) · "
            f"section {s['section'] + 1} ({s['energy']}) · characters: {', '.join(s.get('characters', [])) or '-'}")
    clip = s.get("clip") if s.get("clip") and Path(s["clip"]).exists() else None
    if s.get("colour_note"):
        info += f" · ⚠ {s['colour_note']}"
    return (s["id"], info, s.get("description", ""), s.get("prompt", ""), s.get("preview") or str(NOT_DRAWN),
            sbm.full_prompt(sb, s), motion.motion_prompt(s), s.get("motion_choice", "Auto"), clip,
            *_look_fields(s))


def _look_fields(s):
    """The shot's colour / change-over-time boxes and its 'after' picture."""
    after = s.get("change_preview") if s.get("change_preview") and Path(s["change_preview"]).exists() else None
    return (sbm.WORLDS.get(s.get("world") or "style", sbm.WORLDS["style"]), s.get("change_to", ""),
            sbm.AFTER_WORLDS.get(s.get("change_world") or "same", sbm.AFTER_WORLDS["same"]),
            gr.update(value=after, visible=bool(after)), bool(s.get("flow")),
            TRANSITIONS.get(s.get("transition") or "cut", TRANSITIONS["cut"]))


TRANSITIONS = {"cut": "Cut", "crossfade": "Dissolve", "prism": "Prism echo (70s)", "fade_in": "Fade in from black"}


def save_shot_transition(proj, shot_id, label):
    """How the open shot starts: cut, dissolve, prism echo or fade in."""
    if not proj or shot_id is None or shot_id < 0:
        return
    key = {v: k for k, v in TRANSITIONS.items()}.get(label)
    sb = sbm.load(proj)
    s = sb["shots"][int(shot_id)]
    if key and s.get("transition") != key:
        s["transition"] = key
        sbm.save(proj, sb)


def save_shot_flow(proj, shot_id, on):
    """'Flows into the next shot' for the open shot (its clip then ends on the next shot's picture)."""
    if not proj or shot_id is None or shot_id < 0:
        return gr.update()
    sb = sbm.load(proj)
    s = sb["shots"][int(shot_id)]
    if bool(s.get("flow")) != bool(on):
        s["flow"] = bool(on)
        sbm.save(proj, sb)
    return gr.update()


def save_shot_look(proj, shot_id, world, change, change_world):
    """Store the colour / change-over-time choices of the open shot (they show after Save & redraw)."""
    if not proj or shot_id is None or shot_id < 0:
        return
    sb = sbm.load(proj)
    s = sb["shots"][int(shot_id)]
    key = {v: k for k, v in sbm.WORLDS.items()}.get(world, "style")
    after = {v: k for k, v in sbm.AFTER_WORLDS.items()}.get(change_world, "same")
    change = (change or "").strip()
    if (s.get("world") or "style", s.get("change_to", ""), s.get("change_world") or "same") != (key, change, after):
        s["world"], s["change_to"], s["change_world"] = key, change, after
        sbm.save(proj, sb)


def _save_shot_text(proj, shot_id, desc, prompt, move, choice):
    if shot_id is None or shot_id < 0:
        raise gr.Error("Click a shot in the storyboard first.")
    sb = sbm.load(proj)
    s = sb["shots"][int(shot_id)]
    move = (move or "").strip()
    old_move = (s.get("motion") or "").strip()
    if (prompt or "").strip() != (s.get("prompt") or "").strip() and old_move and move == old_move:
        # the picture text changed but the movement text didn't: the old movement ("the guitarist shreds
        # the guitar") would make the video AI bring back what was taken out of the picture
        move = ""
        s["motion_follows_picture"] = True
        gr.Info("The movement text was written for the old picture, so it was cleared: the video AI now "
                "follows your new picture text. Write a new movement if you like.")
    s["description"], s["prompt"] = desc, prompt
    s["motion"], s["motion_choice"] = move, choice or "Auto"
    sbm.save(proj, sb)
    return sb, s


def _redraw(proj, shot_id, desc, prompt, move, choice, ids, new_seed, progress):
    sb, s = _save_shot_text(proj, shot_id, desc, prompt, move, choice)
    tr = jobstatus.track(progress, f"Shot #{s['id'] + 1}",
                         [("Drawing the picture", jobstatus.speed("preview")
                           + (0 if forge.is_running() else jobstatus.speed("forge_start")))])
    sbm.make_previews(proj, sb, ids={s["id"]}, new_seed=new_seed, progress=tr)
    sb = sbm.load(proj)
    s = sb["shots"][int(shot_id)]
    s.pop("check", None)
    sbm.save(proj, sb)
    return (s.get("preview"), sbm.full_prompt(sb, s), _gallery(sb, set(ids) if ids else None), None,
            _look_fields(s)[3], s.get("motion", ""))


@stoppable
def save_and_redraw(proj, shot_id, desc, prompt, move, choice, ids, progress=gr.Progress()):
    return _redraw(proj, shot_id, desc, prompt, move, choice, ids, False, progress)


@stoppable
def another_version(proj, shot_id, desc, prompt, move, choice, ids, progress=gr.Progress()):
    return _redraw(proj, shot_id, desc, prompt, move, choice, ids, True, progress)


@stoppable
def make_shot_clip(proj, shot_id, desc, prompt, move, choice, ids, speed=None, progress=gr.Progress()):
    """Make (or remake) the moving clip of one shot, to try out the movement."""
    if not motion.available():
        raise gr.Error(f"FramePack wasn't found at {motion.FP_ROOT}.")
    sb, s = _save_shot_text(proj, shot_id, desc, prompt, move, choice)
    if not s.get("preview") and not s.get("image"):
        raise gr.Error("Draw this shot first.")
    if s.get("motion_choice", "Auto") == "Auto" and not motion.wants_motion(s, motion.MODES[1]):
        s["motion_choice"] = "Always"  # you made a clip for it, so use it even if it's not a heavy shot
    jobs, _, _ = motion.plan_fit(proj, sb, "Every shot", kinds=("wide",), ids={s["id"]}, quality=speed)
    sbm.save(proj, sb)
    if jobs:
        steps = motion.steps_for(speed)
        est = motion.estimate(jobs, steps)
        load = jobstatus.speed("framepack_load")
        tr = jobstatus.track(progress, f"Moving clip of shot #{s['id'] + 1}",
                             [("Loading the video AI", load), ("Making the moving clip", max(est - load, 60))])
        with sbm.GPU_LOCK:
            made, failed = motion.make_clips(proj, sb, jobs, sbm.save, progress=tr, steps=steps,
                                             on_loaded=lambda: tr.stage("Making the moving clip"))
        if failed:
            raise gr.Error("The video AI failed: " + failed[0])
    sb = sbm.load(proj)
    s = sb["shots"][int(shot_id)]
    return s.get("clip"), _gallery(sb, set(ids) if ids else None), s.get("motion_choice", "Auto"), s.get("motion", "")


def save_shot_motion(proj, shot_id, desc, prompt, move, choice, ids):
    sb, s = _save_shot_text(proj, shot_id, desc, prompt, move, choice)
    return _gallery(sb, set(ids) if ids else None), s.get("motion", "")


# ---- changing the shot list (post-render editing; Make video then only redraws the changed parts) ----
def _shot_list_changed(proj, view, sid, msg):
    """Storyboard view + shot editor after the shot list changed."""
    sb = sbm.load(proj)
    sid = min(max(int(sid), 0), len(sb["shots"]) - 1)
    gr.Info(msg)
    return (*_storyboard_outputs(proj, view=view), *_shot_fields(sb, sb["shots"][sid]))


def _shot_to_edit(proj, shot_id):
    if not proj or shot_id is None or shot_id < 0:
        raise gr.Error("Click a shot in the storyboard first.")
    sb = sbm.load(proj)
    if not sb or int(shot_id) >= len(sb["shots"]):
        raise gr.Error("Click a shot in the storyboard first.")
    return sb, int(shot_id)


def own_picture_for_shot(proj, shot_id, view, picture):
    sb, i = _shot_to_edit(proj, shot_id)
    if not picture:
        raise gr.Error("Pick a picture first.")
    try:
        sbm.use_own_picture(proj, sb, i, _pic_paths([picture])[0])
    except OSError:
        raise gr.Error("That file couldn't be opened as a picture.")
    sbm.save(proj, sb)
    return _shot_list_changed(proj, view, i, f"Shot #{i + 1} now shows your picture (also in 9:16). "
                                             "Make video redraws only that part of the video.")


def swap_shot(proj, shot_id, view, other):
    sb, i = _shot_to_edit(proj, shot_id)
    try:
        j = int(str(other).strip().lstrip("#")) - 1
    except (TypeError, ValueError):
        j = -1
    if not 0 <= j < len(sb["shots"]) or j == i:
        raise gr.Error(f"Type the number of another shot (1 to {len(sb['shots'])}).")
    sbm.swap_shots(sb, i, j)
    sbm.save(proj, sb)
    return _shot_list_changed(proj, view, j, f"Shots #{i + 1} and #{j + 1} swapped places (the cuts stay on the "
                                             f"same beats). Showing #{j + 1}, where this shot is now.")


def split_shot(proj, shot_id, view):
    sb, i = _shot_to_edit(proj, shot_id)
    a = an.load(Path(proj) / "analysis.json")
    try:
        new = sbm.split_shot(sb, i, a)
    except ValueError as e:
        raise gr.Error(str(e))
    sbm.save(proj, sb)
    return _shot_list_changed(proj, view, new, f"Shot #{i + 1} is now two shots (#{i + 1} and #{new + 1}). "
                                               f"The second half shows the same picture: click 'Try another "
                                               f"version' or change its instructions.")


def remove_shot(proj, shot_id, view):
    sb, i = _shot_to_edit(proj, shot_id)
    try:
        sbm.remove_shot(sb, i)
    except ValueError as e:
        raise gr.Error(str(e))
    sbm.save(proj, sb)
    return _shot_list_changed(proj, view, max(i - 1, 0), f"Shot #{i + 1} removed; the shot next to it fills its "
                                                         f"time. The shots after it moved up one number.")


@stoppable
def rewrite_section(proj, section_choice, notes, progress=gr.Progress()):
    if not section_choice:
        raise gr.Error("Pick a section to rewrite.")
    idx = int(section_choice.split(":")[0]) - 1
    sb = sbm.load(proj)
    a = an.load(Path(proj) / "analysis.json")
    n = sum(1 for s in sb["shots"] if s["section"] == idx)
    tr = jobstatus.track(progress, f"Rewriting part {idx + 1}",
                         [("Writing the shots", jobstatus.speed("section") + 20),
                          ("Drawing the preview pictures", jobstatus.speed("forge_start") + n * jobstatus.speed("preview"),
                           "preview", n)])
    ids = sbm.rewrite_section(proj, a, sb, idx, notes or "", lyric_lines=lyr.load(proj), progress=tr)
    tr.stage("Drawing the preview pictures")
    sb = sbm.load(proj)
    sbm.make_previews(proj, sb, ids=set(ids), progress=tr)
    return _storyboard_outputs(proj, status=f"Part {idx + 1} rewritten and redrawn.", view=section_choice)


# ====================== Step 4: video ======================
LIMIT_FIT = "Fit the deadline"


def _settings_dict(outputs, quality, motion_mode, motion_speed, short_len, short_start, film, atmosphere, facefix_on):
    return {"outputs": outputs or [], "quality": quality, "motion_mode": motion_mode, "motion_speed": motion_speed,
            "short_len": short_len, "short_start": short_start, "film": film, "atmosphere": atmosphere,
            "facefix": bool(facefix_on), "limit_secs": None}


def _limit_secs(proj, sb, a, st, motion_limit, ready_by):
    if motion_limit == LIMIT_FIT:
        avail = videoplan.seconds_until(ready_by)
        return None if avail is None else videoplan.fit_clips(proj, sb, a, st, avail * 0.95)
    return motion.TIME_LIMITS.get(motion_limit)


def video_estimate(proj, source, outputs, quality, short_len, short_start, motion_mode, motion_speed, motion_limit,
                   ready_by, film, atmosphere, facefix_on):
    if not proj or not outputs:
        return ""
    sb = sbm.load(proj)
    pictureai.for_project(proj)  # picture speed of this project's model
    if not sb or not source.startswith("AI"):
        return ""
    a = an.load(Path(proj) / "analysis.json")
    st = _settings_dict(outputs, quality, motion_mode, motion_speed, short_len, short_start, film, atmosphere,
                        facefix_on)
    st["limit_secs"] = _limit_secs(proj, sb, a, st, motion_limit, ready_by)
    p = videoplan.plan(proj, sb, a, st)
    txt = videoplan.describe(p, st)
    avail = videoplan.seconds_until(ready_by)
    if avail is not None and p["total"] > avail:
        txt += (f"\n\n⚠ That's **later than your deadline** ({ready_by.replace('Ready by ', '')}). Click "
                f"**✨ Best settings for this deadline**.")
    if not motion.available() and not motion_mode.startswith("Off"):
        txt += f"\n\n⚠️ FramePack wasn't found at `{motion.FP_ROOT}`, so shots won't move."
    return txt


def pick_best(proj, ready_by, source, outputs, quality, short_len, short_start, motion_mode, motion_speed,
              film, atmosphere, facefix_on):
    sb = sbm.load(proj) if proj else None
    if not sb:
        raise gr.Error("Write a storyboard first.")
    pictureai.for_project(proj)  # picture speed of this project's model
    if not ready_by or ready_by == "No deadline":
        raise gr.Error("Pick when the video must be ready first.")
    a = an.load(Path(proj) / "analysis.json")
    st = _settings_dict(outputs, quality, motion_mode, motion_speed, short_len, short_start, film, atmosphere,
                        facefix_on)
    best, why = videoplan.best_settings(proj, sb, a, st, ready_by)
    limit = "No limit" if best.get("limit_secs") is None else LIMIT_FIT
    gr.Info("✨ " + why.replace("**", ""))
    return best["quality"], best["motion_speed"], limit


def _song_name(proj):
    return re.sub(r"_\d{8}_\d{6}$", "", Path(proj).name).replace("_", " ")


def _make_video(proj, source, own_images, outputs, quality, pace, effects, grain, grade, short_len, short_start,
                lyric_style, lyric_mode, motion_mode, lyric_which, title, subtitle, title_where, motion_speed,
                motion_limit, ready_by, film, atmosphere, facefix_on, progress):
    if not proj:
        raise gr.Error("Analyze a song first (step 1).")
    pictureai.for_project(proj)  # picture speed of this project's model
    if not outputs:
        raise gr.Error("Pick at least one video to make.")
    proj = Path(proj)
    a = an.load(proj / "analysis.json")
    a["audio_path"] = _song_path(proj)  # older projects stored a relative path
    draft = quality.startswith("Draft")
    enhance = quality == QUALITY_ENHANCE
    started = time.time()
    notes = []
    st = _settings_dict(outputs, quality, motion_mode, motion_speed, short_len, short_start, film, atmosphere,
                        facefix_on)

    if source.startswith("AI"):
        sb = sbm.load(proj)
        if not sb:
            raise gr.Error("There's no storyboard yet. Write one in steps 2-3, or pick 'My own pictures'.")
        st["limit_secs"] = _limit_secs(proj, sb, a, st, motion_limit, ready_by)
        plan = videoplan.plan(proj, sb, a, st)
        err = jobstatus.check_space(plan["gb"])
        if err:
            raise gr.Error(err)
        tr = jobstatus.track(progress, f"Making the video ({quality.split(' (')[0]})", plan["stages"])
        labels = [s[0] for s in plan["stages"]]
        need_tall = any(o.startswith("9:16") for o in outputs)
        t_ids = None if videoplan.TALL_FULL in outputs else videoplan.tall_ids(sb, a, outputs, short_len, short_start)
        moving = not motion_mode.startswith("Off") and motion.available()
        pics = "Drawing the full-quality pictures"
        if not draft:
            if pics in labels:
                tr.stage(pics)
            sb = sbm.make_finals(proj, sb, tall=need_tall, wide=videoplan.WIDE in outputs or not need_tall,
                                 tall_ids=t_ids, progress=tr, enhance=enhance, facefix=facefix_on)
        elif moving:  # draft: vertical pictures only for the moving shots that need a vertical clip
            if pics in labels:
                tr.stage(pics)
            mv = motion.moving_ids(sb, motion_mode)
            ids = {i for i in (t_ids if t_ids is not None else {s["id"] for s in sb["shots"]})
                   if i in mv} if need_tall else set()
            sb = sbm.make_finals(proj, sb, wide=False, tall=True, progress=tr, ids=ids)
        if moving:  # clips made in a draft are reused by the final (same picture seed + movement)
            jobs, _, left_out = videoplan.motion_jobs(proj, sb, a, st, limit=st["limit_secs"])
            if left_out:
                notes.append(f"{left_out} quieter shots stayed moving pictures to fit the time limit.")
            sbm.save(proj, sb)
            if jobs:
                tr.stage("Making the moving clips", est=motion.estimate(jobs, motion.steps_for(motion_speed)))
                with sbm.GPU_LOCK:
                    made, failed = motion.make_clips(proj, sb, jobs, sbm.save, progress=tr,
                                                     steps=motion.steps_for(motion_speed))
                notes.append(f"{made} moving clips made.")
                if failed:
                    notes.append(f"{len(failed)} clips failed (those shots stay still pictures): "
                                 + "; ".join(failed[:3]))
            sb = sbm.load(proj)
            if enhance:
                if forge.upscaler_available():
                    if "Sharpening the moving clips" in labels or jobs:
                        tr.stage("Sharpening the moving clips")
                    ids = motion.moving_ids(sb, motion_mode)
                    with sbm.GPU_LOCK:
                        n_hq = motion.enhance_clips(proj, sb, sbm.save, ids=ids, progress=tr)
                    if n_hq:
                        notes.append(f"{n_hq} moving clips AI-sharpened.")
                    sb = sbm.load(proj)
                else:
                    notes.append("Moving clips were not AI-sharpened: the Real-ESRGAN upscaler isn't installed.")
        shots = [dict(s) for s in sb["shots"]]
        mv = motion.moving_ids(sb, motion_mode)
        for s in shots:
            if draft or not s.get("image"):
                s["image"] = s.get("preview")
                s["change_image"] = s.get("change_preview")  # change-over-time: the "after" preview
            if s["id"] not in mv:
                s["clip"] = s["clip_tall"] = s["clip_hq"] = s["clip_tall_hq"] = None
        sbm.sync_keep_colour(proj, sb)
        n_key = sbm.key_clips(sb, shots, progress=tr)
        if n_key:
            notes.append(f"{n_key} moving clips: only the 'keep in colour' characters kept their colour.")
        n_change = sum(1 for s in shots if sbm.has_change(s) and (s.get("change_image") or s.get("change_image_tall")))
        if n_change:
            notes.append(f"{n_change} shots change over time (🌱).")
        if draft:
            notes.append("Draft uses the preview pictures for shots that don't move.")
        n_moving = sum(1 for s in shots if s.get("clip"))
        if n_moving:
            notes.append(f"{n_moving} shots move (🎬).")
    else:
        tr = jobstatus.track(progress, "Making the video (own pictures)",
                             [("Rendering", a["duration"] * 30 * jobstatus.speed("render_frame") * len(outputs))])
        paths = []
        img_dir = proj / "images"
        img_dir.mkdir(exist_ok=True)
        for f in own_images or []:
            p = Path(f if isinstance(f, str) else f.name)
            dst = img_dir / p.name
            if not dst.exists():
                shutil.copy(p, dst)
            paths.append(str(dst))
        shots = planner.assign_images(planner.plan_shots(a, pace=pace), paths, a["sections"])
        if not paths:
            notes.append("No pictures were added, so placeholder backgrounds were used.")
    (proj / "shots_used.json").write_text(json.dumps(shots, indent=1))
    jobstatus.health()

    tag = "draft" if draft else "final"
    timed = lyr.load(proj) if lyric_style != "Off" else None
    if lyric_style != "Off" and not timed:
        notes.append("No timed lyrics in this project, so no lyrics were shown.")
    if timed and lyric_which.startswith("Only"):
        n_all = len(timed)
        timed = [l for l in timed if lyr.is_sure(l)]
        notes.append(f"Lyrics: {len(timed)} of {n_all} lines shown (only the sure ones).")
    common = dict(hq=enhance, draft=draft, effects=effects, grain=grain, grade=grade, progress=tr,
                  lyrics=timed, lyric_style=lyric_style, lyric_mode=lyric_mode, film=film, atmosphere=atmosphere,
                  title=(title or "").strip() or _song_name(proj), subtitle=subtitle or "",
                  title_start="At the start" in (title_where or []), title_end="At the end" in (title_where or []))
    wide = tall = short = None
    parts_dir = proj / "render_parts"  # kept 10-second parts: the next render only redraws what changed

    def stage(label, fmt=None):
        if not source.startswith("AI"):
            return
        st_ = next((x for x in plan["stages"] if x[0] == label), None)
        if fmt and st_:  # only the changed parts are drawn: scale the estimate (and the learned speed units)
            share = render.changed_share(a, shots, fmt, parts_dir, **{k: v for k, v in common.items()
                                                                        if k != "progress"})
            tr.stage(label, st_[1] * share + 5, (st_[3] or 0) * share)
        else:
            tr.stage(label)

    def reused(name, stats):
        if stats.get("parts") and stats["redrawn"] < stats["parts"]:
            notes.append(f"{name}: {stats['redrawn']} of {stats['parts']} parts drawn again "
                         f"(the rest hadn't changed, so it was reused).")
    if videoplan.WIDE in outputs:
        stage("Rendering the 16:9 video", "16:9 (YouTube)")
        rs = {}
        wide = render.render(a, shots, proj / f"video_16x9_{tag}.mp4", fmt="16:9 (YouTube)", parts_dir=parts_dir,
                             stats=rs, **common)
        reused("16:9 video", rs)
    if videoplan.TALL_FULL in outputs:
        stage("Rendering the 9:16 video", "9:16 (Shorts)")
        rs = {}
        tall = render.render(a, shots, proj / f"video_9x16_{tag}.mp4", fmt="9:16 (Shorts)", parts_dir=parts_dir,
                             stats=rs, **common)
        reused("9:16 video", rs)
    if videoplan.SHORT in outputs:
        stage("Rendering the Shorts clip")
        start, end = videoplan.short_window(a, short_len, short_start)
        short = render.render(a, shots, proj / f"short_{tag}_{int(start)}s.mp4", fmt="9:16 (Shorts)",
                              t_start=start, t_end=end, **common)
    took = time.time() - started
    msg = f"✅ Done in {int(took // 3600)} h {int(took % 3600 // 60)} min — {len(shots)} shots. Files are in `{proj}`"
    return wide, tall, short, "\n\n".join([msg] + notes)


@stoppable
def make_video(proj, source, own_images, outputs, quality, pace, effects, grain, grade, short_len, short_start,
               lyric_style, lyric_mode, motion_mode, lyric_which, title, subtitle, title_where, motion_speed,
               motion_limit, ready_by, film, atmosphere, facefix_on, progress=gr.Progress()):
    values = [source, outputs, quality, grade, effects, grain, short_len, short_start, lyric_style, lyric_mode,
              lyric_which, title_where, title, subtitle, motion_mode, motion_speed, motion_limit, ready_by, film,
              atmosphere, facefix_on]
    if proj:
        _save_settings(proj, values)  # remembered for next time (and for ▶ Continue)
        watchdog.set_resume({"kind": "video", "project": str(proj), "pace": pace})
    try:
        out = _make_video(proj, source, own_images, outputs, quality, pace, effects, grain, grade, short_len,
                          short_start, lyric_style, lyric_mode, motion_mode, lyric_which, title, subtitle,
                          title_where, motion_speed, motion_limit, ready_by, film, atmosphere, facefix_on, progress)
    except stopper.Stopped as e:
        if e.why == "pause" and proj:
            _save_settings(proj, values, paused=True)
            jobstatus.end("paused", "Paused: safe to shut down the PC.")
            return (None, None, None, "⏸ **Paused.** It's safe to shut down the PC now. Next time: open this "
                                      "project at the top and click **▶ Continue** (your settings come back by "
                                      "themselves). Everything finished so far is kept.", gr.update(visible=False))
        raise
    return (*out, gr.update(visible=False))



# ====================== Clean up ======================
def cleanup_view(name):
    """(parts checkbox update, info text, hide confirm)"""
    if not name or not (PROJECTS / name).exists():  # (keeps the last message, e.g. "... freed")
        return gr.update(choices=[], value=[]), gr.update(), gr.update(visible=False)
    sz = cleanup.sizes(PROJECTS / name)
    choices = [(f"{lab} ({cleanup.fmt_size(sz[lab])})", lab) for lab in cleanup.PARTS if sz[lab] > 0]
    total = sum(cleanup._size(p) for p in PROJECTS.iterdir() if p.is_dir())
    info = (f"**{name}** uses **{cleanup.fmt_size(sz['Whole project'])}**. "
            f"All projects together: {cleanup.fmt_size(total)}.")
    return gr.update(choices=choices, value=[]), info, gr.update(visible=False)


def cleanup_ask(name, parts, what):
    if not name:
        raise gr.Error("Pick a project first.")
    if what == "project":
        q = (f"Delete the whole project **{name}** for good, finished videos included? "
             f"This can't be undone.")
    else:
        if not parts:
            raise gr.Error("Tick the parts to delete first.")
        q = f"Delete **{', '.join(parts)}** of **{name}** for good? This can't be undone."
        if "Storyboard previews" in parts or "Full-quality pictures" in parts:
            q += " (The story stays; deleted pictures are drawn again if you make a video later.)"
    return q, gr.update(visible=True), what


def cleanup_do(name, parts, what, current):
    """Returns (clean_dd, parts, info, confirm, projects_dd)."""
    if sbm.GPU_LOCK.locked():
        raise gr.Error("Something is still being made. Press ⏹ Stop first, then clean up.")
    proj = PROJECTS / name
    is_open = bool(current) and Path(current).resolve() == proj.resolve()
    if what == "project":
        freed = cleanup.delete_project(proj)
        msg = f"🧹 Deleted **{name}** — {cleanup.fmt_size(freed)} freed."
        if is_open:
            msg += " It was the open project: open another one (or analyze a song) before going on."
        choices = _project_choices()
        return (gr.update(choices=choices, value=None), gr.update(choices=[], value=[]), msg,
                gr.update(visible=False), gr.update(choices=choices, value=None))
    freed = cleanup.delete(proj, parts)
    upd, info, hide = cleanup_view(name)
    return gr.update(), upd, f"🧹 {cleanup.fmt_size(freed)} freed. " + info, hide, gr.update()


# ====================== UI ======================
CSS = """
.gradio-container {max-width: 1280px !important; margin: auto;}
#storyboard .caption-label {white-space: normal !important;}
#rm-panel-wrap {position: fixed !important; right: 14px; bottom: 14px; width: 390px; z-index: 1000;
                padding: 0 !important; background: transparent !important; border: none !important;}
.rm-panel {background: #18181b; border: 1px solid #52525b; border-radius: 10px; padding: 10px 12px;
           box-shadow: 0 6px 24px rgba(0,0,0,.6); font-size: 13px; color: #e4e4e7; line-height: 1.35;}
.rm-panel.idle {display: none;}
#rm-guard-wrap {position: fixed !important; left: 14px; bottom: 14px; width: 360px; z-index: 1000;
               padding: 0 !important; background: transparent !important; border: none !important;}
.rm-guard .ok {color: #4ade80; font-weight: 700;}
.rm-guard .health div {margin: 1px 0;}
.rm-panel .t {font-weight: 700; font-size: 14px; margin-bottom: 4px;}
.rm-panel .bar {height: 9px; background: #27272a; border-radius: 5px; overflow: hidden; margin: 3px 0 5px;}
.rm-panel .fill {height: 100%; background: #dc2626; transition: width .8s;}
.rm-panel .fill.stage {background: #f59e0b;}
.rm-panel .muted {color: #a1a1aa; font-size: 12px;}
.rm-panel .do {margin: 3px 0; color: #fafafa;}
.rm-panel .st {font-size: 11.5px; color: #a1a1aa; margin: 4px 0;}
.rm-panel .st b {color: #f59e0b;}
.rm-panel .warn {color: #fb923c; font-weight: 600;}
.rm-panel .health {border-top: 1px solid #3f3f46; margin-top: 6px; padding-top: 5px; font-size: 12px; color: #d4d4d8;}
"""

GRID_CSS = """
  .sheetgrid .bar {display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin: 4px 0 8px;}
  .sheetgrid .count {font-weight:700; color:#f87171;}
  .sheetgrid .hint {opacity:.75; font-size:.9em;}
  .sheetgrid button {padding:3px 10px; border-radius:6px; border:1px solid #555; background:#27272a; color:#eee; cursor:pointer;}
  .sheetgrid .tiles {display:grid; grid-template-columns: repeat(auto-fill, minmax(118px, 1fr)); gap:8px;}
  .sheetgrid .tile {border:3px solid #3f3f46; border-radius:8px; overflow:hidden; background:#111; position:relative;}
  .sheetgrid .tile.on {border-color:#22c55e;}
  .sheetgrid .tile img {width:100%; height:150px; object-fit:cover; display:block; cursor:zoom-in;}
  .sheetgrid .tile label {display:flex; align-items:center; gap:6px; padding:4px 6px; font-size:.85em; cursor:pointer;}
  .sheetgrid .tile input {width:18px; height:18px; accent-color:#22c55e; cursor:pointer;}
  .sheetgrid .big {position:fixed; inset:0; background:rgba(0,0,0,.88); z-index:3000; align-items:center;
                   justify-content:center; cursor:zoom-out;}
  .sheetgrid .big img {max-width:92vw; max-height:92vh;}
"""

GRID_JS = """
  const root = element.querySelector('.sheetgrid');
  let v = null;
  function build() {
    try { v = JSON.parse(props.value); } catch (e) { v = null; }
    if (!v || !v.pics || !v.pics.length) {
      root.innerHTML = '<i>No pictures yet: add pictures of your own above, or fill in Looks and Outfit and click 🎨 Make character sheet.</i>';
      return;
    }
    const n = v.pics.filter(p => p.checked).length;
    root.innerHTML = `<div class="bar"><span class="count">${n} ticked</span>
        <button class="all">Tick all</button><button class="none">Untick all</button>
        <span class="hint">Tick every picture where the face AND the outfit look right. Click a picture to see it big.</span></div>
      <div class="tiles">` + v.pics.map((p, i) => `<div class="tile ${p.checked ? 'on' : ''}" data-i="${i}">
        <img src="${p.url}" loading="lazy"><label><input type="checkbox" ${p.checked ? 'checked' : ''}> ${p.own ? 'yours · ' : ''}${p.kind}</label></div>`).join('')
      + `</div><div class="big" style="display:none"><img></div>`;
    root.querySelectorAll('.tile').forEach(t => {
      const i = +t.dataset.i;
      t.querySelector('input').onchange = (e) => { v.pics[i].checked = e.target.checked; save(); };
      t.querySelector('img').onclick = () => {
        const b = root.querySelector('.big'); b.querySelector('img').src = v.pics[i].url; b.style.display = 'flex'; };
    });
    root.querySelector('.big').onclick = (e) => { e.currentTarget.style.display = 'none'; };
    root.querySelector('.all').onclick = () => { v.pics.forEach(p => p.checked = true); save(); };
    root.querySelector('.none').onclick = () => { v.pics.forEach(p => p.checked = false); save(); };
  }
  async function save() {
    const paths = v.pics.filter(p => p.checked).map(p => p.path);
    root.querySelectorAll('.tile').forEach((t, i) => {
      t.classList.toggle('on', v.pics[i].checked); t.querySelector('input').checked = v.pics[i].checked; });
    root.querySelector('.count').textContent = paths.length + ' ticked (saving…)';
    const r = await server.set_ticks(JSON.stringify({project: v.project, slot: v.slot, paths: paths}));
    root.querySelector('.count').textContent = r;
    trigger('click');
  }
  build();
  watch('value', build);
"""


def _pct(x):
    return f"{max(0.0, min(1.0, x or 0)) * 100:.0f}"


def panel_html():
    """The floating status panel: what runs, bars, seconds running, time left, PC health."""
    s = jobstatus.snapshot()
    if not s:
        return "<div class='rm-panel idle'></div>"
    h = s["health"]
    parts = []
    if "gpu_temp" in h:
        parts.append(f"GPU {h['gpu_temp']}°C · {h.get('gpu_load', 0)}% · {h['vram'][0]:.1f}/{h['vram'][1]:.0f} GB")
    if "cpu" in h:
        parts.append(f"CPU {h['cpu']:.0f}% · RAM {h.get('ram', 0):.0f}%")
    parts.append(f"Disk {h['disk_free']:.0f} GB free")
    health = " &nbsp;|&nbsp; ".join(parts)
    warn = "".join(f"<div class='warn'>⚠ {w}</div>" for w in h.get("warn", []))
    if s["state"] == "running":
        ready = time.strftime("%H:%M", time.localtime(time.time() + s["left"]))
        stages = " → ".join((f"<b>{lab}</b>" if cur else (f"✓ {lab}" if done else lab))
                            for lab, done, cur in s["stages"]) if s["n_stages"] > 1 else ""
        return (f"<div class='rm-panel'><div class='t'>⏳ {s['title']}</div>"
                f"<div class='bar'><div class='fill' style='width:{_pct(s['overall'])}%'></div></div>"
                f"<div class='muted'>{_pct(s['overall'])}% · running {jobstatus.fmt(s['ran'])} · "
                f"about <b>{jobstatus.fmt(s['left'])}</b> left (ready ~{ready})</div>"
                + (f"<div class='st'>{stages}</div>" if stages else "")
                + f"<div class='do'>▶ {s['desc']}</div>"
                f"<div class='bar'><div class='fill stage' style='width:{_pct(s['stage_frac'])}%'></div></div>"
                f"<div class='muted'>this step: {jobstatus.fmt(s['stage_ran'])}</div>"
                f"{warn}<div class='health'>{health}</div></div>")
    icon = {"done": "✅", "paused": "⏸", "stopped": "⏹", "failed": "❌"}.get(s["state"], "")
    word = {"done": "Finished", "paused": "Paused — safe to shut down the PC", "stopped": "Stopped",
            "failed": "Failed"}.get(s["state"], s["state"])
    return (f"<div class='rm-panel'><div class='t'>{icon} {s['title']}: {word}</div>"
            f"<div class='muted'>took {jobstatus.fmt(s['ran'])}</div>"
            + (f"<div class='do'>{s['msg']}</div>" if s.get("msg") else "")
            + f"{warn}<div class='health'>{health}</div></div>")

with gr.Blocks(title="Riffmaker") as demo:
    gr.Markdown("# 🤘 Riffmaker\nMusic videos cut to your riffs.")
    with gr.Group(visible=False) as report_box:
        report_md = gr.Markdown()
        report_ok = gr.Button("OK, got it", size="sm")
    project = gr.Textbox(visible=False)
    with gr.Accordion("🔄 Updates and parts", open=False):
        upd_md = gr.Markdown("Checking for updates...")
        with gr.Row():
            upd_check = gr.Button("Check now", scale=1)
            upd_rm = gr.Button("Update Riffmaker", variant="primary", visible=False, scale=1)
        upd_parts = gr.CheckboxGroup(label="Parts (tested versions; downloads can be big)", visible=False)
        upd_parts_btn = gr.Button("Install / update the ticked parts", visible=False)

    # ---------- 1 ----------
    with gr.Group():
        gr.Markdown("## 1 · Your song")
        with gr.Row():
            projects_dd = gr.Dropdown(_project_choices(), label="Open an earlier project", scale=4)
            open_btn = gr.Button("Open", scale=1)
        with gr.Row():
            song = gr.Audio(label="…or start a new one: song (MP3 or WAV)", type="filepath", sources=["upload"])
            with gr.Column():
                bpb = gr.Radio(["4", "3", "6"], value="4", label="Beats per bar",
                               info="4 for most metal. 3 or 6 for waltz-like / 6/8 riffs.")
                feel = gr.Dropdown(["Automatic", "Half-time (slower)", "Double-time (faster)"],
                                   value="Automatic", label="Tempo feel",
                                   info="If the tempo it finds feels twice too fast or slow, change this.")
                analyze_btn = gr.Button("Analyze song", variant="primary")
        summary = gr.Markdown()
        plot = gr.Image(label="Song map", interactive=False)
        sections = gr.Dataframe(headers=["#", "Part", "Start", "End", "Energy"], label="Sections",
                                interactive=False, wrap=True)

    # ---------- 1b ----------
    with gr.Group():
        gr.Markdown("## 1b · Lyrics (optional)\nOne sung line per line in the text. Blank lines and tags like "
                    "[Chorus] are ignored. Lyrics are used for on-screen text and to guide the storyboard.")
        with gr.Row():
            lyrics_file = gr.File(label="Lyrics .txt", file_types=[".txt"], height=120, scale=1)
            lyrics_text = gr.Textbox(label="…or paste them here", lines=5, scale=2)
        with gr.Row():
            lyrics_lang = gr.Dropdown(list(lyr.LANGUAGES), value="English", label="Language of the lyrics", scale=1)
            load_lyrics_btn = gr.Button("Load lyrics (tap-along only)", scale=1)
            sync_btn = gr.Button("Sync automatically", variant="primary", scale=1)
        gr.Markdown("*Sync automatically takes ~2–5 minutes (first time also downloads the aligner, ~1.6 GB). "
                    "Clean vocals sync well; growls and screams sync roughly — fix those below.*")
        lyrics_status = gr.Markdown()
        with gr.Accordion("Tap along — set timing by pressing the spacebar", open=False):
            tap = gr.HTML(
                value="",
                html_template="<div class='tap'></div>",
                css_template="""
                  .tap {font-family: inherit; padding: 8px;}
                  .tap audio {width: 100%; margin: 6px 0;}
                  .tap .lines {text-align:center; margin: 12px 0;}
                  .tap .prev {opacity: .45; font-size: 1em; min-height: 1.4em;}
                  .tap .cur {font-size: 1.6em; font-weight: 700; color: #f87171; min-height: 1.6em; margin: 6px 0;}
                  .tap .next {opacity: .7; min-height: 1.4em;}
                  .tap .bar {display:flex; gap:8px; flex-wrap:wrap; align-items:center;}
                  .tap button {padding: 6px 12px; border-radius: 6px; border: 1px solid #555;
                               background:#27272a; color:#eee; cursor:pointer;}
                  .tap button.go {background:#b91c1c; border-color:#b91c1c;}
                  .tap .msg {opacity:.8; font-size:.9em;}
                  .tap select {background:#27272a; color:#eee; border:1px solid #555; border-radius:6px; padding:4px;}
                """,
                js_on_load="""
                  const root = element.querySelector('.tap');
                  let v = null, taps = [], idx = 0, active = false;
                  function show() {
                    if (!v) return;
                    root.querySelector('.prev').textContent = idx > 0 ? v.lines[idx-1] : '';
                    root.querySelector('.cur').textContent = idx < v.lines.length ? v.lines[idx] : '— all lines tapped: click Save —';
                    root.querySelector('.next').textContent = idx+1 < v.lines.length ? v.lines[idx+1] : '';
                    root.querySelector('.msg').textContent = active
                      ? `Tapping: line ${Math.min(idx+1, v.lines.length)} of ${v.lines.length}. SPACE = this line starts now, BACKSPACE = undo.`
                      : 'Press Start, then hit SPACE exactly when each line (shown in red) starts being sung.';
                  }
                  function build() {
                    try { v = JSON.parse(props.value); } catch (e) { v = null; }
                    if (!v || !v.lines || !v.lines.length) { root.innerHTML = '<i>Load lyrics first.</i>'; return; }
                    root.innerHTML = `<audio controls preload="auto" src="${v.audio}"></audio>
                      <div class="bar">
                        <button class="go start">▶ Start tapping from the beginning</button>
                        <button class="undo">Undo last tap</button>
                        <label>Speed <select class="rate"><option value="1">100%</option><option value="0.85">85%</option><option value="0.7">70%</option></select></label>
                        <button class="go save">Save tapped timing</button>
                      </div>
                      <div class="lines"><div class="prev"></div><div class="cur"></div><div class="next"></div></div>
                      <div class="msg"></div>`;
                    const audio = root.querySelector('audio');
                    taps = []; idx = 0; active = false;
                    root.querySelector('.start').onclick = () => { taps = []; idx = 0; active = true; audio.currentTime = 0; audio.play(); show(); };
                    root.querySelector('.undo').onclick = () => { if (idx > 0) { idx--; taps.length = idx; audio.currentTime = Math.max(0, audio.currentTime - 3); } show(); };
                    root.querySelector('.rate').onchange = (e) => { audio.playbackRate = parseFloat(e.target.value); };
                    root.querySelector('.save').onclick = async () => {
                      if (!taps.length) { root.querySelector('.msg').textContent = 'Nothing tapped yet.'; return; }
                      active = false; audio.pause();
                      root.querySelector('.msg').textContent = 'Saving and fine-tuning word timing… (up to a minute)';
                      const r = await server.save_taps(JSON.stringify({project: v.project, taps: taps}));
                      root.querySelector('.msg').textContent = 'Saved (' + r + '). The timing table has been updated.';
                      trigger('click');
                    };
                    show();
                  }
                  document.addEventListener('keydown', (e) => {
                    if (!active || !v) return;
                    const tag = (document.activeElement && document.activeElement.tagName) || '';
                    if (tag === 'INPUT' || tag === 'TEXTAREA') return;
                    const audio = root.querySelector('audio');
                    if (e.code === 'Space') {
                      e.preventDefault();
                      if (idx < v.lines.length) { taps[idx] = Math.round(audio.currentTime * 1000) / 1000; idx++; show(); }
                    } else if (e.code === 'Backspace') {
                      e.preventDefault();
                      if (idx > 0) { idx--; taps.length = idx; audio.currentTime = Math.max(0, audio.currentTime - 3); show(); }
                    }
                  }, true);
                  build();
                  watch('value', build);
                """,
                server_functions=[save_taps],
            )
        with gr.Accordion("Timing table — click a line to hear it, then fix it", open=False):
            lyrics_table = gr.Dataframe(headers=["#", "Start", "End", "Line", "Status"], type="array",
                                        interactive=True, wrap=True, label="Lyrics timing (m:ss.ss)",
                                        col_count=(5, "fixed"))
            with gr.Row():
                line_no = gr.Number(value=0, label="Selected line #", precision=0, scale=1)
                line_audio = gr.Audio(label="Selected line", autoplay=True, interactive=False, scale=3)
            with gr.Row():
                earlier_btn = gr.Button("◀ 0.25 s earlier")
                later_btn = gr.Button("0.25 s later ▶")
                follow = gr.Checkbox(label="Also move all lines after it", value=False)
                save_table_btn = gr.Button("Save typed changes in the table", variant="primary")

    # ---------- 2 ----------
    with gr.Group():
        gr.Markdown("## 2 · Your idea, characters and reference art")
        idea = gr.Textbox(label="Idea for the video", lines=4,
                          placeholder="e.g. A lone knight crosses a dying land to face the giant that ate the sun. "
                                      "Calm and mournful in the quiet parts; at the heavy riffs, the giant awakens…")
        gr.Markdown("**First pick the art style and the picture AI:** the character sheets and LoRAs are made "
                    "with them, so the characters look right in the video.")
        with gr.Row():
            art_style = gr.Dropdown(list(sbm.ART_STYLES), value=sbm.FROM_REFS, label="1 · Art style",
                                    info="'From my reference pictures' copies the look of your Style/Mood pictures. "
                                         "Any other choice gives every shot that art style instead "
                                         "(characters still follow their pictures).")
            pic_ai = gr.Dropdown(pictureai.choices(), value=pictureai.AUTO, label="2 · Picture AI",
                                 info="Which picture model draws everything. Automatic picks the best one for the "
                                      "art style. One model per video, so faces stay the same.")
            pace = gr.Slider(0.5, 2.0, value=1.0, step=0.1, label="Editing pace",
                             info="Lower = fewer, longer shots. Higher = more shots, faster cuts.")
        with gr.Row():
            flow_cb = gr.Checkbox(label="🎞 Flowing scenes (one continuous film instead of shot after shot)",
                                  value=False,
                                  info="The story AI tells the video in scenes. Inside a scene each moving clip "
                                       "ends exactly on the next shot's picture, so the camera keeps rolling "
                                       "without a cut; cuts only between scenes. Used when the storyboard is "
                                       "written. Every shot in a scene gets a moving clip (more time in step 4).")
            safe_cb = gr.Checkbox(label="YouTube-safe pictures", value=False,
                                  info="Ticked: the picture AI and the story AI avoid nudity. Unticked (default): "
                                       "nothing pushes them to cover characters up; outfits come out as you "
                                       "describe them. Check the pictures yourself before you upload.")
        pic_ai_md = gr.Markdown(pictureai.explain(pictureai.AUTO, sbm.FROM_REFS))
        with gr.Row(visible=False) as mismatch_row:
            mismatch_md = gr.Markdown()
            with gr.Column(scale=0, min_width=260):
                retrain_btn = gr.Button("🧠 Train them again for this picture AI", variant="primary", size="sm")
                switch_btn = gr.Button("Switch to the LoRA's picture AI", size="sm")
        with gr.Tabs():
            char_inputs = []
            char_parts = []
            pack_parts = []
            keep_cbs = []

            def pic_strip(label):
                """Picture strip + 'Add pictures' (click it again to add more) + 'Clear'."""
                gal = gr.Gallery(label=label, columns=4, height=150, object_fit="contain", interactive=False,
                                 allow_preview=False)
                with gr.Row():
                    add = gr.UploadButton("➕ Add pictures", file_count="multiple", file_types=["image"],
                                          size="sm")
                    clr = gr.Button("Clear", size="sm")
                gal.user_changed = [add.upload(add_pictures, [add, gal], gal), clr.click(lambda: [], None, gal)]
                return gal

            with gr.Tab("Characters"):
                gr.Markdown("Up to 3 characters. Give each a name, Looks and Outfit, and 1–3 pictures if you have them "
                            "(a cover, a drawing…). Best: a face close-up AND a full-body picture: the sheet "
                            "takes the face from the close-up and the outfit from the full-body one.\n\n"
                            "**Keep characters the same in every shot:** 1) **🎨 Make character sheet** (18 pictures: "
                            "poses, angles, close-ups, about 5 minutes). 2) **Tick every picture** where the face AND "
                            "the outfit are right. Your own pictures appear there too (marked *yours*): tick them to train on "
                            "them as well (small ones are enlarged sharply first). 3) With 8 or more ticked: **🧠 Train character LoRA** "
                            "(about 25 minutes): the picture AI then really knows this character.")
                for k in range(N_CHARS):
                    with gr.Row():
                        with gr.Column(scale=2):
                            n = gr.Textbox(label=f"Character {k + 1} name")
                            d = gr.Textbox(label="Looks (face, body, hair)",
                                           placeholder="e.g. old warrior, long grey beard, scarred face")
                            o = gr.Textbox(label="Outfit (stays the same in every shot)",
                                           placeholder="e.g. rusted black plate armor, torn red cape, horned helmet")
                            p = gr.Textbox(label="What they do in the video (optional)",
                                           placeholder="e.g. sings and growls into a microphone / plays a "
                                                       "flying-V guitar / plays drums / dances")
                            keep_cb = gr.Checkbox(label="🎨 Keep in colour when the world is grey", value=False,
                                                  info="In black & white art styles and 'Grey world' shots this "
                                                       "character stays in colour, everything else turns grey. "
                                                       "Tick it BEFORE making the character sheet.")
                            keep_cbs.append(keep_cb)
                            keep_cb.input(set_keep_colour, [project, gr.State(k), keep_cb], None)
                        with gr.Column(scale=3):
                            f = pic_strip("Pictures (optional)")
                    char_inputs += [n, d, o, p, f]
                    grid = gr.HTML(value=json.dumps({"pics": []}), html_template="<div class='sheetgrid'></div>",
                                   css_template=GRID_CSS, js_on_load=GRID_JS, server_functions=[set_ticks])
                    with gr.Row():
                        sheet_btn = gr.Button(f"🎨 Make character sheet ({len(chars.POSES)} pictures, ~5 min)",
                                              size="sm", variant="secondary")
                        train_btn = gr.Button("🧠 Train character LoRA", size="sm")
                        more_cb = gr.Checkbox(label="Train more (~1.5x slower, + 6 test pictures)", value=False,
                                              scale=0, min_width=300,
                                              info="Learns longer and in more detail, then draws the character "
                                                   "in 6 new poses, each with a 'looks like' score.")
                        unlora_btn = gr.Button("Remove LoRA", size="sm")
                    lora_md = gr.Markdown()
                    with gr.Row():
                        pack_btn = gr.Button("📦 Save as character pack", size="sm")
                        pack_lora = gr.Checkbox(label="Include the LoRA (~85 MB)", value=True, scale=0,
                                                min_width=220)
                        load_pack = gr.UploadButton("📥 Load a character pack", file_count="single",
                                                    file_types=[".zip"], size="sm")
                    pack_file = gr.File(label="Character pack (also saved in Riffmaker's character_packs folder)",
                                        visible=False, interactive=False)
                    slot = gr.Number(k, visible=False)
                    char_parts.append((slot, n, d, o, p, f, grid, sheet_btn, train_btn, more_cb, unlora_btn,
                                       lora_md))
                    pack_parts.append((slot, n, d, o, p, f, grid, lora_md, pack_btn, pack_lora, load_pack,
                                       pack_file))
            with gr.Tab("Backgrounds"):
                bg_files = pic_strip("Places / landscapes / buildings")
                bg_notes = gr.Textbox(label="Notes (optional)", placeholder="e.g. ruined cathedral, endless swamp")
            with gr.Tab("Mood"):
                mood_files = pic_strip("Mood / lighting / colors")
                mood_notes = gr.Textbox(label="Notes (optional)", placeholder="e.g. cold fog, torchlight, blood-red sky")
            with gr.Tab("Style"):
                style_files = pic_strip("Art style examples")
                style_notes = gr.Textbox(label="Notes (optional)",
                                         placeholder="e.g. dark oil painting, 70s fantasy album cover, grainy film photo")

        with gr.Accordion("💬 Story interview — the AI asks you about your song first (recommended)", open=True):
            gr.Markdown("The AI has listened to the song map, read the lyrics and looked at your pictures. It asks "
                        "you about 6–8 questions, one at a time, about specific parts of the song (the intro, the "
                        "heaviest part, the big hits, the chorus…). Click a suggestion or type your own answer. "
                        "Then it writes a **story plan** (one card per part) that you can change before the "
                        "storyboard is made. *Skip it? Just click **Write storyboard** below.*")
            with gr.Row():
                iv_start = gr.Button("💬 Start the story interview", variant="primary")
                iv_clear = gr.Button("Start over")
            iv_chat = gr.Chatbot(label="Story interview", height=330)
            iv_sugg = gr.Radio([], label="Click an answer…")
            iv_own = gr.Textbox(label="…or write your own answer", lines=2)
            with gr.Row():
                iv_answer = gr.Button("Answer ▶", variant="primary")
                iv_done = gr.Button("✅ Enough questions — write the story plan")
            iv_status = gr.Markdown()
            with gr.Accordion("📜 Story plan — change anything, then click Save", open=True):
                with gr.Row():
                    plan_title = gr.Textbox(label="Title", scale=1)
                    plan_avoid = gr.Textbox(label="Never show", scale=2)
                plan_story = gr.Textbox(label="The story in a few sentences", lines=2)
                plan_table = gr.Dataframe(headers=interview.PLAN_HEADERS, type="array", interactive=True, wrap=True,
                                          col_count=(len(interview.PLAN_HEADERS), "fixed"),
                                          label="One row per part of the song (edit the text in the cells)")
                plan_save_btn = gr.Button("💾 Save changes to the plan")
            use_plan = gr.Checkbox(label="Use the story plan for the storyboard", value=False)
        with gr.Row():
            ai_check = gr.Checkbox(label="AI checks every picture and redraws the bad ones (+~10 s per shot)",
                                   value=True)
            best_of = gr.Checkbox(label="Keep trying until the characters clearly look like themselves "
                                        "(up to 3 versions per shot, the most alike is kept; slower)", value=False)
        with gr.Row():
            write_btn = gr.Button("Write storyboard", variant="primary", size="lg", scale=5)
            stop2 = gr.Button("⏹ Stop", variant="stop", size="lg", scale=1)
        gr.Markdown("*Takes about 10–25 minutes: the AI looks at your references, writes the shots, draws a preview "
                    "of every shot and checks them. The status panel (bottom right) shows what it is doing.*")

    # ---------- 3 ----------
    with gr.Group():
        gr.Markdown("## 3 · Storyboard — check it part by part and fix anything you don't like")
        with gr.Row():
            sb_status = gr.Markdown()
            stop3 = gr.Button("⏹ Stop", variant="stop", size="sm", scale=0, min_width=110)
        with gr.Row():
            restyle_dd = gr.Dropdown(list(sbm.ART_STYLES), value=sbm.FROM_REFS, label="Art style", scale=3,
                                     info="Switch the look of the whole storyboard. Same story and shots; "
                                          "all previews are redrawn (~11 s per shot).")
            pic_ai3 = gr.Dropdown(pictureai.choices(), value=pictureai.AUTO, label="Picture AI", scale=2,
                                  info="Changing it redraws all previews too.")
            restyle_btn = gr.Button("Apply art style / picture AI", scale=1)
        pic_ai3_md = gr.Markdown()
        with gr.Accordion("Story outline", open=False):
            outline_md = gr.Markdown()
        with gr.Row():
            part_view = gr.Dropdown([ALL_PARTS], value=ALL_PARTS, label="Show", scale=3,
                                    info="Check one part of the song at a time.")
            part_ok_btn = gr.Button("✔ This part looks good", scale=1)
            check_btn = gr.Button("🔍 AI check these pictures", scale=1)
            missing_btn = gr.Button("Draw missing previews", scale=1)
        part_card = gr.Markdown()
        with gr.Row():
            click_mode = gr.Radio([CLICK_OPENS, CLICK_TICKS], value=CLICK_OPENS, label="Clicking a picture…",
                                  info="Ticks it: click the shots you want new versions of (✅), then click "
                                       "🔁 New versions of the ticked shots below.", scale=3)
            thumb_size = gr.Radio(["Small", "Big"], value="Small", label="Picture size", scale=1)
        gallery = gr.Gallery(label="Shots (⚠ = the AI check found a problem · 👤 = how much a character looks "
                                   "like themselves, out of 10 · ✅ = ticked)", columns=5,
                             height="auto", object_fit="cover", elem_id="storyboard", allow_preview=False)
        gal_ids = gr.State([])
        with gr.Accordion("🔁 Redraw several shots at once", open=False) as redraw_acc:
            ticks = gr.CheckboxGroup([], label="Tick the shots to redraw (numbers as in the captions)")
            with gr.Row():
                tick_flag_btn = gr.Button("Tick the ⚠ flagged shots")
                redraw_ticked_btn = gr.Button("🔁 New versions of the ticked shots", variant="primary")
        with gr.Row():
            with gr.Column(scale=3):
                shot_id = gr.Number(value=-1, visible=False)
                shot_info = gr.Markdown("*Click a shot above to edit it.*")
                shot_desc = gr.Textbox(label="What happens", lines=2)
                shot_prompt = gr.Textbox(label="Picture instructions (for the image AI)", lines=3)
                with gr.Accordion("🎨 Colour and 🌱 change over time", open=False):
                    gr.Markdown("**Grey world**: the shot turns grey, only characters with **🎨 Keep in colour** "
                                "(step 2) keep their colour. **Change over time**: the picture slowly turns into "
                                "a second version during the shot (a burning tree that grows blossoms, grey land "
                                "turning green). Same place, same framing; it spreads in patches. Such shots "
                                "don't get a moving clip. Click **Save & redraw** to see the result.")
                    shot_world = gr.Dropdown(list(sbm.WORLDS.values()), value=sbm.WORLDS["style"],
                                             label="Colour of this shot")
                    shot_change = gr.Textbox(label="During the shot it changes into… (empty = no change)", lines=2,
                                             placeholder="e.g. the same tree, fire gone, covered in fresh green "
                                                         "leaves and pink blossoms, soft morning light")
                    shot_change_world = gr.Dropdown(list(sbm.AFTER_WORLDS.values()),
                                                    value=sbm.AFTER_WORLDS["same"], label="Colour after the change")
                with gr.Row():
                    redraw_btn = gr.Button("Save & redraw", variant="primary")
                    another_btn = gr.Button("Try another version")
                with gr.Accordion("Full prompt sent to the image AI", open=False):
                    full_prompt_md = gr.Textbox(show_label=False, lines=4, interactive=False)
                with gr.Accordion("🎨 Compare the picture AIs on this shot", open=False):
                    gr.Markdown("Draws this shot once with every picture AI (same story, same seed), side by "
                                "side. Takes about 1-3 minutes (each model has to load). Like another one better? "
                                "Pick it under **Picture AI** at the top of step 3 and click **Apply**.")
                    compare_btn = gr.Button("🎨 Draw this shot with each picture AI")
                    compare_gal = gr.Gallery(show_label=False, columns=3, height=260, preview=True)
                shot_motion = gr.Textbox(label="Movement (for the video AI)", lines=2,
                                         info="What moves and how, e.g. 'he raises his sword, cloak whipping "
                                              "in the wind, embers drifting'.")
                with gr.Row():
                    motion_choice = gr.Radio(motion.CHOICES, value="Auto", label="Make this shot move?",
                                             info="Auto = depends on the choice in step 4.", scale=2)
                    motion_save_btn = gr.Button("Save", scale=1)
                    clip_btn = gr.Button("🎬 Make moving clip (a few minutes)", scale=2)
                with gr.Row():
                    shot_trans = gr.Dropdown(list(TRANSITIONS.values()), value=TRANSITIONS["cut"],
                                             label="How this shot starts",
                                             info="Prism echo = the 70s prism lens: the shot arrives as a fan of "
                                                  "fading copies. Use it on a few big moments.")
                    shot_flow = gr.Checkbox(label="➡ Flows into the next shot (no cut)", value=False,
                                            info="Its moving clip ends exactly on the next shot's picture. Untick "
                                                 "for a normal cut. Takes effect when the clip is (re)made.")
                with gr.Accordion("✂ Change the shot list (own picture, swap, split, remove)", open=False):
                    gr.Markdown("Also after the video is made: **Make video** then only redraws the parts of the "
                                "video that changed (a minute or two instead of the whole song).")
                    with gr.Row():
                        own_pic_btn = gr.UploadButton("🖼 Use my own picture for this shot", file_count="single",
                                                      file_types=["image"], size="sm")
                        split_btn = gr.Button("✂ Split in two", size="sm")
                        remove_btn = gr.Button("🗑 Remove this shot", size="sm", variant="stop")
                    with gr.Row():
                        swap_no = gr.Textbox(label="Swap with shot #", placeholder="e.g. 5", max_lines=1, scale=1)
                        swap_btn = gr.Button("⇄ Swap the two shots", size="sm", scale=1)
            with gr.Column(scale=2):
                shot_img = gr.Image(label="Preview", interactive=False)
                shot_after_img = gr.Image(label="🌱 After the change", interactive=False)
                shot_clip = gr.Video(label="Moving clip", interactive=False, autoplay=True, loop=True)
        with gr.Row():
            sec_dd = gr.Dropdown([], label="Rewrite a whole part", scale=2)
            sec_notes = gr.Textbox(label="What should change?", placeholder="e.g. more fire, show the giant's face",
                                   scale=3)
            sec_btn = gr.Button("Rewrite part", scale=1)

    # ---------- 4 ----------
    with gr.Group():
        gr.Markdown("## 4 · Make the video")
        with gr.Row(visible=False) as cont_row:
            cont_md = gr.Markdown()
            cont_btn = gr.Button("▶ Continue", variant="primary", scale=0, min_width=160)
        with gr.Row():
            source = gr.Radio(["AI storyboard", "My own pictures"], value="AI storyboard", label="Pictures")
            own_images = gr.File(label="My own pictures (only if chosen)", file_count="multiple", file_types=["image"])
        with gr.Row():
            outputs = gr.CheckboxGroup([videoplan.WIDE, videoplan.TALL_FULL, videoplan.SHORT],
                                       value=[videoplan.WIDE, videoplan.SHORT], label="Make")
            quality = gr.Radio([videoplan.QUALITY_DRAFT, videoplan.QUALITY_FINAL, QUALITY_ENHANCE],
                               value=videoplan.QUALITY_DRAFT, label="Quality",
                               info="Final draws every picture again in full quality first. Enhance: pictures at "
                                    "twice the size with extra detail, moving clips AI-sharpened, video in 1440p. "
                                    "Make a Draft first; when you like it, Final/Enhance keep the same story, shots "
                                    "and moving clips.")
        with gr.Row():
            film_dd = gr.Dropdown(list(fx.FILM_LOOKS), value="Off", label="Film look",
                                  info="Old film: flicker, dust, scratches, shaky frame, deep blacks.")
            atmo_dd = gr.Dropdown(fx.ATMOSPHERES, value="Off", label="Atmosphere",
                                  info="Drifting smoke, rising embers or falling ash over the picture; stronger "
                                       "in heavy parts.")
            facefix_cb = gr.Checkbox(label="Fix faces in the final pictures (sharper, more like the character)",
                                     value=facefix.available())
        with gr.Row():
            grade = gr.Dropdown(list(render.GRADES), value="Doom (dark, cold, desaturated)", label="Color look")
            effects = gr.Slider(0, 2, value=1.0, step=0.1, label="Effects strength",
                                info="Beat pulse, shake, flashes and a hard zoom on the big hits.")
            grain = gr.Slider(0, 2, value=1.0, step=0.1, label="Film grain")
        with gr.Row():
            short_len = gr.Slider(15, 60, value=45, step=1, label="Shorts clip length (seconds)")
            short_start = gr.Number(value=0, label="Shorts clip start (seconds)",
                                    info="0 = pick the most intense part automatically.")
        with gr.Row():
            lyric_style = gr.Dropdown(list(render.LYRIC_STYLES), value="Off", label="Lyrics on screen",
                                      info="Needs timed lyrics (step 1b).")
            lyric_mode = gr.Radio(render.LYRIC_MODES, value="Word by word", label="Lyrics appear")
            lyric_which = gr.Radio(["Only sure lines", "All lines"], value="Only sure lines", label="Which lines",
                                   info="Sure = really heard in the vocals, or timed by you.")
        with gr.Row():
            title_where = gr.CheckboxGroup(["At the start", "At the end"], value=["At the start", "At the end"],
                                           label="Show the title")
            title_txt = gr.Textbox(label="Title", placeholder="empty = the song's name")
            subtitle_txt = gr.Textbox(label="Second line (optional)", placeholder="e.g. your band name")
        with gr.Row():
            motion_mode = gr.Radio(motion.MODES, value=motion.MODES[1], label="Moving shots (AI video, FramePack)",
                                   info="Turns pictures into real moving video (people walk, play, sing, dance). "
                                        "Slow, so run it overnight. Clips are made once and reused by Draft and "
                                        "Final. Other shots keep the camera moves.")
            motion_speed = gr.Radio(list(motion.SPEEDS), value=list(motion.SPEEDS)[0], label="Moving shots quality",
                                    info="Quick makes smaller clips (sharpened when rendered): best on this PC.")
            motion_limit = gr.Radio(list(motion.TIME_LIMITS) + [LIMIT_FIT], value="8 hours",
                                    label="Time limit for moving shots",
                                    info="Clips get shorter, then quieter shots are left out, to fit. "
                                         "'Fit the deadline' uses 'Ready by'.")
        with gr.Row():
            ready_by = gr.Dropdown(videoplan.READY_BY, value="No deadline", label="Ready by", scale=2,
                                   info="When must the video be finished? (e.g. tomorrow morning)")
            best_btn = gr.Button("✨ Best settings for this deadline", scale=1)
        motion_est = gr.Markdown()
        with gr.Row():
            go = gr.Button("Make video", variant="primary", size="lg", scale=5)
            pause4 = gr.Button("⏸ Pause (safe to shut down)", size="lg", scale=2)
            stop4 = gr.Button("⏹ Stop", variant="stop", size="lg", scale=1)
        status = gr.Markdown()
        with gr.Row():
            out_wide = gr.Video(label="16:9")
            out_tall = gr.Video(label="9:16 full")
            out_short = gr.Video(label="Shorts clip")

    # ---------- clean up ----------
    with gr.Group():
        gr.Markdown("## 🧹 Clean up — free disk space\nDeletes for good (not to the Recycle Bin). "
                    "Tip: when a video is finished, delete everything except the finished videos.")
        with gr.Row():
            clean_dd = gr.Dropdown(_project_choices(), value=None, label="Project", scale=4)
            clean_refresh = gr.Button("🔄 Refresh", scale=1)
        clean_info = gr.Markdown()
        clean_parts = gr.CheckboxGroup([], label="Delete these parts of the project")
        with gr.Row():
            clean_keep = gr.Button("Select all except the finished videos")
            clean_del = gr.Button("Delete selected…", variant="stop")
            clean_del_all = gr.Button("Delete the whole project…", variant="stop")
        with gr.Row(visible=False) as clean_confirm:
            clean_q = gr.Markdown()
            clean_yes = gr.Button("Yes, delete for good", variant="stop")
            clean_no = gr.Button("Cancel")
        clean_what = gr.Textbox(visible=False)

    # ---------- live status panel (bottom right) ----------
    panel = gr.HTML(panel_html(), elem_id="rm-panel-wrap")
    timer = gr.Timer(1.0)
    timer.tick(panel_html, None, panel, show_progress="hidden", concurrency_limit=None, queue=False)
    # the overnight guard's own panel (bottom left), only while a long job runs
    guard_panel = gr.HTML(watchdog.panel_html(), elem_id="rm-guard-wrap")
    gr.Timer(2.0).tick(watchdog.panel_html, None, guard_panel, show_progress="hidden",
                       concurrency_limit=None, queue=False)

    long_events = []
    mismatch_outs = [mismatch_row, mismatch_md, switch_btn]
    lora_mds = [cp[-1] for cp in char_parts]
    sb_outs = [gallery, outline_md, sec_dd, sb_status, restyle_dd, gal_ids, part_view, ticks, part_card]
    shot_fields = [project, shot_id, shot_desc, shot_prompt, shot_motion, motion_choice, gal_ids]
    ly_outs = [lyrics_table, tap, lyrics_status]
    iv_outs = [iv_chat, iv_sugg, iv_own, plan_title, plan_story, plan_avoid, plan_table, use_plan, iv_status]
    settings_comps = [source, outputs, quality, grade, effects, grain, short_len, short_start, lyric_style,
                      lyric_mode, lyric_which, title_where, title_txt, subtitle_txt, motion_mode, motion_speed,
                      motion_limit, ready_by, film_dd, atmo_dd, facefix_cb]
    ref_inputs = [bg_files, bg_notes, mood_files, mood_notes, style_files, style_notes]
    analyze_btn.click(analyze_song, [song, bpb, feel],
                      [summary, plot, sections, project, *sb_outs, *ly_outs, projects_dd])
    char_restore = []
    for (slot, n, d, o, p, f, grid, sheet_btn, train_btn, more_cb, unlora_btn, lora_md) in char_parts:
        char_restore += [n, d, o, p, f, grid, lora_md]
        long_events.append(sheet_btn.click(make_char_sheet, [project, slot, art_style, n, d, o, p, f],
                                           [grid, lora_md]))
        long_events.append(train_btn.click(train_char_lora, [project, slot, more_cb], [lora_md, *mismatch_outs]))
        unlora_btn.click(remove_char_lora, [project, slot], [lora_md])
        grid.click(lambda pr, k: _lora_md(pr, int(k) + 1), [project, slot], [lora_md])
        for ev in f.user_changed:
            ev.then(own_pictures_changed, [project, slot, f], [grid, lora_md])
    for (slot, n, d, o, p, f, grid, lora_md, pack_btn, pack_lora, load_pack, pack_file) in pack_parts:
        pack_btn.click(save_char_pack, [project, slot, n, d, o, p, f, pack_lora], [pack_file])
        load_pack.upload(load_char_pack, [project, slot, load_pack],
                         [n, d, o, p, f, grid, lora_md, pack_file, *mismatch_outs]
                         ).then(_keep_values, [project], keep_cbs)
    open_btn.click(open_project, [projects_dd],
                   [summary, plot, sections, project, *sb_outs, *ly_outs, idea, *char_restore, *iv_outs,
                    *settings_comps, cont_row, cont_md, art_style, pic_ai, pic_ai_md, pic_ai3, pic_ai3_md,
                    *mismatch_outs]).then(_keep_values, [project], keep_cbs)
    load_lyrics_btn.click(load_lyrics, [project, lyrics_file, lyrics_text], ly_outs)
    long_events.append(sync_btn.click(sync_lyrics, [project, lyrics_file, lyrics_text, lyrics_lang], ly_outs))
    tap.click(reload_lyrics, [project], ly_outs)
    lyrics_table.select(select_line, [project], [line_no, line_audio])
    earlier_btn.click(lambda p, n, f: nudge_line(p, n, -0.25, f), [project, line_no, follow], [*ly_outs, line_audio])
    later_btn.click(lambda p, n, f: nudge_line(p, n, 0.25, f), [project, line_no, follow], [*ly_outs, line_audio])
    save_table_btn.click(save_table, [project, lyrics_table], ly_outs)
    # interview
    long_events.append(iv_start.click(interview_start, [project, idea, art_style, *ref_inputs, *char_inputs], iv_outs))
    long_events.append(iv_answer.click(interview_answer, [project, iv_sugg, iv_own], iv_outs))
    long_events.append(iv_done.click(interview_plan, [project], iv_outs))
    iv_clear.click(plan_clear, [project], iv_outs)
    plan_save_btn.click(plan_save, [project, plan_title, plan_story, plan_avoid, plan_table], iv_outs)
    long_events.append(write_btn.click(
        write_storyboard, [project, idea, pace, art_style, use_plan, ai_check, best_of, *ref_inputs, *char_inputs],
        sb_outs))
    long_events.append(restyle_btn.click(apply_art_style, [project, restyle_dd, pic_ai3], sb_outs))
    for comp in (art_style, pic_ai):
        comp.input(picai_changed, [project, pic_ai, art_style], [pic_ai_md, *mismatch_outs, *lora_mds])
    switch_btn.click(switch_to_lora_model, [project],
                     [pic_ai, pic_ai_md, pic_ai3, pic_ai3_md, *mismatch_outs, *lora_mds])
    long_events.append(retrain_btn.click(retrain_mismatched, [project], [*mismatch_outs, *lora_mds]))
    for comp in (restyle_dd, pic_ai3):
        comp.input(picai3_changed, [pic_ai3, restyle_dd], [pic_ai3_md])
    long_events.append(compare_btn.click(compare_models, shot_fields, [compare_gal]))
    part_view.input(view_part, [project, part_view], sb_outs)
    part_ok_btn.click(part_ok, [project, part_view], sb_outs)
    long_events.append(check_btn.click(check_all, [project, part_view, best_of], sb_outs))
    long_events.append(missing_btn.click(draw_missing, [project, part_view], sb_outs))
    tick_flag_btn.click(tick_flagged, [project, gal_ids], ticks).then(show_ticks, [project, gal_ids, ticks], [gallery])
    long_events.append(redraw_ticked_btn.click(redraw_ticked, [project, ticks, part_view], sb_outs))
    gallery.select(gallery_click, [project, gal_ids, click_mode, ticks],
                   [shot_id, shot_info, shot_desc, shot_prompt, shot_img, full_prompt_md, shot_motion, motion_choice,
                    shot_clip, shot_world, shot_change, shot_change_world, shot_after_img, shot_flow,
                    shot_trans, ticks, gallery])
    ticks.input(show_ticks, [project, gal_ids, ticks], [gallery])
    click_mode.input(lambda m: gr.update(open=True) if m == CLICK_TICKS else gr.update(), [click_mode], [redraw_acc])
    thumb_size.input(lambda v: gr.update(columns=3 if v == "Big" else 5), [thumb_size], [gallery])
    look_ins = [project, shot_id, shot_world, shot_change, shot_change_world]
    shot_world.input(save_shot_look, look_ins, None)
    shot_flow.input(save_shot_flow, [project, shot_id, shot_flow], None)
    shot_trans.input(save_shot_transition, [project, shot_id, shot_trans], None)
    shot_change_world.input(save_shot_look, look_ins, None)
    shot_change.blur(save_shot_look, look_ins, None)
    shot_change.submit(save_shot_look, look_ins, None)
    redraw_outs = [shot_img, full_prompt_md, gallery, shot_clip, shot_after_img, shot_motion]
    long_events.append(redraw_btn.click(save_shot_look, look_ins, None, queue=False)
                       .then(save_and_redraw, shot_fields, redraw_outs))
    long_events.append(another_btn.click(save_shot_look, look_ins, None, queue=False)
                       .then(another_version, shot_fields, redraw_outs))
    motion_save_btn.click(save_shot_motion, shot_fields, [gallery, shot_motion])
    long_events.append(clip_btn.click(make_shot_clip, [*shot_fields, motion_speed],
                                      [shot_clip, gallery, motion_choice, shot_motion]))
    long_events.append(sec_btn.click(rewrite_section, [project, sec_dd, sec_notes], sb_outs))
    shot_outs = [shot_id, shot_info, shot_desc, shot_prompt, shot_img, full_prompt_md, shot_motion, motion_choice,
                 shot_clip, shot_world, shot_change, shot_change_world, shot_after_img, shot_flow, shot_trans]
    own_pic_btn.upload(own_picture_for_shot, [project, shot_id, part_view, own_pic_btn], [*sb_outs, *shot_outs])
    swap_btn.click(swap_shot, [project, shot_id, part_view, swap_no], [*sb_outs, *shot_outs])
    split_btn.click(split_shot, [project, shot_id, part_view], [*sb_outs, *shot_outs])
    remove_btn.click(remove_shot, [project, shot_id, part_view], [*sb_outs, *shot_outs])
    est_inputs = [project, source, outputs, quality, short_len, short_start, motion_mode, motion_speed, motion_limit,
                  ready_by, film_dd, atmo_dd, facefix_cb]
    for comp in est_inputs[1:]:
        comp.change(video_estimate, est_inputs, [motion_est])
    project.change(video_estimate, est_inputs, [motion_est])
    project.change(_keep_values, [project], keep_cbs)
    project.change(lambda p: pictureai.youtube_safe(p) if p else False, [project], safe_cb)
    safe_cb.input(set_youtube_safe, [project, safe_cb], None)
    project.change(lambda p: pictureai.flowing(p) if p else False, [project], flow_cb)
    flow_cb.input(set_flowing, [project, flow_cb], None)
    best_btn.click(pick_best, [project, ready_by, source, outputs, quality, short_len, short_start, motion_mode,
                               motion_speed, film_dd, atmo_dd, facefix_cb], [quality, motion_speed, motion_limit])
    video_inputs = [project, source, own_images, outputs, quality, pace, effects, grain, grade, short_len,
                    short_start, lyric_style, lyric_mode, motion_mode, lyric_which, title_txt, subtitle_txt,
                    title_where, motion_speed, motion_limit, ready_by, film_dd, atmo_dd, facefix_cb]
    video_outs = [out_wide, out_tall, out_short, status, cont_row]
    for b in (go, cont_btn):  # hide the "Continue" banner as soon as the job (re)starts
        long_events.append(b.click(lambda: gr.update(visible=False), None, cont_row, queue=False)
                           .then(make_video, video_inputs, video_outs))
    # Stop: ends whatever long job runs (the buttons sit in steps 2, 3 and 4; they all stop everything)
    for btn, where in ((stop2, sb_status), (stop3, sb_status), (stop4, status)):
        btn.click(stop_all, None, where, cancels=long_events, concurrency_limit=None)
    # Pause: like Stop, but the job finishes its bookkeeping and remembers the settings (no cancel)
    pause4.click(pause_all, None, status, concurrency_limit=None)

    upd_outs = [upd_md, upd_rm, upd_parts, upd_parts_btn]
    demo.load(_update_view, None, upd_outs)
    report_seen = gr.State("")
    demo.load(night_report_poll, report_seen, [report_box, report_md, report_seen])
    gr.Timer(20.0).tick(night_report_poll, report_seen, [report_box, report_md, report_seen],
                        show_progress="hidden", queue=False)
    report_ok.click(night_report_ok, None, [report_box])
    upd_check.click(lambda: _update_view(True), None, upd_outs)
    upd_rm.click(update_riffmaker, None, [upd_md, upd_rm])
    upd_parts_btn.click(update_parts, [upd_parts], upd_outs)

    clean_outs = [clean_parts, clean_info, clean_confirm]
    project.change(lambda p: gr.update(choices=_project_choices(), value=Path(p).name if p else None),
                   [project], [clean_dd])
    clean_dd.change(cleanup_view, [clean_dd], clean_outs)
    clean_refresh.click(lambda n: (gr.update(choices=_project_choices()), *cleanup_view(n)), [clean_dd],
                        [clean_dd, *clean_outs])
    clean_keep.click(lambda n: [lab for lab in cleanup.KEEP_VIDEOS
                                if n and cleanup.sizes(PROJECTS / n)[lab] > 0], [clean_dd], clean_parts)
    clean_del.click(cleanup_ask, [clean_dd, clean_parts, gr.State("parts")], [clean_q, clean_confirm, clean_what])
    clean_del_all.click(cleanup_ask, [clean_dd, clean_parts, gr.State("project")],
                        [clean_q, clean_confirm, clean_what])
    clean_no.click(lambda: gr.update(visible=False), None, clean_confirm)
    clean_yes.click(cleanup_do, [clean_dd, clean_parts, clean_what, project],
                    [clean_dd, *clean_outs, projects_dd])

if __name__ == "__main__":
    PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 7870
    _resume = watchdog.start(PORT)  # the overnight guard (+ its outside helper)
    if _resume:  # the guard restarted Riffmaker in the middle of a job: continue it
        import threading
        threading.Thread(target=resume_after_restart, args=(_resume,), daemon=True, name="resume").start()
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=PORT,
        inbrowser="--open" in sys.argv, css=CSS,
        theme=gr.themes.Base(primary_hue="red", neutral_hue="zinc"),
        allowed_paths=[str(PROJECTS), str(ASSETS), str(charpack.PACK_DIR)])
