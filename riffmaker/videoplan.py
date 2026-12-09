"""What "Make video" will do, how long each part takes and how much disk space it needs; and the
"Ready by" planner that picks the best settings that still finish in time.

settings (dict): outputs, quality, motion_mode, motion_speed, limit_secs (None = no limit), short_len,
short_start, facefix (bool)
"""
import json
import re
import time
from pathlib import Path

import numpy as np

from . import jobstatus, motion

WIDE = "16:9 full video (YouTube)"
TALL_FULL = "9:16 full video"
SHORT = "9:16 Shorts clip"
QUALITY_DRAFT = "Draft (fast, preview pictures)"
QUALITY_FINAL = "Final (full-quality pictures, 1080p)"
QUALITY_ENHANCE = "Final + Enhance (extra sharp, 1440p, slowest)"


# ---------------- where the Shorts clip is, which shots need vertical clips ----------------
def best_window(a, length):
    inten = np.array(a["intensity"])
    fps = a["intensity_fps"]
    w = int(length * fps)
    if w >= len(inten):
        return 0.0
    csum = np.cumsum(np.insert(inten, 0, 0))
    means = (csum[w:] - csum[:-w]) / w
    start = float(np.argmax(means) / fps)
    bars = [b for b in a["bars"] if b <= start]
    return bars[-1] if bars else start


def short_window(a, short_len, short_start):
    start = float(short_start) if short_start and short_start > 0 else best_window(a, short_len)
    return start, min(start + short_len, a["duration"])


def tall_plan(a, outputs, short_len, short_start):
    """(need vertical pictures/clips?, time window or None for the whole song)"""
    if TALL_FULL in outputs:
        return True, None
    if SHORT in outputs:
        return True, short_window(a, short_len, short_start)
    return False, None


def in_window(s, window):
    return window is None or (s["end"] > window[0] and s["start"] < window[1])


def tall_ids(sb, a, outputs, short_len, short_start):
    """Shots that need a vertical picture (all shots for the 9:16 full video, else the Shorts window)."""
    need, window = tall_plan(a, outputs, short_len, short_start)
    if not need:
        return set()
    return {s["id"] for s in sb["shots"] if in_window(s, window)}


def motion_jobs(project, sb, a, st, limit=None):
    """(jobs, clip length, shots left out to fit the time limit)"""
    kinds = ["wide"] if WIDE in st["outputs"] else []
    need_tall, window = tall_plan(a, st["outputs"], st["short_len"], st["short_start"])
    if need_tall:
        kinds.append("tall")
    return motion.plan_fit(project, sb, st["motion_mode"], kinds=kinds, tall_window=window,
                           quality=st["motion_speed"], limit=limit)


# ---------------- the plan ----------------
def _clip_secs_from_name(p):
    m = re.search(r"_(\d+(?:\.\d+)?)s\.mp4$", str(p))
    return float(m.group(1)) if m else 4.0


def plan(project, sb, a, st, with_clips=True):
    """Returns dict: stages [(label, seconds, speed kind, units)], total, gb (disk space), jobs, cap,
    left_out, n_move. Pictures that don't exist yet are assumed (clips are planned from the previews)."""
    sp = jobstatus.speed
    draft = st["quality"].startswith("Draft")
    enhance = st["quality"] == QUALITY_ENHANCE
    moving = not st["motion_mode"].startswith("Off") and motion.available()
    t_ids = tall_ids(sb, a, st["outputs"], st["short_len"], st["short_start"])
    stages, gb = [], 0.0

    # 1. final pictures
    pic_kind = "final_hq" if enhance else "final"
    n_pics = 0
    if not draft:
        if WIDE in st["outputs"] or not t_ids:
            n_pics += sum(1 for s in sb["shots"] if not s.get("image") or (enhance and not s.get("image_hq")))
        n_pics += sum(1 for s in sb["shots"] if s["id"] in t_ids
                      and (not s.get("image_tall") or (enhance and not s.get("image_tall_hq"))))
    elif moving:
        mv = motion.moving_ids(sb, st["motion_mode"])
        n_pics = sum(1 for s in sb["shots"] if s["id"] in t_ids and s["id"] in mv
                     and not s.get("image_tall"))
    if n_pics:
        n_faces = sum(1 for s in sb["shots"] if s.get("characters")) / max(len(sb["shots"]), 1)
        secs = sp("forge_start") + n_pics * sp(pic_kind)
        if st.get("facefix") and not draft:
            secs += n_pics * n_faces * sp("facefix")
        stages.append(("Drawing the full-quality pictures", secs, pic_kind, n_pics))
        gb += n_pics * (0.009 if enhance else 0.0025)

    # 2. moving clips
    jobs, cap, left_out, n_move = [], motion.MAX_CLIP, 0, 0
    if moving and with_clips:
        n_move = len(motion.moving_ids(sb, st["motion_mode"]))
        sbc = json.loads(json.dumps(sb))
        for s in sbc["shots"]:  # pictures not drawn yet: plan as if they were
            s["image_tall"] = s.get("image_tall") or s.get("preview")
            s["image"] = s.get("image") or s.get("preview")
        jobs, cap, left_out = motion_jobs(project, sbc, a, st, limit=st.get("limit_secs"))
        if jobs:
            steps = motion.steps_for(st["motion_speed"])
            stages.append(("Making the moving clips", motion.estimate(jobs, steps), None, None))
            gb += sum(j["seconds"] for j in jobs) * (0.35 if jobs[0].get("res", 640) < 640 else 0.8) / 1024

    # 3. sharpening the clips (Enhance)
    if moving and enhance:
        frames = sum(j["seconds"] * 30 for j in jobs)
        mv = motion.moving_ids(sb, st["motion_mode"])
        for s in sb["shots"]:
            if s["id"] not in mv:
                continue
            for k in ("clip", "clip_tall"):
                if s.get(k) and not s.get(k + "_hq") and not any(j["id"] == f"{s['id']}|{'wide' if k == 'clip' else 'tall'}"
                                                                for j in jobs):
                    frames += _clip_secs_from_name(s[k]) * 30
        if frames:
            stages.append(("Sharpening the moving clips", sp("forge_start") + frames * sp("sharpen_frame"),
                           "sharpen_frame", frames))
            gb += frames * 0.03 / 1024

    # 4. rendering
    atmo = st.get("atmosphere") or "Off"
    fx_factor = (1 + (0.3 if (st.get("film") or "Off") != "Off" else 0) + (0.6 if "Smoke" in atmo else 0)
                 + (0.45 if ("mbers" in atmo or "ash" in atmo) else 0))
    per_frame = sp("render_frame") * fx_factor * (1.8 if enhance else 1.0) * (0.35 if draft else 1.0)
    fps = 24 if draft else 30
    for out in st["outputs"]:
        length = a["duration"] if out != SHORT else min(st["short_len"], a["duration"])
        label = {WIDE: "Rendering the 16:9 video", TALL_FULL: "Rendering the 9:16 video",
                 SHORT: "Rendering the Shorts clip"}[out]
        stages.append((label, length * fps * per_frame, "render_frame", length * fps * per_frame / sp("render_frame")))
        gb += length * (1.4 if enhance else 0.8) / 1024
    total = sum(s[1] for s in stages)
    return {"stages": stages, "total": total, "gb": gb, "jobs": jobs, "cap": cap, "left_out": left_out,
            "n_move": n_move}


def describe(p, st):
    """Markdown summary of a plan for step 4."""
    if not p["stages"]:
        return "Everything is already made."
    lines = [f"⏱ **About {jobstatus.fmt(p['total'])} in total**"
             + (f" — ready around **{time.strftime('%H:%M', time.localtime(time.time() + p['total']))}**"
                if p["total"] > 600 else "") + ":"]
    for label, secs, *_ in p["stages"]:
        lines.append(f"- {label}: ~{jobstatus.fmt(secs)}")
    if p["n_move"]:
        extra = ""
        if p["cap"] < motion.MAX_CLIP:
            extra += f" Clips are at most **{p['cap']:g} s** long to fit the time (longer shots play them slowed down)."
        if p["left_out"]:
            extra += f" **{p['left_out']}** quieter shots stay moving pictures to fit the time."
        lines.append(f"\n🎬 {p['n_move']} shots move; {len(p['jobs'])} new clips to make.{extra}")
    lines.append(f"\n💾 Needs about **{p['gb']:.1f} GB** of disk space.")
    return "\n".join(lines)


# ---------------- Ready by ----------------
READY_BY = ["No deadline", "In 4 hours", "In 6 hours", "In 8 hours", "In 10 hours", "In 12 hours",
            "Ready by 07:00", "Ready by 08:00", "Ready by 09:00", "Ready by 10:00", "Ready by 12:00"]


def seconds_until(choice):
    """Seconds from now until the deadline (None = no deadline)."""
    if not choice or choice == "No deadline":
        return None
    if choice.startswith("In "):
        return int(choice.split()[1]) * 3600
    hh, mm = (int(x) for x in choice.split()[-1].split(":"))
    now = time.localtime()
    target = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, hh, mm, 0, 0, 0, -1))
    if target <= time.time() + 600:
        target += 24 * 3600
    return int(target - time.time())


def fit_clips(project, sb, a, st, available):
    """Time limit for the moving clips so the whole job finishes within `available` seconds."""
    rest = plan(project, sb, a, dict(st, motion_mode="Off (moving pictures only)"), with_clips=False)["total"]
    # sharpening grows with the clips; reserve some of the remaining time for it with Enhance
    left = available - rest
    if st["quality"] == QUALITY_ENHANCE:
        left *= 0.72
    return max(left, 0)


def best_settings(project, sb, a, st, deadline_choice):
    """Pick quality + moving-clip speed + time limit that fit the deadline, best quality first.
    Returns (settings, explanation)."""
    available = seconds_until(deadline_choice)
    if available is None:
        return st, "No deadline: keeping your settings."
    tries = []
    for quality in (QUALITY_ENHANCE, QUALITY_FINAL):
        for speed in list(motion.SPEEDS)[::-1]:  # Best, Fast, Quick
            tries.append((quality, speed))
    for quality, speed in tries:
        s = dict(st, quality=quality, motion_speed=speed, limit_secs=None)
        p = plan(project, sb, a, s)
        if p["total"] <= available * 0.95:
            return s, (f"Everything fits: **{quality.split(' (')[0]}** with **{speed.split(' (')[0]}** moving "
                       f"clips, about {jobstatus.fmt(p['total'])}.")
    # nothing fits completely: Quick clips, shortened / left out to fit
    for quality in (QUALITY_ENHANCE, QUALITY_FINAL):
        speed = list(motion.SPEEDS)[0]
        s = dict(st, quality=quality, motion_speed=speed)
        s["limit_secs"] = fit_clips(project, sb, a, s, available * 0.95)
        p = plan(project, sb, a, s)
        if p["total"] <= available and (not p["n_move"] or p["left_out"] < p["n_move"] * 0.5):
            return s, (f"**{quality.split(' (')[0]}** with **Quick** moving clips, fitted into the time "
                       f"(clips at most {p['cap']:g} s"
                       + (f", {p['left_out']} quieter shots stay still" if p["left_out"] else "") + ").")
    s = dict(st, quality=QUALITY_FINAL, motion_speed=list(motion.SPEEDS)[0])
    s["limit_secs"] = fit_clips(project, sb, a, s, available * 0.95)
    return s, "Short on time: **Final** with **Quick** clips, many quieter shots stay still pictures."
