"""Stage 4: real motion. Turns chosen storyboard pictures into short video clips with FramePack
(folder from settings.py). Runs FramePack's own Python with tools/framepack_worker.py.

Clips are saved in <project>/clips/ and remembered in storyboard.json (shot["clip"] / shot["clip_tall"]).
Everything is resumable: clips already made are skipped.
"""
import atexit
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from . import childkill, forge, llm, settings, stopper

FP_ROOT = settings.path("framepack_dir")
FP_PY = FP_ROOT / "system" / "python" / "python.exe"
FP_WEBUI = FP_ROOT / "webui"
WORKER = Path(__file__).resolve().parent.parent / "tools" / "framepack_worker.py"
LOG = Path(__file__).resolve().parent.parent / "logs" / "framepack.log"

MAX_CLIP = 6.0    # longer shots play their clip in slow motion / back and forth instead of generating more
MIN_CLIP = 1.2    # = one FramePack section (~1.1 s of video)
CAPS = [6.0, 4.8, 3.6, 2.4, 1.2]  # clip lengths tried when fitting a time limit (1-5 FramePack sections)
SEC_PER_CLIP_SECOND = 195  # measured on the RTX 4070 (~3.3 min per second of video); updated from real runs (see _speed)

MODES = ["Off (moving pictures only)", "Key moments (heavy parts)", "Every shot"]
CHOICES = ["Auto", "Always", "Never"]   # per-shot override

_proc = None


def available():
    return FP_PY.exists() and (FP_WEBUI / "hf_download").exists()


# ---------------- which shots move ----------------
def flows(sb, i):
    """Shot i flows into shot i+1 without a cut (flowing scenes): its clip ends on the next shot's picture."""
    shots = sb["shots"]
    if not (0 <= i < len(shots) - 1) or not shots[i].get("flow"):
        return False
    return not any((shots[k].get("change_to") or "").strip() for k in (i, i + 1))


def flow_ids(sb):
    """Ids of the shots that flow into the next one or that a shot flows into: they all need moving clips."""
    out = set()
    for i, sh in enumerate(sb["shots"]):
        if flows(sb, i):
            out |= {sh["id"], sb["shots"][i + 1]["id"]}
    return out


def moving_ids(sb, mode):
    """Ids of all shots that get a moving clip in this motion mode (shots in flowing scenes always do)."""
    fl = flow_ids(sb) if not mode.startswith("Off") else set()
    return {s["id"] for s in sb["shots"] if wants_motion(s, mode, s["id"] in fl)}


def wants_motion(shot, mode, flowing=False):
    c = shot.get("motion_choice", "Auto")
    if (shot.get("change_to") or "").strip():
        return False  # change-over-time shots blend two still pictures (a moving clip wouldn't line up)
    if c == "Never" or mode.startswith("Off"):
        return False
    if c == "Always" or flowing:
        return True
    if mode.startswith("Every"):
        return True
    # key moments: heavy shots, plus the strongest shot of quieter sections gets a little life
    return shot.get("energy") == "heavy" or shot.get("intensity", 0) >= 0.6


def clip_seconds(shot, cap=MAX_CLIP):
    return round(min(max(shot["end"] - shot["start"], MIN_CLIP), cap), 2)


def priority(shot, chosen=False, flowing=False):
    """Which shots get a moving clip first when time is short."""
    if chosen or shot.get("motion_choice") == "Always":
        return 3.0
    if flowing:
        return 2.5  # a flowing scene with a missing clip would cut after all
    return (1.0 if shot.get("energy") == "heavy" else 0.0) + float(shot.get("intensity", 0))


def motion_prompt(shot):
    m = (shot.get("motion") or "").strip()
    if m:
        return m
    # after the band changed the picture text the old description may still describe the old picture
    first = ("prompt", "description") if shot.get("motion_follows_picture") else ("description", "prompt")
    base = (shot.get(first[0]) or shot.get(first[1]) or "").strip().rstrip(".")
    # natural movement is the default; the shot's own words (description/prompt) say if there is an action
    heavy = shot.get("energy") == "heavy" or shot.get("intensity", 0) >= 0.6
    extra = ("The figures move naturally and realistically, doing what the scene shows, hair and cloth moving, "
             "embers flying." if heavy else
             "The figures move slowly and naturally, breathing, turning their heads, cloth and hair moving in "
             "the wind, drifting fog.")
    return f"{base}. {extra}"


def _source_picture(shot, kind):
    if kind == "tall":
        return shot.get("image_tall")
    return shot.get("image") or shot.get("preview")


def _clip_key(kind):
    return "clip" if kind == "wide" else "clip_tall"


def _existing_clip(project, sh, kind, sig, res):
    """A clip of this shot that's already made, at this size or bigger (any length)."""
    best = None
    for f in (project / "clips").glob(f"shot_{sh['id']:03d}_{kind}_{sig}_r*.mp4"):
        try:
            r = int(f.stem.split("_r")[-1].split("_")[0])
        except ValueError:
            continue
        if r >= res and (best is None or f.stat().st_size > best.stat().st_size):
            best = f
    return best


def plan_jobs(project, sb, mode, kinds=("wide",), ids=None, tall_window=None, cap=MAX_CLIP, res=640):
    """List the clips that still have to be made.
    tall_window=(start, end) limits vertical clips to that part of the song (e.g. the Shorts clip)."""
    project = Path(project).resolve()
    jobs = []
    in_flow = flow_ids(sb) if not mode.startswith("Off") else set()
    for kind in kinds:
        for i, sh in enumerate(sb["shots"]):
            if ids is not None and sh["id"] not in ids:
                continue
            if ids is None and not wants_motion(sh, mode, sh["id"] in in_flow):
                continue
            if kind == "tall" and tall_window and (sh["end"] <= tall_window[0] or sh["start"] >= tall_window[1]):
                continue
            pic = _source_picture(sh, kind)
            if not pic:
                continue
            prompt = motion_prompt(sh)
            secs = clip_seconds(sh, cap)
            # the picture is defined by its prompt + seed (preview and final look the same), so a clip
            # made from the preview stays valid after the final pictures are drawn
            end = None
            if flows(sb, i) and not mode.startswith("Off"):
                nxt = sb["shots"][i + 1]
                end = _source_picture(nxt, kind)
                end = str(Path(end).resolve()) if end and Path(end).exists() else None
            key = f"{sh.get('prompt')}|{sh.get('seed', 0)}|{sb.get('art_style', '')}|{prompt}"
            if end:  # the clip ends on the next shot's picture: a new next picture needs a new clip
                key += f"|flow|{nxt.get('prompt')}|{nxt.get('seed', 0)}|{Path(end).name}"
            sig = hashlib.md5(key.encode()).hexdigest()[:8] + ("_flow" if end else "")
            have = _existing_clip(project, sh, kind, sig, res)
            if have:  # already made (maybe in a run that was stopped)
                sh[_clip_key(kind)] = str(have.resolve())
                continue
            out = project / "clips" / f"shot_{sh['id']:03d}_{kind}_{sig}_r{res}_{secs:.1f}s.mp4"
            job = {"id": f"{sh['id']}|{kind}", "image": str(Path(pic).resolve()), "prompt": prompt,
                   "seconds": secs, "seed": int(sh.get("seed", 1)) % (2**31), "out": str(out.resolve()),
                   "res": int(res), "prio": priority(sh, ids is not None, sh["id"] in in_flow)}
            if end:
                job["end_image"] = end
            jobs.append(job)
    return jobs


def plan_fit(project, sb, mode, kinds=("wide",), ids=None, tall_window=None, quality=None, limit=None):
    """Like plan_jobs, but fits the time limit (seconds, None = no limit): first makes the clips shorter
    (longer shots then play them slowed down / back and forth), then leaves out the least important shots
    (they stay moving pictures). Returns (jobs, clip length used, number of shots left out)."""
    steps, res = setting(quality)
    jobs = []
    for cap in CAPS:
        jobs = plan_jobs(project, sb, mode, kinds, ids, tall_window, cap=cap, res=res)
        if limit is None or estimate(jobs, steps, res) <= limit:
            return jobs, cap, 0
    keep = sorted(jobs, key=lambda j: -j["prio"])
    while keep and estimate(keep, steps, res) > limit:
        keep.pop()
    keep_ids = {j["id"] for j in keep}
    return [j for j in jobs if j["id"] in keep_ids], CAPS[-1], len(jobs) - len(keep)


# ---------------- time estimates ----------------
def _speed():
    p = LOG.parent / "framepack_speed.json"
    try:
        return json.loads(p.read_text())["sec_per_clip_second"]
    except Exception:
        return SEC_PER_CLIP_SECOND


def _learn_speed(clip_secs, took):
    """took = seconds it would have taken at full size and 25 steps."""
    p = LOG.parent / "framepack_speed.json"
    old = _speed()
    new = took / max(clip_secs, 0.5)
    p.write_text(json.dumps({"sec_per_clip_second": round(0.5 * old + 0.5 * new, 1)}))


# name -> (steps, size). Size 640 = 832x480; smaller sizes are upscaled again when the video is rendered.
SPEEDS = {"Quick (smaller clips, about 3x faster than Best)": (14, 480),
          "Fast (full size)": (14, 640),
          "Best (full size, slowest)": (25, 640)}
TIME_LIMITS = {"2 hours": 2 * 3600, "4 hours": 4 * 3600, "8 hours": 8 * 3600, "12 hours": 12 * 3600,
               "No limit": None}


def setting(speed):
    return SPEEDS.get(speed, list(SPEEDS.values())[0])


def steps_for(speed):
    return setting(speed)[0]


def _step_factor(steps):
    # sampling is most of the time; decoding/loading per section stays the same
    return 0.2 + 0.8 * steps / 25


RES_FACTOR = {640: 1.0, 480: 0.5, 384: 0.42}  # time compared with full size (measured on the RTX 4070)


def _res_factor(res):
    return RES_FACTOR.get(int(res), (res / 640) ** 2)


def _job_cost(j, steps):
    return j["seconds"] * _speed() * _step_factor(steps) * _res_factor(j.get("res", 640))


def estimate(jobs, steps=25, res=None):
    """Rough seconds needed (model loading included)."""
    if not jobs:
        return 0
    return 120 + sum(_job_cost(j, steps) for j in jobs)


def fmt_duration(s):
    s = int(s)
    if s < 3600:
        return f"{max(1, s // 60)} min"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


# ---------------- running FramePack ----------------
def _kill():
    global _proc
    if _proc is not None and _proc.poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(_proc.pid)], capture_output=True)
    _proc = None


atexit.register(_kill)


def make_clips(project, sb, jobs, save_fn, progress=None, steps=25, on_loaded=None):
    """Runs the worker on the jobs; updates sb (and saves it via save_fn) after every finished clip.
    Caller must hold storyboard.GPU_LOCK. Returns (made, failed_messages)."""
    global _proc
    if not jobs:
        return 0, []
    if not available():
        raise RuntimeError(f"FramePack wasn't found at {FP_ROOT}.")
    project = Path(project).resolve()
    (project / "clips").mkdir(exist_ok=True)

    # FramePack needs the whole graphics card and lots of memory: stop the picture AI and the story AI
    llm.unload()
    forge.free_vram()
    forge.stop()

    job_file = project / "clips" / "jobs.json"
    job_file.write_text(json.dumps({"webui": str(FP_WEBUI), "steps": int(steps), "teacache": True, "keep_gb": 6,
                                    "parent_pid": os.getpid(),
                                    "jobs": jobs}, indent=1))
    by_id = {j["id"]: j for j in jobs}
    LOG.parent.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "NODEFAULTCURRENTDIRECTORYINEXEPATH")}
    env["PYTHONUNBUFFERED"] = "1"
    log = open(LOG, "a", encoding="utf-8", errors="ignore")
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {len(jobs)} clips for {project.name}\n")
    _proc = subprocess.Popen([str(FP_PY), str(WORKER), str(job_file)], cwd=str(FP_WEBUI), env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             text=True, encoding="utf-8", errors="ignore",
                             creationflags=subprocess.CREATE_NO_WINDOW)
    childkill.adopt(_proc.pid)
    total = len(jobs)
    total_secs = sum(j["seconds"] for j in jobs)
    done_secs = 0.0
    made, failed = 0, []
    status = "Loading the video AI (takes about 2-3 minutes)"
    loaded = False
    if progress:
        progress(0, desc=status)
    t_work = None
    frac = 0.0
    cur = 0
    try:
        for line in _proc.stdout:
            log.write(line)
            log.flush()
            if not line.startswith("@@ "):
                continue
            try:
                ev = json.loads(line[3:])
            except ValueError:
                continue
            e = ev.get("event")
            if e == "status":
                status = ev["msg"]
            elif e == "start":
                cur = ev["n"]
            elif e == "progress":
                if not loaded:
                    loaded = True
                    if on_loaded:
                        on_loaded()
                j = jobs[min(ev["n"], total - 1)] if ev.get("total") == total else None
                part = (j["seconds"] if j else 0) * ev["frac"]
                frac = (done_secs + part) / max(total_secs, 0.1)
                t_work = t_work or time.time()  # time left: count from the first step (not model loading)
                left = (time.time() - t_work) / max(frac, 0.01) * (1 - frac) if frac > 0.03 else None
                status = (f"Moving clip {ev['n'] + 1}/{ev['total']}" +
                          (f" — about {fmt_duration(left)} left" if left else ""))
            elif e == "done":
                j = by_id.get(ev["id"])
                if j:
                    sid, kind = ev["id"].split("|")
                    sh = sb["shots"][int(sid)]
                    sh[_clip_key(kind)] = j["out"]
                    save_fn(project, sb)
                    done_secs += j["seconds"]
                    _learn_speed(j["seconds"], ev.get("secs", 0) / _step_factor(steps)
                                 / _res_factor(j.get("res", 640)))
                    made += 1
            elif e == "failed":
                failed.append(f"shot {ev['id'].split('|')[0]}: {ev.get('error', '')}")
            if e == "done":
                frac = done_secs / max(total_secs, 0.1)
            if progress:
                progress(min(frac, 0.999), desc=status if e != "status" else f"{status} (clip {cur + 1}/{total})")
        _proc.wait()
    finally:
        log.close()
        rc = _proc.returncode if _proc else 0
        _kill()
    stopper.check()
    if made == 0 and rc not in (0, None):
        raise RuntimeError(f"The video AI (FramePack) stopped with an error. See {LOG}")
    return made, failed


# ---------------- Enhance: AI-upscale moving clips ----------------
def enhance_clips(project, sb, save_fn, ids=None, progress=None):
    """Makes a 2x sharper copy of every moving clip (Real-ESRGAN via Forge), saved as shot["clip_hq"] /
    shot["clip_tall_hq"]. Skips clips already done. Caller holds storyboard.GPU_LOCK. Returns how many."""
    import imageio_ffmpeg
    from PIL import Image
    if not forge.upscaler_available():
        return 0
    project = Path(project).resolve()
    todo = [(sh, k) for sh in sb["shots"] for k in ("clip", "clip_tall")
            if (ids is None or sh["id"] in ids) and sh.get(k) and os.path.exists(sh[k])
            and not (sh.get(k + "_hq") and os.path.exists(sh[k + "_hq"]))]
    if not todo:
        return 0
    llm.unload()
    forge.start(progress=progress)
    for n, (sh, k) in enumerate(todo):
        stopper.check()
        if progress:
            progress(n / len(todo), desc=f"Sharpening moving clip {n + 1}/{len(todo)}")
        src = sh[k]
        gen = imageio_ffmpeg.read_frames(src)
        meta = gen.__next__()
        w, h = meta["size"]
        frames = [Image.frombytes("RGB", (w, h), raw) for raw in gen]
        big = []
        for i in range(0, len(frames), 16):
            stopper.check()
            big += forge.upscale(frames[i:i + 16], 2.0)
            if progress:
                progress((n + len(big) / max(len(frames), 1)) / len(todo),
                         desc=f"Sharpening moving clip {n + 1}/{len(todo)} (frame {len(big)}/{len(frames)})")
        out = Path(src).with_name(Path(src).stem + "_hq.mp4")
        tmp = out.with_suffix(".part.mp4")
        W, H = big[0].size
        wr = imageio_ffmpeg.write_frames(str(tmp), (W // 2 * 2, H // 2 * 2), fps=meta.get("fps", 30),
                                         codec="libx264", quality=None, bitrate=None,
                                         output_params=["-crf", "15", "-preset", "medium"],
                                         macro_block_size=1)
        wr.send(None)
        for im in big:
            if im.size != (W // 2 * 2, H // 2 * 2):
                im = im.crop((0, 0, W // 2 * 2, H // 2 * 2))
            wr.send(im.tobytes())
        wr.close()
        os.replace(tmp, out)
        sh[k + "_hq"] = str(out)
        save_fn(project, sb)
    return len(todo)
