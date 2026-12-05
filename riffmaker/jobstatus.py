"""Live status of the long job that runs right now: what it is doing, a bar for the whole job and one for
the current stage, seconds running, time left, and how the PC is doing (GPU/CPU/disk).

The floating status panel in the app reads snapshot() every second. Jobs report through a Tracker, which
is passed to the existing code as its `progress` function, so nothing else has to change.
Speeds are measured as jobs run (logs/speeds.json) so the next estimate is more realistic.
"""
import json
import shutil
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEEDS_FILE = ROOT / "logs" / "speeds.json"

# seconds per unit on the RTX 4070 (measured 2026-12-03/04); replaced by learned values as jobs run
DEFAULT_SPEEDS = {
    "forge_start": 70,        # starting the picture AI (once)
    "describe": 12,           # the story AI looks at one reference picture
    "interview": 20,          # one interview question
    "plan": 90,               # writing the story plan / outline
    "section": 30,            # writing the shots of one section
    "preview": 11,            # one preview picture (with character references)
    "check": 7,               # AI picture check, per picture
    "final": 20,              # one final picture (1080p)
    "final_hq": 70,           # one Enhance picture
    "facefix": 8,             # fixing the faces in one picture
    "sheet": 17,              # one character sheet picture
    "lora_prep": 180,         # trainer start + caching
    "lora_step": 1.5,         # one LoRA training step
    "framepack_load": 150,    # loading the video AI
    "sharpen_frame": 1.45,    # AI-sharpening one video frame
    "render_frame": 0.062,    # rendering one 1080p frame (1440p ~1.8x)
}

_lock = threading.Lock()
_job = None          # the running job (dict) or None
_last = None         # the last finished job (shown for a while)
_health = {"t": 0}


def _speeds():
    try:
        return json.loads(SPEEDS_FILE.read_text())
    except Exception:
        return {}


# Picture speeds are stored for the default picture model; slower models multiply them (pictureai factor).
PICTURE_KINDS = {"preview", "final", "final_hq", "facefix", "sheet"}
_pic_factor = 1.0


def set_picture_factor(f):
    global _pic_factor
    _pic_factor = f or 1.0


def speed(kind):
    s = _speeds().get(kind) or DEFAULT_SPEEDS.get(kind, 10)
    return s * _pic_factor if kind in PICTURE_KINDS else s


def learn(kind, sec_per_unit):
    """Remember a measured speed (smoothed, so one odd run doesn't throw it off)."""
    if not kind or not sec_per_unit or sec_per_unit <= 0:
        return
    if kind in PICTURE_KINDS:
        sec_per_unit /= _pic_factor
    s = _speeds()
    old = s.get(kind)
    s[kind] = round(sec_per_unit if not old else 0.5 * old + 0.5 * sec_per_unit, 4)
    SPEEDS_FILE.parent.mkdir(exist_ok=True)
    SPEEDS_FILE.write_text(json.dumps(s, indent=1))


def fmt(secs):
    secs = int(max(secs, 0))
    if secs < 60:
        return f"{secs} s"
    if secs < 3600:
        return f"{secs // 60} min {secs % 60:02d} s"
    return f"{secs // 3600} h {secs % 3600 // 60:02d} min"


# ---------------- PC health ----------------
def health():
    """GPU temperature/load/memory, CPU load, RAM and free disk space. Cached for 3 seconds."""
    global _health
    if time.time() - _health["t"] < 3:
        return _health
    h = {"t": time.time()}
    try:
        import pynvml
        pynvml.nvmlInit()
        g = pynvml.nvmlDeviceGetHandleByIndex(0)
        h["gpu_temp"] = pynvml.nvmlDeviceGetTemperature(g, 0)
        h["gpu_load"] = pynvml.nvmlDeviceGetUtilizationRates(g).gpu
        m = pynvml.nvmlDeviceGetMemoryInfo(g)
        h["vram"] = (m.used / 2**30, m.total / 2**30)
    except Exception:
        pass
    try:
        import psutil
        h["cpu"] = psutil.cpu_percent(None)
        h["ram"] = psutil.virtual_memory().percent
    except Exception:
        pass
    h["disk_free"] = shutil.disk_usage(ROOT).free / 2**30
    warn = []
    if h.get("gpu_temp", 0) >= 86:
        warn.append("The graphics card is very hot: check that the PC's vents are free.")
    if h["disk_free"] < 5:
        warn.append(f"Only {h['disk_free']:.1f} GB disk space left!")
    h["warn"] = warn
    _health = h
    return h


def check_space(gb_needed):
    """Error text if the disk can't hold what a job will make (plus 3 GB to spare), else ''."""
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < gb_needed + 3:
        return (f"Not enough disk space: this needs about {gb_needed:.1f} GB and only {free:.1f} GB is free. "
                f"Use Clean up at the bottom of the page to free space.")
    return ""


# ---------------- the job ----------------
def begin(title, stages):
    """stages: list of (label, estimated seconds[, speed kind, units])."""
    global _job
    st = []
    for s in stages:
        label, est = s[0], s[1]
        st.append({"label": label, "est": max(float(est), 1.0), "kind": s[2] if len(s) > 2 else None,
                   "units": s[3] if len(s) > 3 else None, "t0": None, "took": None})
    with _lock:
        _job = {"title": title, "stages": st, "cur": -1, "frac": 0.0, "desc": "Starting…", "t0": time.time(),
                "state": "running", "msg": "", "t_prog": time.time()}
    if st:
        stage(st[0]["label"])


def stage(label, est=None, units=None, desc=None):
    """Move to the stage with this label (stages before it count as done)."""
    with _lock:
        j = _job
        if not j:
            return
        idx = next((i for i, s in enumerate(j["stages"]) if s["label"] == label), None)
        if idx is None:
            j["stages"].append({"label": label, "est": float(est or 30), "kind": None, "units": units,
                                "t0": None, "took": None})
            idx = len(j["stages"]) - 1
        now = time.time()
        for s in j["stages"][:idx]:
            if s["took"] is None:
                s["took"] = (now - s["t0"]) if s["t0"] else 0.0
                if s["t0"] and s["kind"] and s["units"] and s["took"] > 5:
                    learn(s["kind"], s["took"] / s["units"])
        s = j["stages"][idx]
        if est is not None:
            s["est"] = max(float(est), 1.0)
        if units is not None:
            s["units"] = units
        s["t0"] = now
        j["cur"], j["frac"], j["desc"] = idx, 0.0, desc or s["label"]
        j["t_prog"] = now
    health()


def update(frac=None, desc=None):
    with _lock:
        if not _job:
            return
        old = (_job["frac"], _job["desc"])
        if frac is not None:
            _job["frac"] = min(max(float(frac), 0.0), 1.0)
        if desc:
            _job["desc"] = desc
        if (_job["frac"], _job["desc"]) != old:
            _job["t_prog"] = time.time()  # real progress (the overnight guard watches this)


def end(state="done", msg=""):
    """state: done / stopped / paused / failed."""
    global _job, _last
    with _lock:
        if not _job:
            return
        j = _job
        now = time.time()
        if state == "done":
            for s in j["stages"]:
                if s["took"] is None and s["t0"]:
                    s["took"] = now - s["t0"]
                    if s["kind"] and s["units"] and s["took"] > 5:
                        learn(s["kind"], s["took"] / s["units"])
        j["state"], j["msg"], j["t_end"] = state, msg, now
        _last, _job = j, None


def running():
    return _job is not None


def _time_left(j):
    now = time.time()
    st = j["stages"]
    cur = st[j["cur"]] if 0 <= j["cur"] < len(st) else None
    # how far off the estimates were so far (finished stages)
    done = [s for s in st if s["took"] is not None and s["est"] > 5]
    ratio = 1.0
    if done:
        ratio = min(max(sum(s["took"] for s in done) / sum(s["est"] for s in done), 0.5), 3.0)
    left = sum(s["est"] for s in st[j["cur"] + 1:]) * ratio
    if cur:
        ran = now - (cur["t0"] or now)
        f = j["frac"]
        if f > 0.04 and ran > 15:
            left += ran / f * (1 - f)
        else:
            left += max(cur["est"] * ratio - ran, cur["est"] * 0.1)
    return left


def snapshot():
    """Everything the status panel shows (or None when nothing ran in the last 10 minutes)."""
    with _lock:
        j = _job or _last
        if not j:
            return None
        j = json.loads(json.dumps(j))
    now = time.time()
    if j["state"] != "running" and now - j.get("t_end", now) > 600:
        return None
    st = j["stages"]
    total = sum(s["est"] for s in st) or 1
    if j["state"] == "running":
        done_est = sum(s["est"] for s in st[:max(j["cur"], 0)])
        cur_est = st[j["cur"]]["est"] if 0 <= j["cur"] < len(st) else 0
        overall = (done_est + cur_est * j["frac"]) / total
        left = _time_left(j)
        overall = min(overall, 0.999)
        cur = st[j["cur"]] if 0 <= j["cur"] < len(st) else None
        stage_ran = now - cur["t0"] if cur and cur["t0"] else 0
    else:
        overall, left, cur, stage_ran = (1.0 if j["state"] == "done" else None), 0, None, 0
    return {"title": j["title"], "state": j["state"], "msg": j["msg"], "desc": j["desc"],
            "overall": overall, "stage_frac": j["frac"], "stage_no": j["cur"] + 1, "n_stages": len(st),
            "stage_label": cur["label"] if cur else "", "stage_ran": stage_ran,
            "ran": (j.get("t_end") or now) - j["t0"], "left": left,
            "stages": [(s["label"], s["took"] is not None, i == j["cur"]) for i, s in enumerate(st)],
            "health": health()}


class Tracker:
    """Use as the `progress` function of the existing code: progress(frac, desc=...) updates both the
    Gradio progress bar and the status panel. tracker.stage("label") moves to the next stage."""

    def __init__(self, gr_progress=None):
        self.gr = gr_progress

    def __call__(self, frac=None, desc=None, **kw):
        update(frac, desc)
        if self.gr is not None:
            try:
                self.gr(frac if frac is not None else 0, desc=desc)
            except Exception:
                pass

    def stage(self, label, est=None, units=None, desc=None):
        stage(label, est, units, desc)
        self(0, desc or label)


def track(gr_progress, title, stages):
    begin(title, stages)
    return Tracker(gr_progress)


def progress_info():
    """For the overnight guard: (title, stage label, what it is doing, seconds since the last real progress,
    the longest normal wait in this stage) or None when no job runs."""
    with _lock:
        j = _job
        if not j:
            return None
        st = j["stages"][j["cur"]] if 0 <= j["cur"] < len(j["stages"]) else None
        per_unit = (st["est"] / st["units"]) if st and st.get("units") else 0
        return (j["title"], st["label"] if st else "", j["desc"], time.time() - j.get("t_prog", j["t0"]), per_unit)


def touch():
    """Count as progress (e.g. after a pause for heat, so the wait isn't seen as 'stuck')."""
    with _lock:
        if _job:
            _job["t_prog"] = time.time()
